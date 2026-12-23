// VP MODA LLM inference kernels (CUDA subset, compiled unchanged by nvcc).
#include <cuda_runtime.h>

#define WARP 32

// y = x * rsqrt(mean(x^2)+eps) * w      (one block per row)
extern "C" __global__ void rmsnorm_f32(const float* __restrict__ x,
                                       const float* __restrict__ w,
                                       float* __restrict__ y,
                                       int n, float eps) {
  __shared__ float red[256];
  int t = threadIdx.x;
  float sum = 0.0f;
  for (int i = t; i < n; i += blockDim.x) {
    float v = x[i];
    sum += v * v;
  }
  red[t] = sum;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (t < s) red[t] += red[t + s];
    __syncthreads();
  }
  float r = rsqrtf(red[0] / (float)n + eps);
  for (int i = t; i < n; i += blockDim.x) y[i] = x[i] * r * w[i];
}

// y = W x  (fp32 GEMV, one warp per output row)
extern "C" __global__ void gemv_f32(const float* __restrict__ W,
                                    const float* __restrict__ x,
                                    float* __restrict__ y,
                                    int rows, int cols) {
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  int row = blockIdx.x * (blockDim.x >> 5) + warp;
  if (row >= rows) return;
  const float* wr = W + (long long)row * cols;
  float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
  int i = lane;
  for (; i + 96 < cols; i += 128) {
    a0 += __ldg(wr + i) * __ldg(x + i);
    a1 += __ldg(wr + i + 32) * __ldg(x + i + 32);
    a2 += __ldg(wr + i + 64) * __ldg(x + i + 64);
    a3 += __ldg(wr + i + 96) * __ldg(x + i + 96);
  }
  for (; i < cols; i += 32) a0 += __ldg(wr + i) * __ldg(x + i);
  float acc = (a0 + a1) + (a2 + a3);
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (lane == 0) y[row] = acc;
}

// y += b
extern "C" __global__ void add_bias_f32(float* __restrict__ y, const float* __restrict__ b, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] += b[i];
}

// y += x
extern "C" __global__ void residual_add_f32(float* __restrict__ y, const float* __restrict__ x, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] += x[i];
}

// y = silu(g) * u
extern "C" __global__ void silu_mul_f32(const float* __restrict__ g,
                                        const float* __restrict__ u,
                                        float* __restrict__ y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = (g[i] / (1.0f + expf(-g[i]))) * u[i];
}

// rotary position embedding (HF rotate_half layout), one thread per (head, pair)
extern "C" __global__ void rope_f32(float* __restrict__ x, int heads, int headDim,
                                    int pos, float base) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int hd2 = headDim / 2;
  if (i >= heads * hd2) return;
  int h = i / hd2;
  int p = i - h * hd2;
  float freq = powf(base, -2.0f * (float)p / (float)headDim);
  float ang = (float)pos * freq;
  float c = cosf(ang);
  float s = sinf(ang);
  float* xh = x + h * headDim;
  float x0 = xh[p];
  float x1 = xh[p + hd2];
  xh[p] = x0 * c - x1 * s;
  xh[p + hd2] = x0 * s + x1 * c;
}

// single-token attention for one head per block
extern "C" __global__ void attention_f32(const float* __restrict__ q,
                                         const float* __restrict__ kcache,
                                         const float* __restrict__ vcache,
                                         float* __restrict__ out,
                                         int nHeads, int nKV, int headDim,
                                         int seq, int stride, float scale) {
  __shared__ float sc[2048];
  __shared__ float red[256];
  int h = blockIdx.x;
  int t = threadIdx.x;
  int group = nHeads / nKV;
  int kvh = h / group;
  const float* qh = q + h * headDim;
  for (int i = t; i < seq; i += blockDim.x) {
    const float* kh = kcache + ((long long)kvh * stride + i) * headDim;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    int d = 0;
    for (; d + 3 < headDim; d += 4) {
      s0 += qh[d] * kh[d];
      s1 += qh[d + 1] * kh[d + 1];
      s2 += qh[d + 2] * kh[d + 2];
      s3 += qh[d + 3] * kh[d + 3];
    }
    for (; d < headDim; d++) s0 += qh[d] * kh[d];
    sc[i] = ((s0 + s1) + (s2 + s3)) * scale;
  }
  __syncthreads();
  red[t] = -3.4e38f;
  for (int i = t; i < seq; i += blockDim.x) red[t] = fmaxf(red[t], sc[i]);
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (t < s) red[t] = fmaxf(red[t], red[t + s]);
    __syncthreads();
  }
  float m = red[0];
  __syncthreads();
  float sum = 0.0f;
  for (int i = t; i < seq; i += blockDim.x) {
    float e = expf(sc[i] - m);
    sc[i] = e;
    sum += e;
  }
  red[t] = sum;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (t < s) red[t] += red[t + s];
    __syncthreads();
  }
  float inv = 1.0f / red[0];
  __syncthreads();
  int dim = t;
  const float* vb = vcache + (long long)kvh * stride * headDim + dim;
  float acc = 0.0f;
  for (int i = 0; i < seq; i++) {
    acc += sc[i] * vb[0];
    vb += headDim;
  }
  out[h * headDim + dim] = acc * inv;
}

// embedding gather for one token
extern "C" __global__ void gather_f32(const float* __restrict__ emb, int dim,
                                      int token, float* __restrict__ out) {
  int i = threadIdx.x;
  if (i < dim) out[i] = emb[(long long)token * dim + i];
}

// copy a row of KV cache into slot (layout [kvh][seq][dim])
extern "C" __global__ void kv_store_f32(float* __restrict__ cache, const float* __restrict__ src,
                                        int kvh, int stride, int dim, int pos) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < dim) cache[((long long)kvh * stride + pos) * dim + i] = src[i];
}

// store K and V for all KV heads in one launch
extern "C" __global__ void kv_store_kv_f32(float* __restrict__ kc, float* __restrict__ vc,
                                           const float* __restrict__ k, const float* __restrict__ v,
                                           int nkv, int stride, int dim, int pos) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  int total = nkv * dim;
  if (i < total) {
    int h = i / dim;
    int d = i - h * dim;
    long long off = ((long long)h * stride + pos) * dim + d;
    kc[off] = k[i];
    vc[off] = v[i];
  }
}

