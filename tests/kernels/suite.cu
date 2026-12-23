// VP MODA CUDA-subset conformance suite. Compiled unchanged by nvcc and VP MODA.
#include <cuda_runtime.h>
#include <cuda_fp16.h>

extern "C" __global__ void k_vecadd(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

extern "C" __global__ void k_intops(const int* a, const int* b, int* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    int x = a[i], y = b[i];
    unsigned u = (unsigned)x;
    int r = (x << 2) ^ (y >> 1);
    r += (x & y) | (x ^ 3);
    r += (int)(u >> 3);
    r -= __popc((unsigned)x);
    int m = min(x, y) + max(x, y);
    r += m;
    r += (x > 0) ? (y < 0 ? 7 : 9) : 11;
    c[i] = r;
  }
}

extern "C" __global__ void k_math(const float* a, const float* b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    float x = a[i], y = b[i];
    c[i] = expf(x) + logf(fabsf(y) + 1.0f) + sqrtf(fabsf(x)) + tanhf(x) * 0.5f + powf(fabsf(y) + 1.0f, 2.0f);
  }
}

extern "C" __global__ void k_double(const double* a, const double* b, double* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    double x = a[i], y = b[i];
    c[i] = x * y + sqrt(x * x + y * y) - (double)(int)(x * 3.0);
  }
}

extern "C" __global__ void k_reduce(const float* a, float* out, int n) {
  __shared__ float s[256];
  int tid = threadIdx.x;
  float v = 0.0f;
  for (int i = tid; i < n; i += blockDim.x) v += a[i] * a[i];
  s[tid] = v;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (tid < off) s[tid] += s[tid + off];
    __syncthreads();
  }
  if (tid == 0) atomicAdd(out, s[0]);
}

extern "C" __global__ void k_softmax(const float* x, float* y, int n) {
  __shared__ float sm[256];
  int t = threadIdx.x;
  float m = -3.4e38f;
  for (int i = t; i < n; i += blockDim.x) m = fmaxf(m, x[i]);
  sm[t] = m;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (t < s) sm[t] = fmaxf(sm[t], sm[t + s]);
    __syncthreads();
  }
  m = sm[0];
  __syncthreads();
  float sum = 0.0f;
  for (int i = t; i < n; i += blockDim.x) sum += expf(x[i] - m);
  sm[t] = sum;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (t < s) sm[t] += sm[t + s];
    __syncthreads();
  }
  float inv = 1.0f / sm[0];
  __syncthreads();
  for (int i = t; i < n; i += blockDim.x) y[i] = expf(x[i] - m) * inv;
}

extern "C" __global__ void k_matmul_tiled(const float* A, const float* B, float* C,
                                          int M, int N, int K) {
  __shared__ float As[16][17];
  __shared__ float Bs[16][17];
  int ty = threadIdx.y, tx = threadIdx.x;
  int row = blockIdx.y * 16 + ty;
  int col = blockIdx.x * 16 + tx;
  float acc = 0.0f;
  int tiles = (K + 15) / 16;
  for (int t = 0; t < tiles; t++) {
    int ak = t * 16 + tx;
    As[ty][tx] = (row < M && ak < K) ? A[row * K + ak] : 0.0f;
    int bk = t * 16 + ty;
    Bs[ty][tx] = (bk < K && col < N) ? B[bk * N + col] : 0.0f;
    __syncthreads();
    for (int k = 0; k < 16; k++) acc += As[ty][k] * Bs[k][tx];
    __syncthreads();
  }
  if (row < M && col < N) C[row * N + col] = acc;
}

extern "C" __global__ void k_histogram(const int* data, int* hist, int n, int bins) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) atomicAdd(&hist[data[i] % bins], 1);
}

extern "C" __global__ void k_warp(const float* x, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  unsigned mask = 0xffffffffu;
  float v = x[i];
  float d = __shfl_down_sync(mask, v, 1);
  float u = __shfl_up_sync(mask, v, 1);
  float b = __shfl_xor_sync(mask, v, 1);
  int lane = threadIdx.x & 31;
  if (lane == 0) u = v;
  if (lane == 31) d = v;
  unsigned bal = __ballot_sync(mask, v > 0.0f);
  int anyv = __any_sync(mask, v > 0.0f);
  int allv = __all_sync(mask, v > -1e30f);
  int pc = __popc(bal);
  int cl = __clz(__float_as_uint(v));
  out[i * 6 + 0] = d;
  out[i * 6 + 1] = u;
  out[i * 6 + 2] = b;
  out[i * 6 + 3] = (float)pc;
  out[i * 6 + 4] = (float)anyv;
  out[i * 6 + 5] = (float)allv + (float)cl;
}

extern "C" __global__ void k_half(const float* x, float* y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    __half h = __float2half_rn(x[i] * 0.5f);
    float v = __half2float(h);
    y[i] = v * 2.0f;
  }
}

struct Pair {
  float a;
  int b;
};

extern "C" __global__ void k_struct(const float* x, float* y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    Pair p;
    p.a = x[i];
    p.b = i & 7;
    float arr[8];
    for (int j = 0; j < 8; j++) arr[j] = x[i] + (float)j;
    y[i] = p.a * (float)p.b + arr[p.b] - arr[7 - p.b];
  }
}

extern "C" __global__ void k_ldg(const float* __restrict__ a, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = __ldg(a + i) * 3.0f;
}
