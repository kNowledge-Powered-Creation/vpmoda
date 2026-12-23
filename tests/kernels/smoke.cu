#include <cuda_runtime.h>

__device__ float relu(float x) { return x > 0.0f ? x : 0.0f; }

extern "C" __global__ void vecadd(const float* __restrict__ a, const float* __restrict__ b, float* c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = relu(a[i] + b[i]);
}

extern "C" __global__ void reduce(const float* a, float* out, int n) {
  __shared__ float s[256];
  int tid = threadIdx.x;
  float v = 0.0f;
  for (int i = tid; i < n; i += blockDim.x) v += a[i];
  s[tid] = v;
  __syncthreads();
  for (int off = blockDim.x / 2; off > 0; off >>= 1) {
    if (tid < off) s[tid] += s[tid + off];
    __syncthreads();
  }
  if (tid == 0) atomicAdd(out, s[0]);
}

extern "C" __global__ void matmul(const float* A, const float* B, float* C, int M, int N, int K) {
  int row = blockIdx.y * blockDim.y + threadIdx.y;
  int col = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < M && col < N) {
    float acc = 0.0f;
    for (int k = 0; k < K; k++) acc += A[row * K + k] * B[k * N + col];
    C[row * N + col] = acc;
  }
}

extern "C" __global__ void softmax(const float* x, float* y, int n) {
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
  float sum = 0.0f;
  for (int i = t; i < n; i += blockDim.x) sum += expf(x[i] - m);
  sm[t] = sum;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (t < s) sm[t] += sm[t + s];
    __syncthreads();
  }
  float inv = 1.0f / sm[0];
  for (int i = t; i < n; i += blockDim.x) y[i] = expf(x[i] - m) * inv;
}
