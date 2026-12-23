extern "C" __global__ void fill(float* y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = (float)i * 0.5f;
}
extern "C" __global__ void warp_sum(const float* x, float* y, int n) {
  int lane = threadIdx.x & 31;
  int warp = threadIdx.x >> 5;
  int row = blockIdx.x * (blockDim.x >> 5) + warp;
  if (row >= n) return;
  float acc = x[row * 32 + lane];
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  if (lane == 0) y[row] = acc;
}
extern "C" __global__ void shcopy(float* o) {
  __shared__ float s[64];
  int t = threadIdx.x;
  s[t] = (float)(t * 2);
  __syncthreads();
  o[t] = s[63 - t];
}
extern "C" __global__ void redsum(const float* x, float* o) {
  __shared__ float s[64];
  int t = threadIdx.x;
  s[t] = x[t];
  __syncthreads();
  for (int off = 32; off > 0; off >>= 1) {
    if (t < off) s[t] += s[t + off];
    __syncthreads();
  }
  if (t == 0) o[0] = s[0];
}
