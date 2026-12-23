#include "../src/runtime/vpm.h"
#include <cmath>
#include <cstdio>
#include <vector>
#include <random>

static float maxdiff(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0;
  for (size_t i = 0; i < a.size(); i++) m = std::fmax(m, std::fabs(a[i] - b[i]));
  return m;
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  std::string ptx = argc > 1 ? argv[1] : "smoke.ptx";
  std::string cub = argc > 2 ? argv[2] : "smoke.cubin";
  int arch = argc > 3 ? atoi(argv[3]) : 89;
  vpm::Device dev;
  printf("GPU: %s %s SMs=%d mem=%.1fGB\n", dev.name, dev.arch().c_str(), dev.smCount, dev.memBytes / 1e9);
  vpm::Module mv, mn;
  mv.loadPTXFile(ptx);
  mn.loadCubinFile(cub);
  int N = 1 << 20;
  std::vector<float> a(N), b(N), c1(N), c2(N);
  std::mt19937 rng(1234);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  for (int i = 0; i < N; i++) { a[i] = dist(rng); b[i] = dist(rng); }
  vpm::Buffer da(N * 4), db(N * 4), dc(N * 4);
  da.upload(a.data(), N * 4); db.upload(b.data(), N * 4);
  int threads = 256, blocks = (N + threads - 1) / threads;
  auto fv1 = mv.func("vecadd"), fv2 = mn.func("vecadd");
  vpm::launch(fv1, blocks, 1, 1, threads, 1, 1, 0, (CUdeviceptr)da.p, (CUdeviceptr)db.p, (CUdeviceptr)dc.p, N);
  vpm::sync(); dc.download(c1.data(), N * 4);
  vpm::launch(fv2, blocks, 1, 1, threads, 1, 1, 0, (CUdeviceptr)da.p, (CUdeviceptr)db.p, (CUdeviceptr)dc.p, N);
  vpm::sync(); dc.download(c2.data(), N * 4);
  printf("vecadd maxdiff=%.3g\n", maxdiff(c1, c2));

  // reduce
  float h1 = 0, h2 = 0;
  vpm::Buffer dout(4);
  dout.zero();
  auto fr1 = mv.func("reduce"), fr2 = mn.func("reduce");
  vpm::launch(fr1, 1, 1, 1, 256, 1, 1, 0, (CUdeviceptr)da.p, (CUdeviceptr)dout.p, N);
  vpm::sync(); dout.download(&h1, 4);
  dout.zero();
  vpm::launch(fr2, 1, 1, 1, 256, 1, 1, 0, (CUdeviceptr)da.p, (CUdeviceptr)dout.p, N);
  vpm::sync(); dout.download(&h2, 4);
  double s = 0; for (float x : a) s += x;
  printf("reduce vp=%.6f nv=%.6f ref=%.6f\n", h1, h2, s);

  // matmul 128x128x128
  int M = 128, Nn = 128, K = 128;
  std::vector<float> A(M * K), B(K * Nn), C1(M * Nn), C2(M * Nn);
  for (auto& x : A) x = dist(rng);
  for (auto& x : B) x = dist(rng);
  vpm::Buffer dA(M * K * 4), dB(K * Nn * 4), dC(M * Nn * 4);
  dA.upload(A.data(), A.size() * 4); dB.upload(B.data(), B.size() * 4);
  auto fm1 = mv.func("matmul"), fm2 = mn.func("matmul");
  unsigned gx = (Nn + 15) / 16, gy = (M + 15) / 16;
  vpm::launch(fm1, gx, gy, 1, 16, 16, 1, 0, (CUdeviceptr)dA.p, (CUdeviceptr)dB.p, (CUdeviceptr)dC.p, M, Nn, K);
  vpm::sync(); dC.download(C1.data(), C1.size() * 4);
  vpm::launch(fm2, gx, gy, 1, 16, 16, 1, 0, (CUdeviceptr)dA.p, (CUdeviceptr)dB.p, (CUdeviceptr)dC.p, M, Nn, K);
  vpm::sync(); dC.download(C2.data(), C2.size() * 4);
  printf("matmul maxdiff=%.3g\n", maxdiff(C1, C2));

  // softmax
  int S = 1000;
  std::vector<float> x(S), y1(S), y2(S);
  for (auto& v : x) v = dist(rng) * 3;
  vpm::Buffer dx(S * 4), dy(S * 4);
  dx.upload(x.data(), S * 4);
  auto fs1 = mv.func("softmax"), fs2 = mn.func("softmax");
  vpm::launch(fs1, 1, 1, 1, 256, 1, 1, 0, (CUdeviceptr)dx.p, (CUdeviceptr)dy.p, S);
  vpm::sync(); dy.download(y1.data(), S * 4);
  vpm::launch(fs2, 1, 1, 1, 256, 1, 1, 0, (CUdeviceptr)dx.p, (CUdeviceptr)dy.p, S);
  vpm::sync(); dy.download(y2.data(), S * 4);
  printf("softmax maxdiff=%.3g\n", maxdiff(y1, y2));
  return 0;
}
