// Differential conformance test: VP MODA PTX vs nvcc cubin, plus emulator check.
#include "../src/runtime/vpm.h"
#include "../src/emulator/emu.h"
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>
#include <algorithm>

static int fails = 0;
static int passes = 0;

static void cmpF(const char* name, const std::vector<float>& a, const std::vector<float>& b,
                 float tol, const char* tag) {
  float m = 0; size_t bad = 0;
  for (size_t i = 0; i < a.size(); i++) {
    float d = std::fabs(a[i] - b[i]);
    if (d > tol) { if (!bad) printf("  first diff %zu: %.7g vs %.7g\n", i, a[i], b[i]); bad++; }
    m = std::fmax(m, d);
  }
  bool ok = bad == 0;
  printf("%-26s %-8s maxdiff=%-10.3g %s\n", name, tag, m, ok ? "OK" : "FAIL");
  if (ok) passes++; else fails++;
}
static void cmpI(const char* name, const std::vector<int>& a, const std::vector<int>& b, const char* tag) {
  size_t bad = 0;
  for (size_t i = 0; i < a.size(); i++) if (a[i] != b[i]) { if (!bad) printf("  first int diff %zu: %d vs %d\n", i, a[i], b[i]); bad++; }
  printf("%-26s %-8s %s\n", name, tag, bad == 0 ? "OK" : "FAIL");
  if (!bad) passes++; else fails++;
}

struct Buf {
  vpm::Buffer d;
  size_t bytes;
  explicit Buf(size_t n) : d(n), bytes(n) {}
};

int main(int argc, char** argv) {
  std::string ptx = argc > 1 ? argv[1] : "/tmp/suite.ptx";
  std::string cub = argc > 2 ? argv[2] : "/tmp/suite_nv.cubin";
  int dynArch = argc > 3 ? atoi(argv[3]) : 89;
  vpm::Device dev;
  printf("GPU %s %s, SMs=%d\n", dev.name, dev.arch().c_str(), dev.smCount);
  vpm::Module mv, mn;
  mv.loadPTXFile(ptx);
  mn.loadCubinFile(cub);
  auto FV = [&](const char* n) { return mv.func(n); };
  auto FN = [&](const char* n) { return mn.func(n); };
  std::mt19937 rng(123);
  std::uniform_real_distribution<float> U(-2.f, 2.f);
  std::uniform_int_distribution<int> I(-1000, 1000);

  // vecadd
  {
    int n = 1 << 16;
    std::vector<float> a(n), b(n), c1(n), c2(n), cr(n);
    for (int i = 0; i < n; i++) { a[i] = U(rng); b[i] = U(rng); cr[i] = a[i] + b[i]; }
    Buf da(n*4), db(n*4), dc(n*4);
    da.d.upload(a.data(), n*4); db.d.upload(b.data(), n*4);
    int th = 256, bl = (n+th-1)/th;
    vpm::launch(FV("k_vecadd"), bl,1,1, th,1,1, 0, (CUdeviceptr)da.d.p, (CUdeviceptr)db.d.p, (CUdeviceptr)dc.d.p, n);
    vpm::sync(); dc.d.download(c1.data(), n*4);
    vpm::launch(FN("k_vecadd"), bl,1,1, th,1,1, 0, (CUdeviceptr)da.d.p, (CUdeviceptr)db.d.p, (CUdeviceptr)dc.d.p, n);
    vpm::sync(); dc.d.download(c2.data(), n*4);
    cmpF("vecadd", c1, c2, 0, "vp/nv");
    cmpF("vecadd", c1, cr, 0, "vp/ref");
  }

  // int ops
  {
    int n = 4096;
    std::vector<int> a(n), b(n), c1(n), c2(n), cr(n);
    for (int i = 0; i < n; i++) { a[i] = I(rng); b[i] = I(rng);
      int x = a[i], y = b[i]; unsigned u = (unsigned)x;
      int r = (x << 2) ^ (y >> 1); r += (x & y) | (x ^ 3); r += (int)(u >> 3);
      r -= __builtin_popcount((unsigned)x); r += std::min(x,y) + std::max(x,y);
      r += (x > 0) ? (y < 0 ? 7 : 9) : 11; cr[i] = r; }
    Buf da(n*4), db(n*4), dc(n*4);
    da.d.upload(a.data(), n*4); db.d.upload(b.data(), n*4);
    vpm::launch(FV("k_intops"), (n+255)/256,1,1, 256,1,1, 0, (CUdeviceptr)da.d.p,(CUdeviceptr)db.d.p,(CUdeviceptr)dc.d.p, n);
    vpm::sync(); dc.d.download(c1.data(), n*4);
    vpm::launch(FN("k_intops"), (n+255)/256,1,1, 256,1,1, 0, (CUdeviceptr)da.d.p,(CUdeviceptr)db.d.p,(CUdeviceptr)dc.d.p, n);
    vpm::sync(); dc.d.download(c2.data(), n*4);
    cmpI("int ops", c1, c2, "vp/nv");
    cmpI("int ops", c1, cr, "vp/ref");
  }

  // float math
  {
    int n = 4096;
    std::vector<float> a(n), b(n), c1(n), c2(n);
    for (int i = 0; i < n; i++) { a[i] = U(rng); b[i] = U(rng); }
    Buf da(n*4), db(n*4), dc(n*4);
    da.d.upload(a.data(), n*4); db.d.upload(b.data(), n*4);
    vpm::launch(FV("k_math"), (n+255)/256,1,1, 256,1,1, 0, (CUdeviceptr)da.d.p,(CUdeviceptr)db.d.p,(CUdeviceptr)dc.d.p, n);
    vpm::sync(); dc.d.download(c1.data(), n*4);
    vpm::launch(FN("k_math"), (n+255)/256,1,1, 256,1,1, 0, (CUdeviceptr)da.d.p,(CUdeviceptr)db.d.p,(CUdeviceptr)dc.d.p, n);
    vpm::sync(); dc.d.download(c2.data(), n*4);
    cmpF("float math", c1, c2, 2e-4f, "vp/nv");
  }

  // double math
  {
    int n = 2000;
    std::vector<double> a(n), b(n), c1(n), c2(n), cr(n);
    for (int i = 0; i < n; i++) { a[i] = U(rng); b[i] = U(rng);
      cr[i] = a[i]*b[i] + std::sqrt(a[i]*a[i]+b[i]*b[i]) - (double)(int)(a[i]*3.0); }
    Buf da(n*8), db(n*8), dc(n*8);
    da.d.upload(a.data(), n*8); db.d.upload(b.data(), n*8);
    vpm::launch(FV("k_double"), (n+255)/256,1,1, 256,1,1, 0, (CUdeviceptr)da.d.p,(CUdeviceptr)db.d.p,(CUdeviceptr)dc.d.p, n);
    vpm::sync(); dc.d.download(c1.data(), n*8);
    vpm::launch(FN("k_double"), (n+255)/256,1,1, 256,1,1, 0, (CUdeviceptr)da.d.p,(CUdeviceptr)db.d.p,(CUdeviceptr)dc.d.p, n);
    vpm::sync(); dc.d.download(c2.data(), n*8);
    std::vector<float> f1(n), f2(n), fr(n);
    for (int i=0;i<n;i++){f1[i]=c1[i];f2[i]=c2[i];fr[i]=cr[i];}
    cmpF("double math", f1, f2, 0, "vp/nv");
    cmpF("double math", f1, fr, 1e-6f, "vp/ref");
  }

  // reduce (shared + atomics)
  {
    int n = 1 << 15;
    std::vector<float> a(n);
    for (auto& x : a) x = U(rng);
    float h1 = 0, h2 = 0;
    double s = 0; for (auto x : a) s += (double)x * x;
    Buf da(n*4), dout(4);
    da.d.upload(a.data(), n*4);
    dout.d.zero();
    vpm::launch(FV("k_reduce"), 1,1,1, 256,1,1, 0, (CUdeviceptr)da.d.p,(CUdeviceptr)dout.d.p, n);
    vpm::sync(); dout.d.download(&h1, 4);
    dout.d.zero();
    vpm::launch(FN("k_reduce"), 1,1,1, 256,1,1, 0, (CUdeviceptr)da.d.p,(CUdeviceptr)dout.d.p, n);
    vpm::sync(); dout.d.download(&h2, 4);
    printf("%-26s vp=%.6f nv=%.6f ref=%.6f\n", "reduce", h1, h2, (float)s);
    if (std::fabs(h1-h2) > 1e-6f) { printf("reduce FAIL\n"); fails++; } else passes++;
  }

  // softmax
  {
    int n = 1000;
    std::vector<float> x(n), y1(n), y2(n);
    for (auto& v : x) v = U(rng) * 3;
    Buf dx(n*4), dy(n*4);
    dx.d.upload(x.data(), n*4);
    vpm::launch(FV("k_softmax"), 1,1,1, 256,1,1, 0, (CUdeviceptr)dx.d.p,(CUdeviceptr)dy.d.p, n);
    vpm::sync(); dy.d.download(y1.data(), n*4);
    vpm::launch(FN("k_softmax"), 1,1,1, 256,1,1, 0, (CUdeviceptr)dx.d.p,(CUdeviceptr)dy.d.p, n);
    vpm::sync(); dy.d.download(y2.data(), n*4);
    cmpF("softmax", y1, y2, 2e-6f, "vp/nv");
  }

  // tiled matmul
  {
    int M = 64, N = 64, K = 64;
    std::vector<float> A(M*K), B(K*N), C1(M*N), C2(M*N), Cr(M*N, 0);
    for (auto& v : A) v = U(rng);
    for (auto& v : B) v = U(rng);
    for (int i = 0; i < M; i++) for (int j = 0; j < N; j++) { double s = 0; for (int k = 0; k < K; k++) s += (double)A[i*K+k]*B[k*N+j]; Cr[i*N+j] = (float)s; }
    Buf dA(M*K*4), dB(K*N*4), dC(M*N*4);
    dA.d.upload(A.data(), A.size()*4); dB.d.upload(B.data(), B.size()*4);
    vpm::launch(FV("k_matmul_tiled"), N/16, M/16, 1, 16, 16, 1, 0, (CUdeviceptr)dA.d.p,(CUdeviceptr)dB.d.p,(CUdeviceptr)dC.d.p, M, N, K);
    vpm::sync(); dC.d.download(C1.data(), C1.size()*4);
    vpm::launch(FN("k_matmul_tiled"), N/16, M/16, 1, 16, 16, 1, 0, (CUdeviceptr)dA.d.p,(CUdeviceptr)dB.d.p,(CUdeviceptr)dC.d.p, M, N, K);
    vpm::sync(); dC.d.download(C2.data(), C2.size()*4);
    cmpF("matmul 64x64 tiled", C1, C2, 1e-5f, "vp/nv");
    cmpF("matmul 64x64 tiled", C1, Cr, 5e-5f, "vp/ref");
  }

  // histogram atomics
  {
    int n = 4096, bins = 17;
    std::vector<int> data(n), h1(bins,0), h2(bins,0), hr(bins,0);
    for (auto& v : data) { v = std::abs(I(rng)); hr[v % bins]++; }
    Buf dd(n*4), dh(bins*4);
    dd.d.upload(data.data(), n*4); dh.d.upload(h1.data(), bins*4);
    vpm::launch(FV("k_histogram"), (n+255)/256,1,1, 256,1,1, 0, (CUdeviceptr)dd.d.p,(CUdeviceptr)dh.d.p, n, bins);
    vpm::sync(); dh.d.download(h1.data(), bins*4);
    dh.d.upload(std::vector<int>(bins,0).data(), bins*4);
    vpm::launch(FN("k_histogram"), (n+255)/256,1,1, 256,1,1, 0, (CUdeviceptr)dd.d.p,(CUdeviceptr)dh.d.p, n, bins);
    vpm::sync(); dh.d.download(h2.data(), bins*4);
    cmpI("histogram", h1, h2, "vp/nv");
    cmpI("histogram", h1, hr, "vp/ref");
  }

  // warp ops
  {
    int n = 256;
    std::vector<float> x(n), o1(n*6), o2(n*6);
    for (auto& v : x) v = U(rng);
    Buf dx(n*4), dout(n*6*4);
    dx.d.upload(x.data(), n*4);
    vpm::launch(FV("k_warp"), 1,1,1, 256,1,1, 0, (CUdeviceptr)dx.d.p,(CUdeviceptr)dout.d.p, n);
    vpm::sync(); dout.d.download(o1.data(), o1.size()*4);
    vpm::launch(FN("k_warp"), 1,1,1, 256,1,1, 0, (CUdeviceptr)dx.d.p,(CUdeviceptr)dout.d.p, n);
    vpm::sync(); dout.d.download(o2.data(), o2.size()*4);
    cmpF("warp shuffles/ballot", o1, o2, 0, "vp/nv");
  }

  // half
  {
    int n = 1024;
    std::vector<float> x(n), y1(n), y2(n);
    for (auto& v : x) v = U(rng);
    Buf dx(n*4), dy(n*4);
    dx.d.upload(x.data(), n*4);
    vpm::launch(FV("k_half"), (n+255)/256,1,1, 256,1,1, 0, (CUdeviceptr)dx.d.p,(CUdeviceptr)dy.d.p, n);
    vpm::sync(); dy.d.download(y1.data(), n*4);
    vpm::launch(FN("k_half"), (n+255)/256,1,1, 256,1,1, 0, (CUdeviceptr)dx.d.p,(CUdeviceptr)dy.d.p, n);
    vpm::sync(); dy.d.download(y2.data(), n*4);
    cmpF("half conversion", y1, y2, 0, "vp/nv");
  }

  // structs + local arrays
  {
    int n = 512;
    std::vector<float> x(n), y1(n), y2(n), yr(n);
    for (auto& v : x) v = U(rng);
    for (int i = 0; i < n; i++) {
      float arr[8]; for (int j = 0; j < 8; j++) arr[j] = x[i] + (float)j;
      int b = i & 7; yr[i] = x[i] * (float)b + arr[b] - arr[7-b];
    }
    Buf dx(n*4), dy(n*4);
    dx.d.upload(x.data(), n*4);
    vpm::launch(FV("k_struct"), (n+255)/256,1,1, 256,1,1, 0, (CUdeviceptr)dx.d.p,(CUdeviceptr)dy.d.p, n);
    vpm::sync(); dy.d.download(y1.data(), n*4);
    vpm::launch(FN("k_struct"), (n+255)/256,1,1, 256,1,1, 0, (CUdeviceptr)dx.d.p,(CUdeviceptr)dy.d.p, n);
    vpm::sync(); dy.d.download(y2.data(), n*4);
    cmpF("structs/local arrays", y1, y2, 5e-5f, "vp/nv");
    cmpF("structs/local arrays", y1, yr, 0, "vp/ref");
  }

  // __ldg
  {
    int n = 1024;
    std::vector<float> x(n), y1(n), y2(n);
    for (auto& v : x) v = U(rng);
    Buf dx(n*4), dy(n*4);
    dx.d.upload(x.data(), n*4);
    vpm::launch(FV("k_ldg"), (n+255)/256,1,1, 256,1,1, 0, (CUdeviceptr)dx.d.p,(CUdeviceptr)dy.d.p, n);
    vpm::sync(); dy.d.download(y1.data(), n*4);
    vpm::launch(FN("k_ldg"), (n+255)/256,1,1, 256,1,1, 0, (CUdeviceptr)dx.d.p,(CUdeviceptr)dy.d.p, n);
    vpm::sync(); dy.d.download(y2.data(), n*4);
    cmpF("__ldg", y1, y2, 0, "vp/nv");
  }

  printf("\n%d passed, %d failed\n", passes, fails);
  return fails ? 1 : 0;
}
