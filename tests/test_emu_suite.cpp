// No-GPU emulator conformance: runs VP MODA PTX on simulated sm_70..sm_89.
#include "../src/emulator/emu.h"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include <algorithm>

static int fails = 0, passes = 0;

static void report(const char* name, const char* arch, double maxdiff, double tol) {
  bool ok = maxdiff <= tol;
  printf("%-24s %-8s maxdiff=%-10.3g %s\n", name, arch, maxdiff, ok ? "OK" : "FAIL");
  if (ok) passes++; else fails++;
}

struct EBuf { uint64_t addr; size_t bytes; };

static EBuf alloc(vpemu::Emulator& e, size_t n) {
  EBuf b; b.bytes = n; b.addr = e.alloc(n); return b;
}
template <class T>
static EBuf upload(vpemu::Emulator& e, const std::vector<T>& v) {
  EBuf b = alloc(e, v.size() * sizeof(T));
  e.write(b.addr, v.data(), b.bytes);
  return b;
}
template <class T>
static std::vector<T> download(vpemu::Emulator& e, EBuf b, size_t n) {
  std::vector<T> v(n);
  e.read(b.addr, v.data(), n * sizeof(T));
  return v;
}

static uint16_t f2h(float value) {
  uint32_t x; memcpy(&x, &value, 4);
  uint32_t sign = (x >> 16) & 0x8000;
  int32_t exp = ((x >> 23) & 0xff) - 127 + 15;
  uint32_t mant = x & 0x7fffff;
  uint16_t out;
  if (((x >> 23) & 0xff) == 0) out = (uint16_t)sign;
  else if (exp >= 31) out = (uint16_t)(sign | 0x7c00 | (mant ? 0x200 : 0));
  else if (exp <= 0) {
    if (exp < -10) out = (uint16_t)sign;
    else {
      mant |= 0x800000;
      int shift = 14 - exp;
      uint32_t m = mant >> shift;
      uint32_t rem = mant & ((1u << shift) - 1);
      uint32_t half = 1u << (shift - 1);
      if (rem > half || (rem == half && (m & 1))) m++;
      out = (uint16_t)(sign | m);
    }
  } else {
    uint32_t m = mant >> 13;
    uint32_t rem = mant & 0x1fff;
    out = (uint16_t)(sign | (exp << 10) | m);
    if (rem > 0x1000 || (rem == 0x1000 && (m & 1))) out++;
  }
  return out;
}
static float h2f(uint16_t h) {
  uint32_t sign = (h >> 15) & 1, exp = (h >> 10) & 0x1f, mant = h & 0x3ff;
  uint32_t f;
  if (exp == 0) {
    if (mant == 0) f = sign << 31;
    else { int e = -1; do { mant <<= 1; e++; } while (!(mant & 0x400)); mant &= 0x3ff; f = (sign << 31) | ((uint32_t)(127 - 15 - e) << 23) | (mant << 13); }
  } else if (exp == 31) f = (sign << 31) | 0x7f800000u | (mant << 13);
  else f = (sign << 31) | ((exp - 15 + 127) << 23) | (mant << 13);
  float out; memcpy(&out, &f, 4); return out;
}

int main(int argc, char** argv) {
  std::string ptx = argc > 1 ? argv[1] : "/tmp/suite.ptx";
  std::mt19937 rng(77);
  std::uniform_real_distribution<float> U(-2.f, 2.f);
  int archs[] = {70, 75, 80, 86, 89};
  for (int ai = 0; ai < 5; ai++) {
    int arch = archs[ai];
    char an[16]; snprintf(an, sizeof(an), "sm_%d", arch);
    vpemu::Emulator e(arch);
    e.loadPTXFile(ptx);
    if (!e.ok()) { printf("load fail: %s\n", e.lastError().c_str()); return 1; }
    auto mk = [&](vpemu::Arg::Kind k, int64_t i, uint64_t u, double f) {
      vpemu::Arg a; a.kind = k; a.i = i; a.u = u; a.f = f; return a;
    };
    auto run = [&](const char* k, int gx, int bx, std::vector<vpemu::Arg> args, int shared = 0, int gy = 1, int by = 1) {
      auto st = e.run(k, gx, gy, 1, bx, by, 1, shared, args);
      if (!e.ok()) { printf("run %s fail: %s\n", k, e.lastError().c_str()); fails++; }
      return st;
    };

    // vecadd
    {
      int n = 4096;
      std::vector<float> a(n), b(n), c(n, 0);
      for (int i = 0; i < n; i++) { a[i] = U(rng); b[i] = U(rng); }
      auto da = upload(e, a), db = upload(e, b), dc = upload(e, c);
      run("k_vecadd", (n+255)/256, 256, {mk(vpemu::Arg::PTR,0,da.addr,0), mk(vpemu::Arg::PTR,0,db.addr,0),
                                         mk(vpemu::Arg::PTR,0,dc.addr,0), mk(vpemu::Arg::I32,n,0,0)});
      auto o = download<float>(e, dc, n);
      double md = 0; for (int i = 0; i < n; i++) md = std::max(md, (double)std::fabs(o[i] - (a[i]+b[i])));
      report("vecadd", an, md, 0);
    }
    // int ops
    {
      int n = 1024;
      std::vector<int> a(n), b(n), c(n, 0);
      std::uniform_int_distribution<int> I(-100000, 100000);
      for (int i = 0; i < n; i++) { a[i] = I(rng); b[i] = I(rng); }
      auto da = upload(e, a), db = upload(e, b), dc = upload(e, c);
      run("k_intops", (n+255)/256, 256, {mk(vpemu::Arg::PTR,0,da.addr,0), mk(vpemu::Arg::PTR,0,db.addr,0),
                                         mk(vpemu::Arg::PTR,0,dc.addr,0), mk(vpemu::Arg::I32,n,0,0)});
      auto o = download<int>(e, dc, n);
      int bad = 0;
      for (int i = 0; i < n; i++) {
        int x = a[i], y = b[i]; unsigned u = (unsigned)x;
        int r = (x << 2) ^ (y >> 1); r += (x & y) | (x ^ 3); r += (int)(u >> 3);
        r -= __builtin_popcount((unsigned)x); r += std::min(x,y) + std::max(x,y);
        r += (x > 0) ? (y < 0 ? 7 : 9) : 11;
        if (o[i] != r) bad++;
      }
      report("int ops", an, bad ? 1 : 0, 0);
    }
    // softmax
    {
      int n = 1000;
      std::vector<float> x(n), y(n, 0);
      for (auto& v : x) v = U(rng) * 3;
      auto dx = upload(e, x), dy = upload(e, y);
      run("k_softmax", 1, 256, {mk(vpemu::Arg::PTR,0,dx.addr,0), mk(vpemu::Arg::PTR,0,dy.addr,0),
                                mk(vpemu::Arg::I32,n,0,0)});
      auto o = download<float>(e, dy, n);
      double mx = -1e30, sum = 0;
      for (auto v : x) mx = std::max(mx, (double)v);
      for (auto v : x) sum += std::exp((double)v - mx);
      double md = 0;
      for (int i = 0; i < n; i++) md = std::max(md, std::fabs(o[i] - std::exp((double)x[i]-mx)/sum));
      report("softmax", an, md, 2e-5);
    }
    // matmul tiled
    {
      int M = 32, N = 32, K = 32;
      std::vector<float> A(M*K), B(K*N), C(M*N, 0);
      for (auto& v : A) v = U(rng);
      for (auto& v : B) v = U(rng);
      auto da = upload(e, A), db = upload(e, B), dc = upload(e, C);
      run("k_matmul_tiled", N/16, 16, {mk(vpemu::Arg::PTR,0,da.addr,0), mk(vpemu::Arg::PTR,0,db.addr,0),
                                       mk(vpemu::Arg::PTR,0,dc.addr,0), mk(vpemu::Arg::I32,M,0,0),
                                       mk(vpemu::Arg::I32,N,0,0), mk(vpemu::Arg::I32,K,0,0)}, 0, M/16, 16);
      auto o = download<float>(e, dc, M*N);
      double md = 0;
      for (int i = 0; i < M; i++) for (int j = 0; j < N; j++) {
        double s = 0; for (int k = 0; k < K; k++) s += (double)A[i*K+k]*B[k*N+j];
        md = std::max(md, std::fabs(o[i*N+j] - s));
      }
      report("matmul tiled", an, md, 2e-5);
    }
    // histogram atomics
    {
      int n = 1024, bins = 13;
      std::vector<int> data(n), h(bins, 0), hr(bins, 0);
      std::uniform_int_distribution<int> I(0, 1 << 20);
      for (auto& v : data) { v = I(rng); hr[v % bins]++; }
      auto dd = upload(e, data), dh = upload(e, h);
      run("k_histogram", (n+255)/256, 256, {mk(vpemu::Arg::PTR,0,dd.addr,0), mk(vpemu::Arg::PTR,0,dh.addr,0),
                                            mk(vpemu::Arg::I32,n,0,0), mk(vpemu::Arg::I32,bins,0,0)});
      auto o = download<int>(e, dh, bins);
      int bad = 0; for (int i = 0; i < bins; i++) if (o[i] != hr[i]) bad++;
      report("histogram atomics", an, bad ? 1 : 0, 0);
    }
    // warp
    {
      int n = 128;
      std::vector<float> x(n), out(n*6, 0), exp(n*6, 0);
      for (auto& v : x) v = U(rng);
      for (int i = 0; i < n; i++) {
        int lane = i & 31;
        float v = x[i];
        float d = lane == 31 ? v : x[i+1];
        float u = lane == 0 ? v : x[i-1];
        float b = x[(i ^ 1)];
        unsigned bal = 0, mask = 0xffffffffu;
        for (int j = 0; j < 32; j++) if (x[(i & ~31) + j] > 0.0f) bal |= 1u << j;
        int pc = __builtin_popcount(bal);
        unsigned bits; memcpy(&bits, &v, 4);
        int cl = __builtin_clz(bits);
        if (bits == 0) cl = 32;
        exp[i*6+0] = d; exp[i*6+1] = u; exp[i*6+2] = b;
        exp[i*6+3] = (float)pc; exp[i*6+4] = 1; exp[i*6+5] = 1 + cl;
        (void)mask;
      }
      auto dx = upload(e, x), dout = upload(e, out);
      run("k_warp", 1, 128, {mk(vpemu::Arg::PTR,0,dx.addr,0), mk(vpemu::Arg::PTR,0,dout.addr,0),
                             mk(vpemu::Arg::I32,n,0,0)});
      auto o = download<float>(e, dout, n*6);
      double md = 0; for (int i = 0; i < n*6; i++) md = std::max(md, (double)std::fabs(o[i] - exp[i]));
      report("warp shuffles/ballot", an, md, 0);
    }
    // half
    {
      int n = 512;
      std::vector<float> x(n), y(n, 0);
      for (auto& v : x) v = U(rng);
      auto dx = upload(e, x), dy = upload(e, y);
      run("k_half", (n+255)/256, 256, {mk(vpemu::Arg::PTR,0,dx.addr,0), mk(vpemu::Arg::PTR,0,dy.addr,0),
                                       mk(vpemu::Arg::I32,n,0,0)});
      auto o = download<float>(e, dy, n);
      double md = 0;
      for (int i = 0; i < n; i++) md = std::max(md, (double)std::fabs(o[i] - h2f(f2h(x[i]*0.5f))*2.0f));
      report("half conversion", an, md, 1e-6);
    }
    // structs
    {
      int n = 256;
      std::vector<float> x(n), y(n, 0), yr(n);
      for (auto& v : x) v = U(rng);
      for (int i = 0; i < n; i++) {
        float arr[8]; for (int j = 0; j < 8; j++) arr[j] = x[i] + (float)j;
        int b = i & 7; yr[i] = x[i] * (float)b + arr[b] - arr[7-b];
      }
      auto dx = upload(e, x), dy = upload(e, y);
      run("k_struct", (n+255)/256, 256, {mk(vpemu::Arg::PTR,0,dx.addr,0), mk(vpemu::Arg::PTR,0,dy.addr,0),
                                         mk(vpemu::Arg::I32,n,0,0)});
      auto o = download<float>(e, dy, n);
      double md = 0; for (int i = 0; i < n; i++) md = std::max(md, (double)std::fabs(o[i] - yr[i]));
      report("structs/local arrays", an, md, 0);
    }
    // ldg
    {
      int n = 512;
      std::vector<float> x(n), y(n, 0);
      for (auto& v : x) v = U(rng);
      auto dx = upload(e, x), dy = upload(e, y);
      run("k_ldg", (n+255)/256, 256, {mk(vpemu::Arg::PTR,0,dx.addr,0), mk(vpemu::Arg::PTR,0,dy.addr,0),
                                      mk(vpemu::Arg::I32,n,0,0)});
      auto o = download<float>(e, dy, n);
      double md = 0; for (int i = 0; i < n; i++) md = std::max(md, (double)std::fabs(o[i] - x[i]*3.0f));
      report("__ldg", an, md, 0);
    }
    printf("  %s: instructions=%llu blocks_per_sm=%d shared=%d\n", an,
           (unsigned long long)0, 0, 0);
  }
  printf("\n%d passed, %d failed\n", passes, fails);
  return fails ? 1 : 0;
}
