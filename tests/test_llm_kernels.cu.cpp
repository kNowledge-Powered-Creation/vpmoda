#include "../src/runtime/vpm.h"
#include <cmath>
#include <cstdio>
#include <vector>
#include <random>
#include <algorithm>

static float md(const std::vector<float>& a, const std::vector<float>& b) {
  float m = 0; for (size_t i = 0; i < a.size(); i++) m = std::fmax(m, std::fabs(a[i]-b[i])); return m;
}
static void rmsref(const float* x, const float* w, float* y, int n, float eps) {
  double s = 0; for (int i = 0; i < n; i++) s += (double)x[i]*x[i];
  float r = 1.0f/std::sqrt((float)(s/n)+eps);
  for (int i = 0; i < n; i++) y[i] = x[i]*r*w[i];
}
static void gemvref(const std::vector<float>& W, const std::vector<float>& x, std::vector<float>& y, int rows, int cols) {
  for (int r = 0; r < rows; r++) { double s = 0; for (int c = 0; c < cols; c++) s += (double)W[(size_t)r*cols+c]*x[c]; y[r] = (float)s; }
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  const char* ptx = argc > 1 ? argv[1] : "llm.ptx";
  const char* cub = argc > 2 ? argv[2] : "llm.cubin";
  vpm::Device dev;
  vpm::Module mv, mn;
  mv.loadPTXFile(ptx); mn.loadCubinFile(cub);
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> dist(-1.f, 1.f);
  int fails = 0;
  auto cmp = [&](const char* name, const std::vector<float>& a, const std::vector<float>& b, float tol) {
    float d = md(a, b);
    bool ok = d <= tol;
    printf("%-18s maxdiff=%.3g tol=%.1g %s\n", name, d, tol, ok ? "OK" : "FAIL");
    if (!ok) fails++;
  };

  int n = 896;
  std::vector<float> x(n), w(n), y1(n), y2(n), yr(n);
  for (auto& v : x) v = dist(rng); for (auto& v : w) v = dist(rng);
  vpm::Buffer dx(n*4), dw(n*4), dy(n*4);
  dx.upload(x.data(), n*4); dw.upload(w.data(), n*4);
  vpm::launch(mv.func("rmsnorm_f32"), 1,1,1, 256,1,1, 0, (CUdeviceptr)dx.p,(CUdeviceptr)dw.p,(CUdeviceptr)dy.p, n, 1e-6f);
  vpm::sync(); dy.download(y1.data(), n*4);
  vpm::launch(mn.func("rmsnorm_f32"), 1,1,1, 256,1,1, 0, (CUdeviceptr)dx.p,(CUdeviceptr)dw.p,(CUdeviceptr)dy.p, n, 1e-6f);
  vpm::sync(); dy.download(y2.data(), n*4);
  rmsref(x.data(), w.data(), yr.data(), n, 1e-6f);
  cmp("rmsnorm vp/nv", y1, y2, 1e-6f);
  cmp("rmsnorm vp/ref", y1, yr, 2e-5f);

  int rows = 4864, cols = 896;
  std::vector<float> W((size_t)rows*cols), X(cols), Y1(rows), Y2(rows), Yr(rows);
  for (auto& v : W) v = dist(rng); for (auto& v : X) v = dist(rng);
  vpm::Buffer dW(W.size()*4), dX(cols*4), dY(rows*4);
  dW.upload(W.data(), W.size()*4); dX.upload(X.data(), cols*4);
  int thr = 256, blk = (rows + 7) / 8;
  vpm::launch(mv.func("gemv_f32"), blk,1,1, thr,1,1, 0, (CUdeviceptr)dW.p,(CUdeviceptr)dX.p,(CUdeviceptr)dY.p, rows, cols);
  vpm::sync(); dY.download(Y1.data(), rows*4);
  vpm::launch(mn.func("gemv_f32"), blk,1,1, thr,1,1, 0, (CUdeviceptr)dW.p,(CUdeviceptr)dX.p,(CUdeviceptr)dY.p, rows, cols);
  vpm::sync(); dY.download(Y2.data(), rows*4);
  gemvref(W, X, Yr, rows, cols);
  cmp("gemv vp/nv", Y1, Y2, 1e-4f);
  cmp("gemv vp/ref", Y1, Yr, 2e-4f);

  // rope
  int heads = 14, hd = 64, pos = 7;
  int total = heads*hd;
  std::vector<float> R(total), R1, R2;
  for (auto& v : R) v = dist(rng);
  R1 = R; R2 = R;
  vpm::Buffer dR(total*4); dR.upload(R.data(), total*4);
  int rblk = (heads*(hd/2) + 127)/128;
  vpm::launch(mv.func("rope_f32"), rblk,1,1, 128,1,1, 0, (CUdeviceptr)dR.p, heads, hd, pos, 1000000.0f);
  vpm::sync(); dR.download(R1.data(), total*4);
  dR.upload(R.data(), total*4);
  vpm::launch(mn.func("rope_f32"), rblk,1,1, 128,1,1, 0, (CUdeviceptr)dR.p, heads, hd, pos, 1000000.0f);
  vpm::sync(); dR.download(R2.data(), total*4);
  cmp("rope vp/nv", R1, R2, 1e-2f); // trig approximations differ slightly
  for (int i = 0; i < total; i++) if (std::fabs(R1[i]-R2[i]) > 0.5f) { printf("rope diff i=%d vp=%.6f nv=%.6f\n", i, R1[i], R2[i]); break; }
  {
    std::vector<float> Rr = R;
    for (int h = 0; h < heads; h++) for (int p2 = 0; p2 < hd/2; p2++) {
      float freq = std::pow(1000000.0f, -2.0f*p2/(float)hd);
      float ang = pos*freq; float c = std::cos(ang), s2 = std::sin(ang);
      float a0 = Rr[h*hd+p2], a1 = Rr[h*hd+p2+hd/2];
      Rr[h*hd+p2] = a0*c - a1*s2; Rr[h*hd+p2+hd/2] = a0*s2 + a1*c;
    }
    cmp("rope vp/ref", R1, Rr, 2e-4f);
    cmp("rope nv/ref", R2, Rr, 2e-4f);
  }

  // attention
  int seq = 37, nkv = 2;
  std::vector<float> Q(heads*hd), K((size_t)nkv*seq*hd), V((size_t)nkv*seq*hd), O1(heads*hd), O2(heads*hd);
  for (auto& v : Q) v = dist(rng); for (auto& v : K) v = dist(rng); for (auto& v : V) v = dist(rng);
  vpm::Buffer dQ(Q.size()*4), dK(K.size()*4), dV(V.size()*4), dO(O1.size()*4);
  dQ.upload(Q.data(), Q.size()*4); dK.upload(K.data(), K.size()*4); dV.upload(V.data(), V.size()*4);
  float scale = 1.0f / std::sqrt((float)hd);
  vpm::launch(mv.func("attention_f32"), heads,1,1, hd,1,1, 0, (CUdeviceptr)dQ.p,(CUdeviceptr)dK.p,(CUdeviceptr)dV.p,(CUdeviceptr)dO.p, heads, nkv, hd, seq, seq, scale);
  vpm::sync(); dO.download(O1.data(), O1.size()*4);
  vpm::launch(mn.func("attention_f32"), heads,1,1, hd,1,1, 0, (CUdeviceptr)dQ.p,(CUdeviceptr)dK.p,(CUdeviceptr)dV.p,(CUdeviceptr)dO.p, heads, nkv, hd, seq, seq, scale);
  vpm::sync(); dO.download(O2.data(), O2.size()*4);
  cmp("attention vp/nv", O1, O2, 1e-5f);
  {
    std::vector<float> Or(O1.size());
    for (int h = 0; h < heads; h++) {
      int kvh = h / (heads/nkv);
      std::vector<float> sc(seq); float mx = -1e30f;
      for (int i = 0; i < seq; i++) { double s = 0; for (int d = 0; d < hd; d++) s += (double)Q[h*hd+d]*K[((size_t)kvh*seq+i)*hd+d]; sc[i]=s*scale; mx=std::fmax(mx,sc[i]); }
      double sum=0; for (int i=0;i<seq;i++){ sc[i]=std::exp(sc[i]-mx); sum+=sc[i]; }
      for (int d=0; d<hd; d++){ double a=0; for(int i=0;i<seq;i++) a += sc[i]/sum*V[((size_t)kvh*seq+i)*hd+d]; Or[h*hd+d]=a; }
    }
    cmp("attention vp/ref", O1, Or, 2e-5f);
    cmp("attention nv/ref", O2, Or, 2e-5f);
    for (int i=0;i<heads*hd;i++) if (std::fabs(O1[i]-O2[i])>1e-3f) { printf("attn diff i=%d vp=%.6f nv=%.6f ref=%.6f\n", i, O1[i], O2[i], Or[i]); break; }
  }

  // silu
  std::vector<float> G(1000), U(1000), S1(1000), S2(1000);
  for (auto& v : G) v = dist(rng)*3; for (auto& v : U) v = dist(rng);
  vpm::Buffer dG(4000), dU(4000), dS(4000);
  dG.upload(G.data(), 4000); dU.upload(U.data(), 4000);
  vpm::launch(mv.func("silu_mul_f32"), 4,1,1, 256,1,1, 0, (CUdeviceptr)dG.p,(CUdeviceptr)dU.p,(CUdeviceptr)dS.p, 1000);
  vpm::sync(); dS.download(S1.data(), 4000);
  vpm::launch(mn.func("silu_mul_f32"), 4,1,1, 256,1,1, 0, (CUdeviceptr)dG.p,(CUdeviceptr)dU.p,(CUdeviceptr)dS.p, 1000);
  vpm::sync(); dS.download(S2.data(), 4000);
  cmp("silu vp/nv", S1, S2, 1e-6f);

  {
    int sq = 1;
    std::vector<float> K1(nkv*hd), V1(nkv*hd), Oa(heads*hd), Ob(heads*hd);
    for (auto& v : K1) v = dist(rng); for (auto& v : V1) v = dist(rng);
    vpm::Buffer dK1(K1.size()*4), dV1(V1.size()*4), dOa(Oa.size()*4);
    dK1.upload(K1.data(), K1.size()*4); dV1.upload(V1.data(), V1.size()*4);
    vpm::launch(mv.func("attention_f32"), heads,1,1, hd,1,1, 0, (CUdeviceptr)dQ.p,(CUdeviceptr)dK1.p,(CUdeviceptr)dV1.p,(CUdeviceptr)dOa.p, heads, nkv, hd, sq, sq, scale);
    vpm::sync(); dOa.download(Oa.data(), Oa.size()*4);
    printf("attn seq1: out[0]=%.6f v[0]=%.6f out[64]=%.6f v[64]=%.6f\n", Oa[0], V1[0], Oa[64], V1[64]);
  }
  {
    int bigSeq = 1500;
    std::vector<float> Q2(heads*hd), K2((size_t)nkv*bigSeq*hd), V2((size_t)nkv*bigSeq*hd), A1(heads*hd), A2(heads*hd);
    for (auto& v : Q2) v = dist(rng); for (auto& v : K2) v = dist(rng); for (auto& v : V2) v = dist(rng);
    vpm::Buffer dQ2(Q2.size()*4), dK2(K2.size()*4), dV2(V2.size()*4), dA2(A1.size()*4);
    dQ2.upload(Q2.data(), Q2.size()*4); dK2.upload(K2.data(), K2.size()*4); dV2.upload(V2.data(), V2.size()*4);
    vpm::launch(mv.func("attention_f32"), heads,1,1, hd,1,1, 0, (CUdeviceptr)dQ2.p,(CUdeviceptr)dK2.p,(CUdeviceptr)dV2.p,(CUdeviceptr)dA2.p, heads, nkv, hd, bigSeq, bigSeq, scale);
    vpm::sync(); dA2.download(A1.data(), A1.size()*4);
    vpm::launch(mn.func("attention_f32"), heads,1,1, hd,1,1, 0, (CUdeviceptr)dQ2.p,(CUdeviceptr)dK2.p,(CUdeviceptr)dV2.p,(CUdeviceptr)dA2.p, heads, nkv, hd, bigSeq, bigSeq, scale);
    vpm::sync(); dA2.download(A2.data(), A2.size()*4);
    cmp("attention seq1500", A1, A2, 1e-5f);
  }
  printf(fails ? "RESULT: FAIL (%d)\n" : "RESULT: PASS\n", fails);
  return fails ? 1 : 0;
}
