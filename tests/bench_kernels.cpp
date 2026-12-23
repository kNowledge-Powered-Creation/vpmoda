// Microbenchmark: VP MODA-generated PTX vs nvcc cubin, same kernels, same GPU.
#include "../src/runtime/vpm.h"
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>
#include <algorithm>

struct Mods { vpm::Module vp, nv; };

static double bench(const std::function<void()>& fn, int iters) {
  for (int i = 0; i < 3; i++) fn();
  vpm::sync();
  vpm::Timer t;
  t.start();
  for (int i = 0; i < iters; i++) fn();
  return t.stop() / iters;
}

int main(int argc, char** argv) {
  const char* suitePtx = argc > 1 ? argv[1] : "/tmp/suite.ptx";
  const char* suiteCub = argc > 2 ? argv[2] : "/tmp/suite_nv.cubin";
  const char* llmPtx = argc > 3 ? argv[3] : "/tmp/llm.ptx";
  const char* llmCub = argc > 4 ? argv[4] : "/tmp/llm_nv.cubin";
  vpm::Device dev;
  Mods S, L;
  S.vp.loadPTXFile(suitePtx); S.nv.loadCubinFile(suiteCub);
  L.vp.loadPTXFile(llmPtx); L.nv.loadCubinFile(llmCub);
  std::mt19937 rng(9);
  std::uniform_real_distribution<float> U(-2.f, 2.f);
  std::uniform_int_distribution<int> I(-1000, 1000);
  printf("{\"gpu\":\"%s\",\"arch\":\"%s\",\"kernels\":[", dev.name, dev.arch().c_str());
  bool first = true;
  auto emit = [&](const char* name, double vp, double nv, long long work) {
    if (!first) printf(",");
    first = false;
    printf("{\"name\":\"%s\",\"vp_ms\":%.5f,\"nvcc_ms\":%.5f,\"ratio\":%.4f,\"work\":%lld}",
           name, vp, nv, nv > 0 ? vp / nv : 0, work);
  };

  // vecadd
  {
    int n = 1 << 22;
    std::vector<float> a(n), b(n);
    for (auto& x : a) x = U(rng);
    for (auto& x : b) x = U(rng);
    vpm::Buffer da(n*4), db(n*4), dc(n*4);
    da.upload(a.data(), n*4); db.upload(b.data(), n*4);
    auto k1 = S.vp.func("k_vecadd"), k2 = S.nv.func("k_vecadd");
    int th=256, g=(n+th-1)/th;
    auto f1=[&]{ vpm::launch(k1,g,1,1,th,1,1,0,(CUdeviceptr)da.p,(CUdeviceptr)db.p,(CUdeviceptr)dc.p,n); };
    auto f2=[&]{ vpm::launch(k2,g,1,1,th,1,1,0,(CUdeviceptr)da.p,(CUdeviceptr)db.p,(CUdeviceptr)dc.p,n); };
    emit("vecadd 4M", bench(f1,80), bench(f2,80), n);
  }
  // int ops
  {
    int n = 1 << 20;
    std::vector<int> a(n), b(n), c(n);
    for (auto& x : a) x = I(rng);
    for (auto& x : b) x = I(rng);
    vpm::Buffer da(n*4), db(n*4), dc(n*4);
    da.upload(a.data(), n*4); db.upload(b.data(), n*4);
    auto k1 = S.vp.func("k_intops"), k2 = S.nv.func("k_intops");
    int th=256, g=(n+th-1)/th;
    auto f1=[&]{ vpm::launch(k1,g,1,1,th,1,1,0,(CUdeviceptr)da.p,(CUdeviceptr)db.p,(CUdeviceptr)dc.p,n); };
    auto f2=[&]{ vpm::launch(k2,g,1,1,th,1,1,0,(CUdeviceptr)da.p,(CUdeviceptr)db.p,(CUdeviceptr)dc.p,n); };
    emit("int ops 1M", bench(f1,80), bench(f2,80), n);
  }
  // math
  {
    int n = 1 << 20;
    std::vector<float> a(n), b(n);
    for (auto& x : a) x = U(rng);
    for (auto& x : b) x = U(rng);
    vpm::Buffer da(n*4), db(n*4), dc(n*4);
    da.upload(a.data(), n*4); db.upload(b.data(), n*4);
    auto k1 = S.vp.func("k_math"), k2 = S.nv.func("k_math");
    int th=256, g=(n+th-1)/th;
    auto f1=[&]{ vpm::launch(k1,g,1,1,th,1,1,0,(CUdeviceptr)da.p,(CUdeviceptr)db.p,(CUdeviceptr)dc.p,n); };
    auto f2=[&]{ vpm::launch(k2,g,1,1,th,1,1,0,(CUdeviceptr)da.p,(CUdeviceptr)db.p,(CUdeviceptr)dc.p,n); };
    emit("float math 1M", bench(f1,60), bench(f2,60), n);
  }
  // double
  {
    int n = 1 << 19;
    std::vector<double> a(n), b(n), c(n);
    for (auto& x : a) x = U(rng);
    for (auto& x : b) x = U(rng);
    vpm::Buffer da(n*8), db(n*8), dc(n*8);
    da.upload(a.data(), n*8); db.upload(b.data(), n*8);
    auto k1 = S.vp.func("k_double"), k2 = S.nv.func("k_double");
    int th=256, g=(n+th-1)/th;
    auto f1=[&]{ vpm::launch(k1,g,1,1,th,1,1,0,(CUdeviceptr)da.p,(CUdeviceptr)db.p,(CUdeviceptr)dc.p,n); };
    auto f2=[&]{ vpm::launch(k2,g,1,1,th,1,1,0,(CUdeviceptr)da.p,(CUdeviceptr)db.p,(CUdeviceptr)dc.p,n); };
    emit("double math 512K", bench(f1,60), bench(f2,60), n);
  }
  // reduce
  {
    int n = 1 << 20;
    std::vector<float> a(n);
    for (auto& x : a) x = U(rng);
    vpm::Buffer da(n*4), dout(4);
    da.upload(a.data(), n*4);
    auto k1 = S.vp.func("k_reduce"), k2 = S.nv.func("k_reduce");
    auto f1=[&]{ dout.zero(); vpm::launch(k1,1,1,1,256,1,1,0,(CUdeviceptr)da.p,(CUdeviceptr)dout.p,n); };
    auto f2=[&]{ dout.zero(); vpm::launch(k2,1,1,1,256,1,1,0,(CUdeviceptr)da.p,(CUdeviceptr)dout.p,n); };
    emit("reduce 1M", bench(f1,80), bench(f2,80), n);
  }
  // softmax
  {
    int n = 4096;
    std::vector<float> a(n);
    for (auto& x : a) x = U(rng)*3;
    vpm::Buffer da(n*4), dy(n*4);
    da.upload(a.data(), n*4);
    auto k1 = S.vp.func("k_softmax"), k2 = S.nv.func("k_softmax");
    auto f1=[&]{ vpm::launch(k1,1,1,1,256,1,1,0,(CUdeviceptr)da.p,(CUdeviceptr)dy.p,n); };
    auto f2=[&]{ vpm::launch(k2,1,1,1,256,1,1,0,(CUdeviceptr)da.p,(CUdeviceptr)dy.p,n); };
    emit("softmax 4096", bench(f1,200), bench(f2,200), n);
  }
  // matmul
  {
    int M=256,N=256,K=256;
    std::vector<float> A(M*K), B(K*N);
    for (auto& x : A) x = U(rng);
    for (auto& x : B) x = U(rng);
    vpm::Buffer dA(M*K*4), dB(K*N*4), dC(M*N*4);
    dA.upload(A.data(), A.size()*4); dB.upload(B.data(), B.size()*4);
    auto k1 = S.vp.func("k_matmul_tiled"), k2 = S.nv.func("k_matmul_tiled");
    auto f1=[&]{ vpm::launch(k1,N/16,M/16,1,16,16,1,0,(CUdeviceptr)dA.p,(CUdeviceptr)dB.p,(CUdeviceptr)dC.p,M,N,K); };
    auto f2=[&]{ vpm::launch(k2,N/16,M/16,1,16,16,1,0,(CUdeviceptr)dA.p,(CUdeviceptr)dB.p,(CUdeviceptr)dC.p,M,N,K); };
    emit("matmul 256^3", bench(f1,40), bench(f2,40), (long long)M*N*K);
  }
  // histogram
  {
    int n = 1 << 20, bins = 64;
    std::vector<int> data(n), hist(bins,0);
    for (auto& x : data) x = (int)(rng() & 0xfffff);
    vpm::Buffer dd(n*4), dh(bins*4);
    dd.upload(data.data(), n*4);
    auto k1 = S.vp.func("k_histogram"), k2 = S.nv.func("k_histogram");
    int th=256,g=(n+th-1)/th;
    auto f1=[&]{ dh.zero(); vpm::launch(k1,g,1,1,th,1,1,0,(CUdeviceptr)dd.p,(CUdeviceptr)dh.p,n,bins); };
    auto f2=[&]{ dh.zero(); vpm::launch(k2,g,1,1,th,1,1,0,(CUdeviceptr)dd.p,(CUdeviceptr)dh.p,n,bins); };
    emit("histogram 1M", bench(f1,60), bench(f2,60), n);
  }
  // warp
  {
    int n = 1 << 16;
    std::vector<float> x(n);
    for (auto& v : x) v = U(rng);
    vpm::Buffer dx(n*4), dout(n*6*4);
    dx.upload(x.data(), n*4);
    auto k1 = S.vp.func("k_warp"), k2 = S.nv.func("k_warp");
    int th=256,g=(n+th-1)/th;
    auto f1=[&]{ vpm::launch(k1,g,1,1,th,1,1,0,(CUdeviceptr)dx.p,(CUdeviceptr)dout.p,n); };
    auto f2=[&]{ vpm::launch(k2,g,1,1,th,1,1,0,(CUdeviceptr)dx.p,(CUdeviceptr)dout.p,n); };
    emit("warp intrinsics", bench(f1,100), bench(f2,100), n);
  }
  // half
  {
    int n = 1 << 20;
    std::vector<float> x(n);
    for (auto& v : x) v = U(rng);
    vpm::Buffer dx(n*4), dy(n*4);
    dx.upload(x.data(), n*4);
    auto k1 = S.vp.func("k_half"), k2 = S.nv.func("k_half");
    int th=256,g=(n+th-1)/th;
    auto f1=[&]{ vpm::launch(k1,g,1,1,th,1,1,0,(CUdeviceptr)dx.p,(CUdeviceptr)dy.p,n); };
    auto f2=[&]{ vpm::launch(k2,g,1,1,th,1,1,0,(CUdeviceptr)dx.p,(CUdeviceptr)dy.p,n); };
    emit("half conversion", bench(f1,80), bench(f2,80), n);
  }
  // struct
  {
    int n = 1 << 18;
    std::vector<float> x(n);
    for (auto& v : x) v = U(rng);
    vpm::Buffer dx(n*4), dy(n*4);
    dx.upload(x.data(), n*4);
    auto k1 = S.vp.func("k_struct"), k2 = S.nv.func("k_struct");
    int th=256,g=(n+th-1)/th;
    auto f1=[&]{ vpm::launch(k1,g,1,1,th,1,1,0,(CUdeviceptr)dx.p,(CUdeviceptr)dy.p,n); };
    auto f2=[&]{ vpm::launch(k2,g,1,1,th,1,1,0,(CUdeviceptr)dx.p,(CUdeviceptr)dy.p,n); };
    emit("structs/local", bench(f1,80), bench(f2,80), n);
  }
  // ldg
  {
    int n = 1 << 22;
    std::vector<float> x(n);
    for (auto& v : x) v = U(rng);
    vpm::Buffer dx(n*4), dy(n*4);
    dx.upload(x.data(), n*4);
    auto k1 = S.vp.func("k_ldg"), k2 = S.nv.func("k_ldg");
    int th=256,g=(n+th-1)/th;
    auto f1=[&]{ vpm::launch(k1,g,1,1,th,1,1,0,(CUdeviceptr)dx.p,(CUdeviceptr)dy.p,n); };
    auto f2=[&]{ vpm::launch(k2,g,1,1,th,1,1,0,(CUdeviceptr)dx.p,(CUdeviceptr)dy.p,n); };
    emit("__ldg 4M", bench(f1,80), bench(f2,80), n);
  }
  // LLM kernels
  {
    int hidden = 896, inter = 4864, heads=14, kvh=2, hd=64, seq=512, vocab=151936;
    std::vector<float> x(hidden), w(hidden), y(inter), g(inter), u(inter), W((size_t)inter*hidden);
    for (auto& v : x) v = U(rng);
    for (auto& v : w) v = U(rng);
    for (auto& v : W) v = U(rng);
    vpm::Buffer dx(hidden*4), dw(hidden*4), dy(inter*4), dg(inter*4), du(inter*4), dW(W.size()*4);
    dx.upload(x.data(), x.size()*4); dw.upload(w.data(), w.size()*4);
    dg.upload(g.data(), g.size()*4); du.upload(u.data(), u.size()*4);
    dW.upload(W.data(), W.size()*4);
    auto r1 = L.vp.func("rmsnorm_f32"), r2 = L.nv.func("rmsnorm_f32");
    auto f1=[&]{ vpm::launch(r1,1,1,1,256,1,1,0,(CUdeviceptr)dx.p,(CUdeviceptr)dw.p,(CUdeviceptr)dy.p,hidden,1e-6f); };
    auto f2=[&]{ vpm::launch(r2,1,1,1,256,1,1,0,(CUdeviceptr)dx.p,(CUdeviceptr)dw.p,(CUdeviceptr)dy.p,hidden,1e-6f); };
    emit("rmsnorm 896", bench(f1,300), bench(f2,300), hidden);

    auto q1 = L.vp.func("gemv_f32"), q2 = L.nv.func("gemv_f32");
    auto g1=[&]{ vpm::launch(q1,(inter+7)/8,1,1,256,1,1,0,(CUdeviceptr)dW.p,(CUdeviceptr)dx.p,(CUdeviceptr)dy.p,inter,hidden); };
    auto g2=[&]{ vpm::launch(q2,(inter+7)/8,1,1,256,1,1,0,(CUdeviceptr)dW.p,(CUdeviceptr)dx.p,(CUdeviceptr)dy.p,inter,hidden); };
    emit("gemv 4864x896", bench(g1,80), bench(g2,80), (long long)inter*hidden);

    std::vector<float> Q(heads*hd), K((size_t)kvh*seq*hd), V((size_t)kvh*seq*hd), O(heads*hd);
    for (auto& v : Q) v = U(rng); for (auto& v : K) v = U(rng); for (auto& v : V) v = U(rng);
    vpm::Buffer dQ(Q.size()*4), dK(K.size()*4), dV(V.size()*4), dO(O.size()*4);
    dQ.upload(Q.data(), Q.size()*4); dK.upload(K.data(), K.size()*4); dV.upload(V.data(), V.size()*4);
    float scale = 1.0f/std::sqrt((float)hd);
    auto a1 = L.vp.func("attention_f32"), a2 = L.nv.func("attention_f32");
    auto h1=[&]{ vpm::launch(a1,heads,1,1,hd,1,1,0,(CUdeviceptr)dQ.p,(CUdeviceptr)dK.p,(CUdeviceptr)dV.p,(CUdeviceptr)dO.p,heads,kvh,hd,seq,seq,scale); };
    auto h2=[&]{ vpm::launch(a2,heads,1,1,hd,1,1,0,(CUdeviceptr)dQ.p,(CUdeviceptr)dK.p,(CUdeviceptr)dV.p,(CUdeviceptr)dO.p,heads,kvh,hd,seq,seq,scale); };
    emit("attention seq512", bench(h1,200), bench(h2,200), (long long)heads*seq*hd*2);

    auto p1 = L.vp.func("rope_f32"), p2 = L.nv.func("rope_f32");
    auto o1=[&]{ vpm::launch(p1,(heads*(hd/2)+127)/128,1,1,128,1,1,0,(CUdeviceptr)dQ.p,heads,hd,17,1e6f); };
    auto o2=[&]{ vpm::launch(p2,(heads*(hd/2)+127)/128,1,1,128,1,1,0,(CUdeviceptr)dQ.p,heads,hd,17,1e6f); };
    emit("rope 14x64", bench(o1,400), bench(o2,400), heads*hd);

    auto s1 = L.vp.func("silu_mul_f32"), s2 = L.nv.func("silu_mul_f32");
    auto t1=[&]{ vpm::launch(s1,(inter+255)/256,1,1,256,1,1,0,(CUdeviceptr)dg.p,(CUdeviceptr)du.p,(CUdeviceptr)dy.p,inter); };
    auto t2=[&]{ vpm::launch(s2,(inter+255)/256,1,1,256,1,1,0,(CUdeviceptr)dg.p,(CUdeviceptr)du.p,(CUdeviceptr)dy.p,inter); };
    emit("silu_mul 4864", bench(t1,300), bench(t2,300), inter);

    auto b1 = L.vp.func("add_bias_f32"), b2 = L.nv.func("add_bias_f32");
    auto u1=[&]{ vpm::launch(b1,4,1,1,256,1,1,0,(CUdeviceptr)dy.p,(CUdeviceptr)dw.p,hidden); };
    auto u2=[&]{ vpm::launch(b2,4,1,1,256,1,1,0,(CUdeviceptr)dy.p,(CUdeviceptr)dw.p,hidden); };
    emit("bias 896", bench(u1,500), bench(u2,500), hidden);

    vpm::Buffer dKV((size_t)kvh*seq*hd*4*2);
    auto kv1 = L.vp.func("kv_store_kv_f32"), kv2 = L.nv.func("kv_store_kv_f32");
    auto kf1=[&]{ vpm::launch(kv1,1,1,1,128,1,1,0,(CUdeviceptr)dKV.p,(CUdeviceptr)dKV.p,(CUdeviceptr)dQ.p,(CUdeviceptr)dQ.p,kvh,seq,hd,17); };
    auto kf2=[&]{ vpm::launch(kv2,1,1,1,128,1,1,0,(CUdeviceptr)dKV.p,(CUdeviceptr)dKV.p,(CUdeviceptr)dQ.p,(CUdeviceptr)dQ.p,kvh,seq,hd,17); };
    emit("kv_store", bench(kf1,400), bench(kf2,400), kvh*hd*2);
  }
  printf("]}\n");
  return 0;
}
