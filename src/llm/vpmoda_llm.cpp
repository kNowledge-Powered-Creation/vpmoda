// VP MODA LLM inference engine (Qwen2 architecture, fp32).
// All compute kernels are compiled by VP MODA (or nvcc for A/B benchmarking).
#include "../runtime/vpm.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

using vpm::checkCU;

extern "C" const char* vpm_llm_ptx_data;
extern "C" const int vpm_llm_ptx_lines;
extern "C" const int vpm_llm_ptx_entries;
extern "C" const unsigned char vpm_llm_cubin[];
extern "C" const unsigned vpm_llm_cubin_size;

struct Tensor {
  CUdeviceptr p = 0;
  std::vector<int> dims;
  size_t count = 0;
};

static const char* kEos = "";

struct Engine {
  vpm::Device dev;
  vpm::Module mod;
  std::string backend;
  int vocab, hidden, nLayers, nHeads, nKV, headDim, inter, maxSeq;
  float eps, ropeTheta;
  std::vector<float> hostData;
  vpm::Buffer arena;
  std::map<std::string, Tensor> tensors;

  struct Layer {
    CUdeviceptr ln1, wq, bq, wk, bk, wv, bv, wo, ln2, wg, wu, wd;
    CUdeviceptr kcache, vcache;
  };
  std::vector<Layer> layers;
  CUdeviceptr embed, finalNorm;

  vpm::Buffer bHidden, bXn, bQ, bK, bV, bAttn, bGate, bUp, bAct, bDown, bLogits, bIdx;
  float* hLogits = nullptr;
  size_t kvBytes = 0;
  vpm::Buffer kv;

  int pos = 0;
  long long kernelCount = 0;
  std::map<std::string, std::pair<double,int>> prof;

  Engine(const std::string& modelPath, const std::string& be) : backend(be) {
    loadModel(modelPath);
    initMemory();
    if (be == "nvcc") {
      if (vpm_llm_cubin_size == 0) throw std::runtime_error("nvcc backend not embedded");
      checkCU(cuModuleLoadData(&mod.mod, vpm_llm_cubin), "cuModuleLoadData(cubin)");
    } else {
      mod.loadPTX(vpm_llm_ptx_data);
    }
  }

  void loadModel(const std::string& path) {
    int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0) throw std::runtime_error("cannot open model " + path);
    struct stat st;
    fstat(fd, &st);
    size_t fsz = st.st_size;
    const uint8_t* base = (const uint8_t*)mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) throw std::runtime_error("mmap failed");
    const uint8_t* p = base;
    if (memcmp(p, "VPMMODA1", 8)) throw std::runtime_error("bad model magic");
    p += 8;
    uint32_t version, nt;
    memcpy(&version, p, 4); p += 4;
    uint32_t u[7];
    memcpy(u, p, 28); p += 28;
    vocab = u[0]; hidden = u[1]; nLayers = u[2]; nHeads = u[3];
    nKV = u[4]; headDim = u[5]; inter = u[6];
    uint32_t mseq, nT;
    memcpy(&mseq, p, 4); p += 4;
    memcpy(&nT, p, 4); p += 4;
    maxSeq = mseq;
    memcpy(&eps, p, 4); p += 4;
    memcpy(&ropeTheta, p, 4); p += 4;
    struct Raw { std::string name; std::vector<int> dims; uint64_t off, bytes; };
    std::vector<Raw> raw;
    for (uint32_t i = 0; i < nT; i++) {
      uint32_t nl; memcpy(&nl, p, 4); p += 4;
      std::string name((const char*)p, nl); p += nl;
      uint32_t nd; memcpy(&nd, p, 4); p += 4;
      std::vector<int> dims(nd);
      for (uint32_t d = 0; d < nd; d++) { uint32_t x; memcpy(&x, p, 4); p += 4; dims[d] = x; }
      uint64_t off, bytes;
      memcpy(&off, p, 8); p += 8;
      memcpy(&bytes, p, 8); p += 8;
      raw.push_back({name, dims, off, bytes});
    }
    uint64_t dataBytes;
    memcpy(&dataBytes, p, 8); p += 8;
    size_t dataBase = p - base;
    if (dataBase + dataBytes > fsz) throw std::runtime_error("truncated model file");
    fprintf(stderr, "[vpmoda_llm] model: vocab=%d hidden=%d layers=%d heads=%d kv=%d hd=%d inter=%d seq=%d tensors=%u\n",
            vocab, hidden, nLayers, nHeads, nKV, headDim, inter, maxSeq, nT);
    arena.alloc(dataBytes);
    checkCU(cuMemcpyHtoD(arena.p, base + dataBase, dataBytes), "model upload");
    for (auto& r : raw) {
      Tensor t;
      t.p = arena.p + r.off;
      t.dims = r.dims;
      t.count = 1;
      for (int d : r.dims) t.count *= d;
      tensors[r.name] = t;
    }
    munmap((void*)base, fsz);
    close(fd);

    layers.resize(nLayers);
    kvBytes = (size_t)nLayers * 2 * nKV * maxSeq * headDim * 4;
    kv.alloc(kvBytes);
    size_t layerKV = (size_t)2 * nKV * maxSeq * headDim * 4;
    for (int i = 0; i < nLayers; i++) {
      std::string pre = "model.layers." + std::to_string(i) + ".";
      Layer& L = layers[i];
      L.ln1 = T(pre + "input_layernorm.weight");
      L.wq = T(pre + "self_attn.q_proj.weight"); L.bq = T(pre + "self_attn.q_proj.bias");
      L.wk = T(pre + "self_attn.k_proj.weight"); L.bk = T(pre + "self_attn.k_proj.bias");
      L.wv = T(pre + "self_attn.v_proj.weight"); L.bv = T(pre + "self_attn.v_proj.bias");
      L.wo = T(pre + "self_attn.o_proj.weight");
      L.ln2 = T(pre + "post_attention_layernorm.weight");
      L.wg = T(pre + "mlp.gate_proj.weight");
      L.wu = T(pre + "mlp.up_proj.weight");
      L.wd = T(pre + "mlp.down_proj.weight");
      L.kcache = kv.p + (size_t)i * layerKV;
      L.vcache = L.kcache + (size_t)nKV * maxSeq * headDim * 4;
    }
    embed = T("model.embed_tokens.weight");
    finalNorm = T("model.norm.weight");
    if (tensors.count("lm_head.weight")) embedHead = T("lm_head.weight");
    else embedHead = embed;
  }
  CUdeviceptr embedHead = 0;

  CUdeviceptr T(const std::string& n) {
    auto it = tensors.find(n);
    if (it == tensors.end()) throw std::runtime_error("missing tensor " + n);
    return it->second.p;
  }

  void initMemory() {
    bHidden.alloc(hidden * 4);
    bXn.alloc(hidden * 4);
    bQ.alloc((nHeads * headDim) * 4);
    bK.alloc((nKV * headDim) * 4);
    bV.alloc((nKV * headDim) * 4);
    bAttn.alloc((nHeads * headDim) * 4);
    bGate.alloc((size_t)inter * 4);
    bUp.alloc((size_t)inter * 4);
    bAct.alloc((size_t)inter * 4);
    bDown.alloc(hidden * 4);
    bLogits.alloc((size_t)vocab * 4);
    bIdx.alloc(4);
    checkCU(cuMemHostAlloc((void**)&hLogits, (size_t)vocab * 4, CU_MEMHOSTALLOC_PORTABLE), "pinned logits");
  }

  CUfunction K(const char* n) { return mod.func(n); }

  template <class F>
  void kernel(const char* name, F&& f) {
    if (profiling) {
      CUevent a, b;
      cuEventCreate(&a, 0); cuEventCreate(&b, 0);
      cuEventRecord(a, 0);
      f();
      cuEventRecord(b, 0);
      cuEventSynchronize(b);
      float ms = 0; cuEventElapsedTime(&ms, a, b);
      auto& e = prof[name];
      e.first += ms; e.second += 1;
      cuEventDestroy(a); cuEventDestroy(b);
    } else {
      f();
    }
    kernelCount++;
  }

  bool profiling = false;

  void gemv(CUdeviceptr W, CUdeviceptr x, CUdeviceptr y, int rows, int cols) {
    int blocks = (rows + 7) / 8;
    kernel("gemv", [&] {
      vpm::launch(K("gemv_f32"), blocks, 1, 1, 256, 1, 1, 0, W, x, y, rows, cols);
    });
  }
  void bias(CUdeviceptr y, CUdeviceptr b, int n) {
    kernel("bias", [&] {
      vpm::launch(K("add_bias_f32"), (n + 255) / 256, 1, 1, 256, 1, 1, 0, y, b, n);
    });
  }
  void rms(CUdeviceptr x, CUdeviceptr w, CUdeviceptr y, int n) {
    kernel("rmsnorm", [&] {
      vpm::launch(K("rmsnorm_f32"), 1, 1, 1, 256, 1, 1, 0, x, w, y, n, eps);
    });
  }
  void rope(CUdeviceptr x, int heads, int pos) {
    int pairs = heads * (headDim / 2);
    kernel("rope", [&] {
      vpm::launch(K("rope_f32"), (pairs + 127) / 128, 1, 1, 128, 1, 1, 0, x, heads, headDim, pos, ropeTheta);
    });
  }
  void kvstore(CUdeviceptr cache, CUdeviceptr src, int kvh, int pos) {
    kernel("kv_store", [&] {
      vpm::launch(K("kv_store_f32"), (headDim + 63) / 64, 1, 1, 64, 1, 1, 0, cache, src, kvh, maxSeq, headDim, pos);
    });
  }
  void kvstoreKV(CUdeviceptr kc, CUdeviceptr vc, CUdeviceptr k, CUdeviceptr v, int pos) {
    kernel("kv_store", [&] {
      vpm::launch(K("kv_store_kv_f32"), (nKV * headDim + 127) / 128, 1, 1, 128, 1, 1, 0,
                  kc, vc, k, v, nKV, maxSeq, headDim, pos);
    });
  }
  void attn(CUdeviceptr q, CUdeviceptr kc, CUdeviceptr vc, CUdeviceptr out, int n) {
    float scale = 1.0f / std::sqrt((float)headDim);
    kernel("attention", [&] {
      vpm::launch(K("attention_f32"), nHeads, 1, 1, headDim, 1, 1, 0, q, kc, vc, out,
                  nHeads, nKV, headDim, n, maxSeq, scale);
    });
  }
  void silu(CUdeviceptr g, CUdeviceptr u, CUdeviceptr y, int n) {
    kernel("silu_mul", [&] {
      vpm::launch(K("silu_mul_f32"), (n + 255) / 256, 1, 1, 256, 1, 1, 0, g, u, y, n);
    });
  }
  void add(CUdeviceptr y, CUdeviceptr x, int n) {
    kernel("residual_add", [&] {
      vpm::launch(K("residual_add_f32"), (n + 255) / 256, 1, 1, 256, 1, 1, 0, y, x, n);
    });
  }
  void gather(int id) {
    kernel("gather", [&] {
      vpm::launch(K("gather_f32"), 1, 1, 1, 1024, 1, 1, 0, embed, hidden, id, bHidden.p);
    });
  }

  void forwardLayer(int li, int p, bool withLogits) {
    Layer& L = layers[li];
    rms(bHidden.p, L.ln1, bXn.p, hidden);
    gemv(L.wq, bXn.p, bQ.p, nHeads * headDim, hidden);   bias(bQ.p, L.bq, nHeads * headDim);
    gemv(L.wk, bXn.p, bK.p, nKV * headDim, hidden);      bias(bK.p, L.bk, nKV * headDim);
    gemv(L.wv, bXn.p, bV.p, nKV * headDim, hidden);      bias(bV.p, L.bv, nKV * headDim);
    rope(bQ.p, nHeads, p);
    rope(bK.p, nKV, p);
    kvstoreKV(L.kcache, L.vcache, bK.p, bV.p, p);
    attn(bQ.p, L.kcache, L.vcache, bAttn.p, p + 1);
    gemv(L.wo, bAttn.p, bDown.p, hidden, nHeads * headDim);
    add(bHidden.p, bDown.p, hidden);
    rms(bHidden.p, L.ln2, bXn.p, hidden);
    gemv(L.wg, bXn.p, bGate.p, inter, hidden);
    gemv(L.wu, bXn.p, bUp.p, inter, hidden);
    silu(bGate.p, bUp.p, bAct.p, inter);
    gemv(L.wd, bAct.p, bDown.p, hidden, inter);
    add(bHidden.p, bDown.p, hidden);
    (void)withLogits;
  }

  void forward(int id, int p, bool withLogits) {
    gather(id);
    for (int l = 0; l < nLayers; l++) forwardLayer(l, p, false);
    rms(bHidden.p, finalNorm, bXn.p, hidden);
    if (withLogits) {
      gemv(embedHead, bXn.p, bLogits.p, vocab, hidden);
    }
    pos = p + 1;
  }

  void downloadLogits() {
    kernel("logits_copy", [&] {
      checkCU(cuMemcpyDtoH(hLogits, bLogits.p, (size_t)vocab * 4), "logits download");
    });
  }

  std::vector<std::pair<float,int>> cand;

  int sample(float temperature, int topk, float topp, std::mt19937& rng) {
    if (temperature <= 0.0f) {
      int best = 0; float bv = hLogits[0];
      for (int i = 1; i < vocab; i++) if (hLogits[i] > bv) { bv = hLogits[i]; best = i; }
      return best;
    }
    float mx = hLogits[0];
    for (int i = 1; i < vocab; i++) mx = std::max(mx, hLogits[i]);
    bool useAll = (topk <= 0 || topk >= vocab);
    int n = useAll ? vocab : topk;
    cand.resize(vocab);
    auto& v = cand;
    for (int i = 0; i < vocab; i++) v[i] = {hLogits[i], i};
    if (!useAll) {
      std::partial_sort(v.begin(), v.begin() + n, v.begin() + vocab, std::greater<>());
    } else if (topp > 0 && topp < 1.0f) {
      std::sort(v.begin(), v.begin() + vocab, std::greater<>());
    }
    double sum = 0;
    for (int i = 0; i < n; i++) {
      v[i].first = std::exp((v[i].first - mx) / temperature);
      sum += v[i].first;
    }
    int keep = n;
    if (topp > 0 && topp < 1.0f) {
      double c = 0;
      for (int i = 0; i < n; i++) { c += v[i].first / sum; if (c >= topp) { keep = i + 1; break; } }
    }
    double s2 = 0;
    for (int i = 0; i < keep; i++) s2 += v[i].first;
    std::uniform_real_distribution<double> dist(0.0, s2);
    double r = dist(rng);
    double c = 0;
    for (int i = 0; i < keep; i++) { c += v[i].first; if (r <= c) return v[i].second; }
    return v[keep - 1].second;
  }

  std::string jsonStats(int tokens, double ms, double prefillMs, int promptTokens) {
    std::ostringstream o;
    o.setf(std::ios::fixed); o.precision(3);
    o << "{";
    o << "\"backend\":\"" << backend << "\",";
    o << "\"gpu\":\"" << dev.name << "\",";
    o << "\"arch\":\"" << dev.arch() << "\",";
    o << "\"sm_count\":" << dev.smCount << ",";
    o << "\"vram_gb\":" << (dev.memBytes / 1e9) << ",";
    o << "\"model\":{\"vocab\":" << vocab << ",\"hidden\":" << hidden << ",\"layers\":" << nLayers
      << ",\"heads\":" << nHeads << ",\"kv_heads\":" << nKV << ",\"head_dim\":" << headDim
      << ",\"inter\":" << inter << ",\"max_seq\":" << maxSeq << "},";
    o << "\"compiler\":{\"name\":\"VP MODA 1.0.0\",\"ptx_lines\":" << vpm_llm_ptx_lines
      << ",\"kernels\":" << vpm_llm_ptx_entries << "},";
    o << "\"tokens\":" << tokens << ",\"ms\":" << ms << ",\"tok_s\":" << (ms > 0 ? tokens * 1000.0 / ms : 0)
      << ",\"prefill_tokens\":" << promptTokens << ",\"prefill_ms\":" << prefillMs << ",";
    o << "\"kernels_launched\":" << kernelCount;
    if (!prof.empty()) {
      o << ",\"profile\":{";
      std::vector<std::pair<std::string, std::pair<double,int>>> pv(prof.begin(), prof.end());
      std::sort(pv.begin(), pv.end(), [](auto& a, auto& b){ return a.second.first > b.second.first; });
      for (size_t i = 0; i < pv.size(); i++) {
        if (i) o << ",";
        o << "\"" << pv[i].first << "\":" << pv[i].second.first;
      }
      o << "}";
    }
    o << "}";
    return o.str();
  }

  int generate(const std::vector<int>& ids, int maxTokens, float temp, int topk, float topp,
               unsigned seed, bool doProfile) {
    pos = 0;
    kernelCount = 0;
    vpm::Timer timer;
    timer.start();
    int prompt = (int)ids.size();
    // prefill (decode-style)
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < prompt; i++) {
      bool last = (i == prompt - 1);
      forward(ids[i], i, last);
    }
    vpm::sync();
    auto t1 = std::chrono::high_resolution_clock::now();
    double prefillMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    downloadLogits();
    std::mt19937 rng(seed);
    int produced = 0;
    std::vector<int> outIds;
    for (int i = 0; i < maxTokens; i++) {
      if (pos >= maxSeq) break;
      int id = sample(temp, topk, topp, rng);
      outIds.push_back(id);
      printf("TOKEN %d\n", id);
      fflush(stdout);
      produced++;
      if (id == 151645 || id == 151643) break;
      forward(id, pos, true);
      downloadLogits();
    }
    double ms = timer.stop();
    printf("STATS %s\n", jsonStats(produced, ms, prefillMs, prompt).c_str());
    fflush(stdout);
    printf("DONE %d %.3f\n", produced, ms);
    fflush(stdout);
    if (doProfile) {
      profileOnce(ids.empty() ? 1 : ids[0], prompt - 1);
    }
    return 0;
  }

  void profileOnce(int id, int p) {
    prof.clear();
    profiling = true;
    forward(id, p, true);
    vpm::sync();
    profiling = false;
    printf("PROFILE %s\n", jsonStats(1, 0, 0, 1).c_str());
    fflush(stdout);
    prof.clear();
  }

  int logitsToFile(const std::vector<int>& ids, const char* path) {
    pos = 0;
    for (size_t i = 0; i < ids.size(); i++) forward(ids[i], (int)i, i + 1 == ids.size());
    vpm::sync();
    downloadLogits();
    FILE* f = fopen(path, "wb");
    if (!f) return 2;
    fwrite(hLogits, 4, vocab, f);
    fclose(f);
    printf("LOGITS_OK %s %d\n", path, vocab);
    return 0;
  }
};

static std::vector<int> parseIds(const std::string& s) {
  std::vector<int> v;
  size_t i = 0;
  if (s == "-") return v;
  while (i < s.size()) {
    size_t j = s.find(',', i);
    if (j == std::string::npos) j = s.size();
    if (j > i) v.push_back(atoi(s.substr(i, j - i).c_str()));
    i = j + 1;
  }
  return v;
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  std::string model = "models/qwen_vpm.bin";
  std::string backend = "vpmoda";
  bool profile = false;
  std::vector<int> cliIds;
  int cliMax = 32;
  std::string logitsPath;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--model" && i + 1 < argc) model = argv[++i];
    else if (a == "--backend" && i + 1 < argc) backend = argv[++i];
    else if (a == "--ids" && i + 1 < argc) cliIds = parseIds(argv[++i]);
    else if (a == "--max" && i + 1 < argc) cliMax = atoi(argv[++i]);
    else if (a == "--profile") profile = true;
    else if (a == "--logits" && i + 1 < argc) logitsPath = argv[++i];
    else if (a == "--help") {
      printf("vpmoda_llm --model model.bin [--backend vpmoda|nvcc] [--ids 1,2] [--max N] [--profile] [--logits out.bin]\n");
      return 0;
    }
  }
  try {
    Engine eng(model, backend);
    if (!logitsPath.empty()) return eng.logitsToFile(cliIds, logitsPath.c_str());
    if (!cliIds.empty()) {
      eng.profiling = false;
      eng.generate(cliIds, cliMax, 0.0f, 0, 1.0f, 1, profile);
      return 0;
    }
    printf("READY %s\n", eng.jsonStats(0, 0, 0, 0).c_str());
    std::string line;
    while (std::getline(std::cin, line)) {
      std::istringstream ss(line);
      std::string cmd;
      ss >> cmd;
      if (cmd == "QUIT") break;
      if (cmd == "PING") { printf("PONG\n"); continue; }
      if (cmd == "GEN") {
        std::string ids; int maxT = 32; float temp = 0.7f, topP = 0.9f; int topK = 40; unsigned seed = 1;
        ss >> ids >> maxT >> temp >> topK >> topP >> seed;
        eng.profiling = false;
        eng.generate(parseIds(ids), maxT, temp, topK, topP, seed, profile);
      } else if (cmd == "PROFILE") {
        std::string ids; ss >> ids;
        auto v = parseIds(ids);
        eng.profileOnce(v.empty() ? 1 : v[0], 0);
      } else if (cmd == "LOGITS") {
        std::string ids, path; ss >> ids >> path;
        eng.logitsToFile(parseIds(ids), path.c_str());
      } else {
        printf("ERROR unknown command %s\n", cmd.c_str());
      }
    }
    return 0;
  } catch (std::exception& e) {
    fprintf(stderr, "vpmoda_llm: %s\n", e.what());
    printf("ERROR %s\n", e.what());
    return 1;
  }
}
