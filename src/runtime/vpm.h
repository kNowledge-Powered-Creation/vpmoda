// VP MODA minimal CUDA driver runtime (host side).
#pragma once
#include <cuda.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <stdexcept>

namespace vpm {

inline void checkCU(CUresult r, const char* what) {
  if (r != CUDA_SUCCESS) {
    const char* s = "unknown";
    cuGetErrorString(r, &s);
    throw std::runtime_error(std::string(what) + " failed: " + s);
  }
}

struct Device {
  CUdevice dev;
  CUcontext ctx;
  char name[256];
  int ccMajor, ccMinor;
  int smCount;
  size_t memBytes;

  Device(int ordinal = 0) {
    checkCU(cuInit(0), "cuInit");
    checkCU(cuDeviceGet(&dev, ordinal), "cuDeviceGet");
    checkCU(cuDevicePrimaryCtxRetain(&ctx, dev), "cuDevicePrimaryCtxRetain");
    checkCU(cuCtxSetCurrent(ctx), "cuCtxSetCurrent");
    cuDeviceGetName(name, sizeof(name), dev);
    cuDeviceGetAttribute(&ccMajor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
    cuDeviceGetAttribute(&ccMinor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
    cuDeviceGetAttribute(&smCount, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
    cuDeviceTotalMem(&memBytes, dev);
  }
  ~Device() { if (ctx) cuDevicePrimaryCtxRelease(dev); }
  std::string arch() const { return "sm_" + std::to_string(ccMajor * 10 + ccMinor); }
};

struct Module {
  CUmodule mod = nullptr;
  Module() = default;
  Module(const Module&) = delete;
  Module& operator=(const Module&) = delete;
  Module(Module&& o) noexcept : mod(o.mod) { o.mod = nullptr; }
  Module& operator=(Module&& o) noexcept { if (this != &o) { release(); mod = o.mod; o.mod = nullptr; } return *this; }
  ~Module() { release(); }
  void release() { if (mod) { cuModuleUnload(mod); mod = nullptr; } }

  void loadPTX(const std::string& ptx, const char* logFile = nullptr) {
    CUjit_option opts[2];
    void* vals[2];
    char log[8192] = {0};
    int logSize = 0;
    opts[0] = CU_JIT_ERROR_LOG_BUFFER; vals[0] = log;
    opts[1] = CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES; vals[1] = (void*)(uintptr_t)sizeof(log);
    CUresult r = cuModuleLoadDataEx(&mod, ptx.c_str(), 2, opts, vals);
    if (r != CUDA_SUCCESS) {
      std::string msg = std::string("cuModuleLoadDataEx failed: ") + log;
      if (logFile) { FILE* f = fopen(logFile, "w"); if (f) { fputs(log, f); fclose(f); } }
      throw std::runtime_error(msg);
    }
  }
  void loadPTXFile(const std::string& path) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) throw std::runtime_error("cannot open PTX " + path);
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::string s(n, '\0'); size_t got = fread(&s[0], 1, n, f); fclose(f);
    s.resize(got);
    loadPTX(s);
  }
  void loadCubinFile(const std::string& path) {
    checkCU(cuModuleLoad(&mod, path.c_str()), "cuModuleLoad");
  }
  CUfunction func(const std::string& name) {
    CUfunction f = nullptr;
    checkCU(cuModuleGetFunction(&f, mod, name.c_str()), ("cuModuleGetFunction " + name).c_str());
    return f;
  }
};

struct Buffer {
  CUdeviceptr p = 0;
  size_t bytes = 0;
  Buffer() = default;
  explicit Buffer(size_t n) { alloc(n); }
  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  ~Buffer() { if (p) cuMemFree(p); }
  void alloc(size_t n) { bytes = n; checkCU(cuMemAlloc(&p, n), "cuMemAlloc"); }
  void upload(const void* src, size_t n) { checkCU(cuMemcpyHtoD(p, src, n), "cuMemcpyHtoD"); }
  void download(void* dst, size_t n) const { checkCU(cuMemcpyDtoH(dst, p, n), "cuMemcpyDtoH"); }
  void zero() { checkCU(cuMemsetD8(p, 0, bytes), "cuMemsetD8"); }
};

template <class... Args>
inline void launch(CUfunction f, unsigned gx, unsigned gy, unsigned gz,
                   unsigned bx, unsigned by, unsigned bz, unsigned shmem, Args... args) {
  void* p[] = {(void*)&args...};
  checkCU(cuLaunchKernel(f, gx, gy, gz, bx, by, bz, shmem, nullptr, p, nullptr), "cuLaunchKernel");
}

inline void sync() { checkCU(cuCtxSynchronize(), "cuCtxSynchronize"); }

struct Timer {
  CUevent a, b;
  Timer() { cuEventCreate(&a, 0); cuEventCreate(&b, 0); }
  ~Timer() { cuEventDestroy(a); cuEventDestroy(b); }
  void start() { cuEventRecord(a, 0); }
  double stop() { cuEventRecord(b, 0); cuEventSynchronize(b); float ms = 0; cuEventElapsedTime(&ms, a, b); return ms; }
};

}  // namespace vpm
