// VP MODA GPU emulator: functional PTX interpreter with per-architecture
// resource models (sm_70/75/80/86/89). No GPU required.
#pragma once
#include <cstdint>
#include <cstddef>
#include <string>
#include <vector>

namespace vpemu {

struct Arg {
  enum Kind { I32, U32, I64, U64, F32, F64, PTR } kind;
  int64_t i = 0;
  uint64_t u = 0;
  double f = 0;
};

struct RunStats {
  uint64_t instructions = 0;
  uint64_t blocks = 0;
  uint64_t threads = 0;
  double estCycles = 0;
  int warps = 0;
  int blocksPerSM = 0;
  int arch = 0;
  int sharedBytes = 0;
  int localBytesPerThread = 0;
  std::string archName;
};

struct ArchInfo {
  int sm;
  int sharedPerSM;
  int sharedPerBlock;
  int regsPerSM;
  int maxThreadsPerBlock;
  int maxBlocksPerSM;
  const char* name;
};

ArchInfo archInfo(int sm);

class Emulator {
 public:
  Emulator(int arch, size_t globalBytes = 512ull << 20, size_t constBytes = 8ull << 20);
  ~Emulator();
  void loadPTX(const std::string& text);
  void loadPTXFile(const std::string& path);

  uint64_t alloc(size_t bytes, size_t align = 256);
  void write(uint64_t addr, const void* src, size_t n);
  void read(uint64_t addr, void* dst, size_t n);

  RunStats run(const std::string& kernel,
               int gx, int gy, int gz,
               int bx, int by, int bz,
               int dynamicShared,
               const std::vector<Arg>& args);

  const std::string& lastError() const { return err; }
  bool ok() const { return err.empty(); }

  int arch() const { return arch_; }

  struct Impl;
 private:
  Impl* impl;
  int arch_;
  size_t globalBytes_;
  size_t constBytes_;
  uint64_t bump_ = 0;
  std::string err;
};

}  // namespace vpemu
