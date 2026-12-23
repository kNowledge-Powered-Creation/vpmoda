// VP MODA PTX backend.
#pragma once
#include "ast.h"
#include <string>
#include <vector>
#include <map>
#include <set>

struct ParamMeta {
  std::string name;
  std::string type;
  int size = 0;
  bool isPtr = false;
  AS space = AS::Generic;
};

struct KernelMeta {
  std::string name;
  std::vector<ParamMeta> params;
  int dynamicShared = 0;
  int numRegs = 0;
  int staticShared = 0;
  std::string ptx;
};

struct CGOptions {
  int arch = 89;
  bool verbose = false;
  std::string file;
};

class CodeGen {
 public:
  CodeGen(Program& prog, CGOptions opts);
  void generate();
  const std::string& ptxText() const { return ptx; }
  std::vector<KernelMeta>& kernelMetas() { return kernels; }

 private:
  Program& prog;
  CGOptions opts;
  std::vector<KernelMeta> kernels;
  std::string moduleGlobals;
  std::string moduleStrings;
  std::string ptx;
  std::set<std::string> calleeBuilt;
  int strCounter = 0;

  friend struct FnGen;
};