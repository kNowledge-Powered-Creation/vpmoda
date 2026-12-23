// VP MODA - CUDA-compatible compiler
// Core type system and diagnostics.
#pragma once
#include <string>
#include <vector>
#include <unordered_map>
#include <map>
#include <memory>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>

struct CompileError {
  std::string msg;
  int line;
  CompileError(std::string m, int l = 0) : msg(std::move(m)), line(l) {}
};

enum class Ty : uint8_t {
  Void, Bool, I8, U8, I16, U16, I32, U32, I64, U64, F16, F32, F64,
  Ptr, Array, Struct
};

enum class AS : uint8_t { Generic = 0, Global = 1, Shared = 2, Local = 3, Const = 4, Param = 5 };

inline const char* asName(AS s) {
  switch (s) {
    case AS::Global: return "global";
    case AS::Shared: return "shared";
    case AS::Local: return "local";
    case AS::Const: return "const";
    case AS::Param: return "param";
    default: return "generic";
  }
}

struct Type;
struct StructInfo;

struct FieldInfo {
  std::string name;
  Type* type = nullptr;
  int offset = 0;
};

struct StructInfo {
  std::string name;
  std::vector<FieldInfo> fields;
  int size = 0;
  int align = 1;
  bool isVector = false;   // float4/int4/... get vectorized ld/st
  int vecN = 0;            // number of lanes for vector types
};

struct Type {
  Ty k = Ty::Void;
  Type* base = nullptr;
  int64_t len = 0;
  AS space = AS::Generic;
  StructInfo* si = nullptr;
  int size = 0;
  int align = 1;
};

// ---- type interning -------------------------------------------------------
namespace ty {

Type* mk(Ty k, int size, int align);
Type* basic(Ty k);
Type* ptr(Type* base, AS space);
Type* array(Type* base, int64_t len);
Type* structTy(StructInfo* si);
Type* vectorTy(const std::string& name, Ty elem, int n);
Type* dim3();
bool eq(const Type* a, const Type* b);
inline bool isInt(const Type* t) {
  return t->k == Ty::I8 || t->k == Ty::U8 || t->k == Ty::I16 || t->k == Ty::U16 ||
         t->k == Ty::I32 || t->k == Ty::U32 || t->k == Ty::I64 || t->k == Ty::U64 ||
         t->k == Ty::Bool;
}
inline bool isSignedInt(const Type* t) {
  return t->k == Ty::I8 || t->k == Ty::I16 || t->k == Ty::I32 || t->k == Ty::I64;
}
inline bool isFloat(const Type* t) { return t->k == Ty::F16 || t->k == Ty::F32 || t->k == Ty::F64; }
inline bool isPtr(const Type* t) { return t->k == Ty::Ptr; }
inline bool isScalar(const Type* t) { return isInt(t) || isFloat(t) || t->k == Ty::Ptr; }
inline bool isVec(const Type* t) { return t->k == Ty::Struct && t->si->isVector; }

inline int alignTo(int v, int a) { return (v + a - 1) / a * a; }
inline int64_t alignTo64(int64_t v, int64_t a) { return (v + a - 1) / a * a; }

// Integer promotion: rank of integer types (for usual arithmetic conversions).
inline int intRank(const Type* t) {
  switch (t->k) {
    case Ty::Bool: return 0;
    case Ty::I8: case Ty::U8: return 1;
    case Ty::I16: case Ty::U16: return 2;
    case Ty::I32: case Ty::U32: return 3;
    case Ty::I64: case Ty::U64: return 4;
    default: return 5;
  }
}

const char* typeName(const Type* t);
std::string typeStr(const Type* t);

}  // namespace ty

using ty::isInt;
using ty::isSignedInt;
using ty::isFloat;
using ty::isPtr;
using ty::isScalar;
using ty::isVec;
using ty::eq;
using ty::intRank;

struct Token {
  enum Kind { End, Id, Int, Float, Str, Chr, Punct } k = End;
  std::string s;
  long long ival = 0;
  double fval = 0;
  int line = 0;
  bool wsBefore = false;
  bool bol = false;
};

// Utility: source context for errors.
struct SourcePos { std::string file; int line = 0; };

[[noreturn]] void fail(const std::string& msg, int line = 0);
