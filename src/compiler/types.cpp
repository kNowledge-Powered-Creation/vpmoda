#include "common.h"
#include <cstdarg>

void fail(const std::string& msg, int line) { throw CompileError(msg, line); }

namespace ty {
static std::vector<std::unique_ptr<Type>> g_types;
static std::map<std::pair<Type*, AS>, Type*> g_ptrs;
static std::map<std::pair<Type*, int64_t>, Type*> g_arrays;
static std::map<std::string, Type*> g_named;
static std::map<Ty, Type*> g_basic;

Type* mk(Ty k, int size, int align) {
  g_types.emplace_back(new Type());
  Type* t = g_types.back().get();
  t->k = k; t->size = size; t->align = align;
  return t;
}

Type* basic(Ty k) {
  auto it = g_basic.find(k);
  if (it != g_basic.end()) return it->second;
  int sz = 1, al = 1;
  switch (k) {
    case Ty::Void: sz = 0; break;
    case Ty::Bool: sz = 1; break;
    case Ty::I8: case Ty::U8: sz = 1; break;
    case Ty::I16: case Ty::U16: case Ty::F16: sz = 2; al = 2; break;
    case Ty::I32: case Ty::U32: case Ty::F32: sz = 4; al = 4; break;
    case Ty::I64: case Ty::U64: case Ty::F64: sz = 8; al = 8; break;
    default: sz = 0; break;
  }
  Type* t = mk(k, sz, al);
  g_basic[k] = t;
  return t;
}

Type* ptr(Type* base, AS space) {
  auto key = std::make_pair(base, space);
  auto it = g_ptrs.find(key);
  if (it != g_ptrs.end()) return it->second;
  Type* t = mk(Ty::Ptr, 8, 8);
  t->base = base; t->space = space;
  g_ptrs[key] = t;
  return t;
}

Type* array(Type* base, int64_t len) {
  auto key = std::make_pair(base, len);
  auto it = g_arrays.find(key);
  if (it != g_arrays.end()) return it->second;
  Type* t = mk(Ty::Array, (int)(base->size * len), base->align);
  t->base = base; t->len = len;
  g_arrays[key] = t;
  return t;
}

Type* structTy(StructInfo* si) {
  Type* t = mk(Ty::Struct, si->size, si->align);
  t->si = si;
  return t;
}

Type* vectorTy(const std::string& name, Ty elem, int n) {
  auto it = g_named.find(name);
  if (it != g_named.end()) return it->second;
  auto* si = new StructInfo();
  si->name = name; si->isVector = true; si->vecN = n;
  Type* et = basic(elem);
  static const char* names[4] = {"x", "y", "z", "w"};
  int off = 0;
  for (int i = 0; i < n; i++) {
    FieldInfo f; f.name = names[i]; f.type = et; f.offset = off;
    si->fields.push_back(f);
    off += et->size;
  }
  si->align = (n == 4 || n == 2) && et->size == 4 ? (n == 4 ? 16 : 8) : et->align;
  if (n == 3 && et->size == 4) si->align = 4;
  si->size = n == 3 ? 12 : off;
  Type* t = structTy(si);
  g_named[name] = t;
  return t;
}

Type* dim3() {
  auto it = g_named.find("dim3");
  if (it != g_named.end()) return it->second;
  auto* si = new StructInfo();
  si->name = "dim3"; si->isVector = false;
  for (const char* nm : {"x", "y", "z"}) {
    FieldInfo f; f.name = nm; f.type = basic(Ty::U32); f.offset = (int)si->fields.size() * 4;
    si->fields.push_back(f);
  }
  si->size = 12; si->align = 4;
  Type* t = structTy(si);
  g_named["dim3"] = t;
  return t;
}

bool eq(const Type* a, const Type* b) {
  if (a == b) return true;
  if (!a || !b) return false;
  if (a->k != b->k) return false;
  if (a->k == Ty::Ptr) return a->space == b->space && eq(a->base, b->base);
  if (a->k == Ty::Array) return a->len == b->len && eq(a->base, b->base);
  if (a->k == Ty::Struct) return a->si == b->si;
  return true;
}

std::string typeStr(const Type* t) {
  if (!t) return "<null>";
  switch (t->k) {
    case Ty::Void: return "void";
    case Ty::Bool: return "bool";
    case Ty::I8: return "char";
    case Ty::U8: return "unsigned char";
    case Ty::I16: return "short";
    case Ty::U16: return "unsigned short";
    case Ty::I32: return "int";
    case Ty::U32: return "unsigned int";
    case Ty::I64: return "long long";
    case Ty::U64: return "unsigned long long";
    case Ty::F16: return "__half";
    case Ty::F32: return "float";
    case Ty::F64: return "double";
    case Ty::Ptr: {
      std::string s = typeStr(t->base);
      s += "*";
      if (t->space == AS::Shared) return s + " __shared__";
      if (t->space == AS::Const) return s + " __constant__";
      return s;
    }
    case Ty::Array: return typeStr(t->base) + "[" + std::to_string(t->len) + "]";
    case Ty::Struct: return t->si ? t->si->name : "struct";
  }
  return "?";
}

const char* typeName(const Type* t) { return typeStr(t).c_str(); }

}  // namespace ty

// Parser-side type registry accessors used by lexer/parser.
Type* typeVoid() { return ty::basic(Ty::Void); }
Type* typeBool() { return ty::basic(Ty::Bool); }
Type* typeI32() { return ty::basic(Ty::I32); }
Type* typeU32() { return ty::basic(Ty::U32); }
Type* typeF32() { return ty::basic(Ty::F32); }
Type* typeF64() { return ty::basic(Ty::F64); }