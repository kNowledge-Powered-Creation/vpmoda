// VP MODA AST definitions.
#pragma once
#include "common.h"
#include <string>
#include <vector>
#include <map>

struct VarDecl;
struct FuncDecl;
struct Stmt;

enum class EK : uint8_t {
  Int, Float, Str, Var, Unary, Binary, Assign, Cond, Call, Index, Member,
  Cast, Sizeof, Post, Comma, BuiltinVar
};

struct Expr {
  EK k = EK::Int;
  Type* type = nullptr;
  int line = 0;
  long long ival = 0;
  double fval = 0;
  std::string s;           // operator or literal text
  Expr* a = nullptr;
  Expr* b = nullptr;
  Expr* c = nullptr;
  std::vector<Expr*> args;
  VarDecl* var = nullptr;
  Type* castTy = nullptr;
  FieldInfo* field = nullptr;
  FuncDecl* fn = nullptr;
  int builtinId = 0;
};

enum class SK : uint8_t { Block, Decl, Expr, If, For, While, Do, Return, Break, Continue, Empty };

struct Stmt {
  SK k = SK::Empty;
  int line = 0;
  std::vector<Stmt*> body;
  VarDecl* decl = nullptr;
  std::vector<VarDecl*> decls;
  Expr* e = nullptr;
  Expr* e2 = nullptr;
  Expr* e3 = nullptr;
  Stmt* s1 = nullptr;
  Stmt* s2 = nullptr;
};

enum class SC : uint8_t { None, Shared, Constant, Device, Extern, Static, Managed };

struct VarDecl {
  std::string name;
  Type* type = nullptr;       // full type (array length included)
  Type* elemType = nullptr;   // for arrays: element type
  SC sc = SC::None;
  bool isParam = false;
  bool isConst = false;
  bool isExternShared = false;
  bool isBuiltin = false;
  bool isGlobal = false;
  Expr* init = nullptr;
  std::vector<Expr*> initList;
  int line = 0;
  int paramIndex = 0;
  // codegen state
  bool inMemory = false;
  bool addressTaken = false;
  bool isRegister = false;
  std::string reg;
  std::string memSym;
  AS space = AS::Generic;
};

struct FuncDecl {
  std::string name;
  Type* ret = nullptr;
  std::vector<VarDecl*> params;
  Stmt* body = nullptr;
  bool isKernel = false;
  bool isDevice = false;
  bool isHost = false;
  bool isInline = false;
  int line = 0;
  int launchBounds = 0;
  std::vector<VarDecl*> locals;   // all local declarations (pre-scanned)
  int localBytes = 0;
};

struct StructDef {
  std::string name;
  StructInfo* info = nullptr;
};

struct Program {
  std::vector<FuncDecl*> funcs;
  std::vector<VarDecl*> globals;
  std::vector<StructDef*> structs;
  std::map<std::string, FuncDecl*> funcMap;
  std::map<std::string, VarDecl*> globalMap;
};

struct EnumConst { std::string name; long long value; };
