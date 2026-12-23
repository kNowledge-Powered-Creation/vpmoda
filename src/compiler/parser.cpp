#include "parser.h"
#include <cctype>
#include <cstring>

Parser::Parser(std::vector<Token> toks_, std::string file_) : toks(std::move(toks_)), file(std::move(file_)) {
  scopes.emplace_back();
  initBuiltins();
}

static bool inSet(const std::string& s, std::initializer_list<const char*> l) {
  for (auto p : l) if (s == p) return true;
  return false;
}

void Parser::initBuiltins() {
  auto add = [&](const char* n, Type* t) { typedefs[n] = t; };
  add("void", ty::basic(Ty::Void));
  add("bool", ty::basic(Ty::Bool));
  add("char", ty::basic(Ty::I8));
  add("signed char", ty::basic(Ty::I8));
  add("unsigned char", ty::basic(Ty::U8));
  add("short", ty::basic(Ty::I16));
  add("short int", ty::basic(Ty::I16));
  add("unsigned short", ty::basic(Ty::U16));
  add("int", ty::basic(Ty::I32));
  add("signed", ty::basic(Ty::I32));
  add("unsigned", ty::basic(Ty::U32));
  add("unsigned int", ty::basic(Ty::U32));
  add("long", ty::basic(Ty::I64));
  add("long int", ty::basic(Ty::I64));
  add("unsigned long", ty::basic(Ty::U64));
  add("long long", ty::basic(Ty::I64));
  add("long long int", ty::basic(Ty::I64));
  add("unsigned long long", ty::basic(Ty::U64));
  add("float", ty::basic(Ty::F32));
  add("double", ty::basic(Ty::F64));
  add("__half", ty::basic(Ty::F16));
  add("half", ty::basic(Ty::F16));
  add("size_t", ty::basic(Ty::U64));
  add("ptrdiff_t", ty::basic(Ty::I64));
  add("int8_t", ty::basic(Ty::I8));
  add("uint8_t", ty::basic(Ty::U8));
  add("int16_t", ty::basic(Ty::I16));
  add("uint16_t", ty::basic(Ty::U16));
  add("int32_t", ty::basic(Ty::I32));
  add("uint32_t", ty::basic(Ty::U32));
  add("int64_t", ty::basic(Ty::I64));
  add("uint64_t", ty::basic(Ty::U64));
  add("uchar", ty::basic(Ty::U8));
  add("uint", ty::basic(Ty::U32));
  add("ulong", ty::basic(Ty::U64));
  add("dim3", ty::dim3());
  add("uint3", ty::vectorTy("uint3", Ty::U32, 3));
  add("uint2", ty::vectorTy("uint2", Ty::U32, 2));
  add("uint4", ty::vectorTy("uint4", Ty::U32, 4));
  add("int2", ty::vectorTy("int2", Ty::I32, 2));
  add("int3", ty::vectorTy("int3", Ty::I32, 3));
  add("int4", ty::vectorTy("int4", Ty::I32, 4));
  add("float2", ty::vectorTy("float2", Ty::F32, 2));
  add("float3", ty::vectorTy("float3", Ty::F32, 3));
  add("float4", ty::vectorTy("float4", Ty::F32, 4));
  add("double2", ty::vectorTy("double2", Ty::F64, 2));
  add("uchar2", ty::vectorTy("uchar2", Ty::U8, 2));
  add("uchar4", ty::vectorTy("uchar4", Ty::U8, 4));
  add("char4", ty::vectorTy("char4", Ty::I8, 4));
  add("short2", ty::vectorTy("short2", Ty::I16, 2));
  add("ushort2", ty::vectorTy("ushort2", Ty::U16, 2));
  add("longlong2", ty::vectorTy("longlong2", Ty::I64, 2));
  add("ulonglong2", ty::vectorTy("ulonglong2", Ty::U64, 2));

  // Builtin variables (hardware-provided launch geometry).
  auto addBuiltin = [&](const char* n, int id) {
    auto* v = new VarDecl();
    v->name = n; v->type = ty::dim3(); v->isBuiltin = true; v->isGlobal = true;
    v->paramIndex = id;
    scopes.back().vars[n] = v;
  };
  addBuiltin("threadIdx", 1);
  addBuiltin("blockIdx", 2);
  addBuiltin("blockDim", 3);
  addBuiltin("gridDim", 4);
  {
    auto* v = new VarDecl();
    v->name = "warpSize"; v->type = ty::basic(Ty::I32); v->isBuiltin = true; v->isGlobal = true;
    v->paramIndex = 5;
    scopes.back().vars["warpSize"] = v;
  }
}

bool Parser::isQualifier(const std::string& s) const {
  return inSet(s, {"const", "volatile", "restrict", "__restrict", "__restrict__", "__shared__",
                   "__constant__", "__device__", "__global__", "__host__", "__managed__",
                   "static", "extern", "inline", "__forceinline__", "__noinline__", "typedef",
                   "register", "__grid_constant__"});
}

bool Parser::isTypeStart(const Token& t, bool allowQual) const {
  if (t.k != Token::Id) return false;
  const std::string& s = t.s;
  if (allowQual && isQualifier(s)) return true;
  if (inSet(s, {"void", "bool", "char", "short", "int", "long", "float", "double", "signed",
                "unsigned", "struct", "union", "enum", "__half", "half", "size_t", "ptrdiff_t",
                "int8_t", "uint8_t", "int16_t", "uint16_t", "int32_t", "uint32_t", "int64_t",
                "uint64_t", "uchar", "uint", "ulong"}))
    return true;
  return typedefs.count(s) != 0;
}

Type* Parser::buildPointer(Type* base, AS space) { return ty::ptr(base, space); }

Type* Parser::structTypeForTag(const std::string& tag, bool create) {
  auto it = structs.find(tag);
  if (it != structs.end()) return ty::structTy(it->second);
  if (!create) err("unknown struct '" + tag + "'");
  auto* si = new StructInfo();
  si->name = tag; si->size = 0; si->align = 1;
  structs[tag] = si;
  return ty::structTy(si);
}

StructInfo* Parser::parseStructDef(const std::string& tag, bool isUnion) {
  auto* si = new StructInfo();
  si->name = tag.empty() ? "<anonymous>" : tag;
  si->isVector = false;
  expect("{");
  int offset = 0, maxAlign = 1;
  while (!at("}")) {
    if (peek().k == Token::End) err("unterminated struct");
    DeclSpec ds = parseDeclSpecs(false);
    if (!ds.base) err("expected struct member type");
    bool first = true;
    while (!at(";")) {
      if (!first) expect(",");
      first = false;
      std::string name;
      std::vector<Expr*> dims; std::vector<VarDecl*> params; bool isFn = false;
      Type* t = parseDeclaratorSuffix(ds.base, &name, &dims, &params, &isFn, AS::Generic);
      if (accept(":")) { // bitfield width
        Expr* w = parseCond();
        (void)w;
      }
      if (name.empty()) continue;
      FieldInfo f;
      f.name = name; f.type = t;
      if (t->k == Ty::Array) {
        f.type = t;
      }
      si->fields.push_back(f);
    }
    expect(";");
  }
  expect("}");
  for (auto& f : si->fields) {
    int a = f.type->align;
    maxAlign = std::max(maxAlign, a);
    if (isUnion) f.offset = 0;
    else { offset = ty::alignTo(offset, a); f.offset = offset; offset += f.type->size; }
    if (isUnion) offset = std::max(offset, f.type->size);
  }
  si->align = maxAlign;
  si->size = ty::alignTo(offset, maxAlign);
  return si;
}

Parser::DeclSpec Parser::parseDeclSpecs(bool allowStorage) {
  DeclSpec ds;
  bool sawBase = false;
  while (true) {
    const std::string& s = peek().s;
    if (peek().k != Token::Id) break;
    if (s == "typedef") { ds.isTypedef = true; next(); continue; }
    if (s == "static") { ds.sc = SC::Static; next(); continue; }
    if (s == "extern") { ds.isExtern = true; next(); continue; }
    if (s == "inline" || s == "__forceinline__") { ds.isInline = true; next(); continue; }
    if (s == "__noinline__" || s == "volatile" || s == "register" || s == "restrict" ||
        s == "__restrict" || s == "__restrict__" || s == "__grid_constant__") { next(); continue; }
    if (s == "__shared__") { ds.sc = SC::Shared; next(); continue; }
    if (s == "__constant__") { ds.sc = SC::Constant; next(); continue; }
    if (s == "__managed__") { ds.sc = SC::Managed; next(); continue; }
    if (s == "__device__") { ds.isDevice = true; next(); continue; }
    if (s == "__global__") { ds.isKernel = true; next(); continue; }
    if (s == "__host__") { ds.isHost = true; next(); continue; }
    if (s == "__launch_bounds__") {
      next();
      if (accept("(")) { int depth = 1; while (depth && peek().k != Token::End) { if (at("(")) depth++; else if (at(")")) depth--; next(); } }
      continue;
    }
    if (s == "__align__" || s == "alignas" || s == "__attribute__") {
      next();
      if (accept("(")) { int depth = 1; while (depth && peek().k != Token::End) { if (at("(")) depth++; else if (at(")")) depth--; next(); } }
      continue;
    }
    if (s == "const") { ds.isConst = true; next(); continue; }
    if (sawBase) break;
    if (isTypeStart(peek(), false)) {
      ds.base = parseBaseType(ds);
      sawBase = true;
      continue;
    }
    break;
  }
  return ds;
}

Type* Parser::parseBaseType(DeclSpec& ds) {
  const std::string& s = peek().s;
  if (peek().k != Token::Id) err("expected type");
  if (s == "struct" || s == "union") {
    bool isUnion = s == "union";
    next();
    std::string tag;
    if (peek().k == Token::Id) tag = next().s;
    if (at("{")) {
      StructInfo* si = parseStructDef(tag, isUnion);
      if (!tag.empty()) structs[tag] = si;
      Type* t = ty::structTy(si);
      if (!tag.empty()) typedefs[tag] = t;
      return t;
    }
    if (tag.empty()) err("expected struct name");
    return structTypeForTag(tag, true);
  }
  if (s == "enum") {
    next();
    std::string tag;
    if (peek().k == Token::Id) tag = next().s;
    if (accept(":")) { parseTypeName(); }
    if (accept("{")) {
      long long val = 0;
      while (!at("}")) {
        std::string name = next().s;
        if (accept("=")) val = evalConst(parseCond());
        scopes.back().consts[name] = val;
        val++;
        if (!accept(",")) break;
      }
      expect("}");
    }
    Type* t = ty::basic(Ty::I32);
    if (!tag.empty()) typedefs[tag] = t;
    return t;
  }
  if (inSet(s, {"unsigned", "signed", "short", "long", "int", "char", "float", "double", "void", "bool"})) {
    // consume the full multiword base type
    bool isUnsigned = false, isSigned = false, isLong = false, isShort = false;
    int longs = 0;
    bool isChar = false, isFloat = false, isDouble = false, isVoid = false, isBool = false, sawInt = false;
    while (peek().k == Token::Id) {
      const std::string& w = peek().s;
      if (w == "unsigned") { isUnsigned = true; next(); }
      else if (w == "signed") { isSigned = true; next(); }
      else if (w == "long") { longs++; next(); }
      else if (w == "short") { isShort = true; next(); }
      else if (w == "char") { isChar = true; next(); }
      else if (w == "int") { sawInt = true; next(); }
      else if (w == "float") { isFloat = true; next(); }
      else if (w == "double") { isDouble = true; next(); }
      else if (w == "void") { isVoid = true; next(); }
      else if (w == "bool") { isBool = true; next(); }
      else break;
    }
    if (isVoid) return ty::basic(Ty::Void);
    if (isBool) return ty::basic(Ty::Bool);
    if (isFloat) return ty::basic(Ty::F32);
    if (isDouble) return ty::basic(Ty::F64);
    if (isChar) return ty::basic(isUnsigned ? Ty::U8 : Ty::I8);
    if (isShort) return ty::basic(isUnsigned ? Ty::U16 : Ty::I16);
    if (longs > 0) return ty::basic(isUnsigned ? Ty::U64 : Ty::I64);
    (void)isSigned; (void)sawInt;
    return ty::basic(isUnsigned ? Ty::U32 : Ty::I32);
  }
  auto it = typedefs.find(s);
  if (it != typedefs.end()) { next(); return it->second; }
  err("unknown type name '" + s + "'");
}

Type* Parser::parseDeclaratorSuffix(Type* base, std::string* name, std::vector<Expr*>* dims,
                                    std::vector<VarDecl*>* params, bool* isFunc, AS ptrSpace) {
  Type* t = base;
  while (at("*")) {
    next();
    while (isQualifier(peek().s) && (peek().s == "const" || peek().s == "volatile" ||
                                     peek().s == "restrict" || peek().s == "__restrict" ||
                                     peek().s == "__restrict__"))
      next();
    AS sp = ptrSpace;
    t = ty::ptr(t, sp);
  }
  if (peek().k == Token::Id && !isTypeStart(peek(), false) && !isQualifier(peek().s)) {
    *name = next().s;
  }
  while (at("[")) {
    next();
    Expr* d = nullptr;
    if (!at("]")) d = parseCond();
    expect("]");
    dims->push_back(d);
  }
  if (at("(") && params != nullptr) {
    *isFunc = true;
    next();
    if (!at(")")) {
      if (isId("void") && peek(1).s == ")") { next(); }
      else {
        do {
          if (at("...")) { next(); break; }
          DeclSpec pds = parseDeclSpecs(false);
          if (!pds.base) err("expected parameter type");
          std::string pname;
          std::vector<Expr*> pdims; std::vector<VarDecl*> pparams; bool pfn = false;
          Type* pt = parseDeclaratorSuffix(pds.base, &pname, &pdims, &pparams, &pfn, AS::Generic);
          if (pt->k == Ty::Array) pt = ty::ptr(pt->base, AS::Generic);
          auto* v = new VarDecl();
          v->name = pname; v->type = pt; v->isParam = true; v->elemType = pt;
          params->push_back(v);
          if (at("=")) { next(); parseAssign(); }
        } while (accept(","));
      }
    }
    expect(")");
  }
  for (int i = (int)dims->size() - 1; i >= 0; i--) {
    long long n = (*dims)[i] ? evalConst((*dims)[i]) : 1;
    if (n < 0) err("negative array size");
    t = ty::array(t, n);
  }
  return t;
}

Type* Parser::parseTypeName() {
  DeclSpec ds = parseDeclSpecs(false);
  if (!ds.base) err("expected type name");
  std::string name; std::vector<Expr*> dims; std::vector<VarDecl*> params; bool isFn = false;
  return parseDeclaratorSuffix(ds.base, &name, &dims, &params, &isFn, AS::Generic);
}

void Parser::declareVar(VarDecl* v) { scopes.back().vars[v->name] = v; }

VarDecl* Parser::lookupVar(const std::string& n) {
  for (int i = (int)scopes.size() - 1; i >= 0; i--) {
    auto it = scopes[i].vars.find(n);
    if (it != scopes[i].vars.end()) return it->second;
  }
  auto it = prog.globalMap.find(n);
  if (it != prog.globalMap.end()) return it->second;
  return nullptr;
}

long long* Parser::lookupConst(const std::string& n) {
  for (int i = (int)scopes.size() - 1; i >= 0; i--) {
    auto it = scopes[i].consts.find(n);
    if (it != scopes[i].consts.end()) return &it->second;
  }
  return nullptr;
}

// ---------------------- constant evaluation ------------------------------
bool Parser::isConstExpr(Expr* e) {
  if (!e) return false;
  switch (e->k) {
    case EK::Int: case EK::Float: return true;
    case EK::Sizeof: return true;
    case EK::Cast: return isConstExpr(e->a);
    case EK::Unary: return isConstExpr(e->a);
    case EK::Binary: return isConstExpr(e->a) && isConstExpr(e->b);
    case EK::Cond: return isConstExpr(e->a) && isConstExpr(e->b) && isConstExpr(e->c);
    case EK::Var: return e->var && e->var->isBuiltin == false && e->var->sc == SC::Static && false;
    default: return false;
  }
}

long long Parser::evalConst(Expr* e) {
  if (!e) err("expected constant expression");
  switch (e->k) {
    case EK::Int: return e->ival;
    case EK::Cast: return evalConst(e->a);
    case EK::Unary: {
      long long v = evalConst(e->a);
      if (e->s == "-") return -v;
      if (e->s == "+") return v;
      if (e->s == "!") return !v;
      if (e->s == "~") return ~v;
      err("unsupported constant unary");
    }
    case EK::Binary: {
      long long a = evalConst(e->a), b = evalConst(e->b);
      const std::string& o = e->s;
      if (o == "+") return a + b;
      if (o == "-") return a - b;
      if (o == "*") return a * b;
      if (o == "/") return b ? a / b : 0;
      if (o == "%") return b ? a % b : 0;
      if (o == "<<") return a << b;
      if (o == ">>") return a >> b;
      if (o == "&") return a & b;
      if (o == "|") return a | b;
      if (o == "^") return a ^ b;
      if (e->type && e->type->k == Ty::Bool) {
        if (o == "<") return a < b;
        if (o == ">") return a > b;
        if (o == "<=") return a <= b;
        if (o == ">=") return a >= b;
        if (o == "==") return a == b;
        if (o == "!=") return a != b;
        if (o == "&&") return a && b;
        if (o == "||") return a || b;
      }
      if (o == "<") return a < b;
      if (o == ">") return a > b;
      if (o == "<=") return a <= b;
      if (o == ">=") return a >= b;
      if (o == "==") return a == b;
      if (o == "!=") return a != b;
      if (o == "&&") return a && b;
      if (o == "||") return a || b;
      err("unsupported constant operator " + o);
    }
    case EK::Cond: return evalConst(e->a) ? evalConst(e->b) : evalConst(e->c);
    case EK::Sizeof: return e->castTy ? e->castTy->size : 8;
    case EK::Var: {
      if (auto* c = lookupConst(e->s)) return *c;
      err("non-constant variable in constant expression");
    }
    default: err("expected constant expression");
  }
}