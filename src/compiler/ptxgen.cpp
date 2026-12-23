#include "ptxgen.h"
#include <functional>
#include <sstream>
#include <cstring>
#include <cstdio>

namespace {

std::string ptxType(const Type* t) {
  switch (t->k) {
    case Ty::Void: return "";
    case Ty::Bool: return "b8";
    case Ty::I8: return "s8";
    case Ty::U8: return "u8";
    case Ty::I16: return "s16";
    case Ty::U16: return "u16";
    case Ty::I32: return "s32";
    case Ty::U32: return "u32";
    case Ty::I64: return "s64";
    case Ty::U64: return "u64";
    case Ty::F16: return "f16";
    case Ty::F32: return "f32";
    case Ty::F64: return "f64";
    case Ty::Ptr: return "u64";
    default: return "b8";
  }
}

std::string ptxBits(const Type* t) {
  switch (t->k) {
    case Ty::Bool: case Ty::I8: case Ty::U8: return "b8";
    case Ty::I16: case Ty::U16: case Ty::F16: return "b16";
    case Ty::I32: case Ty::U32: case Ty::F32: return "b32";
    case Ty::I64: case Ty::U64: case Ty::F64: case Ty::Ptr: return "b64";
    default: return "b32";
  }
}

std::string cvtType(const Type* t) {
  switch (t->k) {
    case Ty::I8: return "s8";
    case Ty::U8: return "u8";
    case Ty::I16: return "s16";
    case Ty::U16: return "u16";
    case Ty::I32: return "s32";
    case Ty::U32: return "u32";
    case Ty::I64: return "s64";
    case Ty::U64: return "u64";
    case Ty::F16: return "f16";
    case Ty::F32: return "f32";
    case Ty::F64: return "f64";
    case Ty::Bool: return "u8";
    case Ty::Ptr: return "u64";
    default: return "b32";
  }
}

std::string f32Imm(float f) {
  uint32_t u; memcpy(&u, &f, 4);
  char buf[32]; snprintf(buf, sizeof(buf), "0f%08X", u);
  return buf;
}
std::string f64Imm(double d) {
  uint64_t u; memcpy(&u, &d, 8);
  char buf[40]; snprintf(buf, sizeof(buf), "0d%016llX", (unsigned long long)u);
  return buf;
}
std::string f16Imm(float f) {
  // IEEE binary16 conversion (round to nearest even).
  uint32_t x; memcpy(&x, &f, 4);
  uint32_t sign = (x >> 16) & 0x8000;
  int32_t exp = ((x >> 23) & 0xff) - 127 + 15;
  uint32_t mant = x & 0x7fffff;
  uint16_t out;
  if (((x >> 23) & 0xff) == 0) out = (uint16_t)sign;
  else if (exp >= 31) out = (uint16_t)(sign | 0x7c00 | (mant ? 0x200 : 0));
  else if (exp <= 0) {
    if (exp < -10) out = (uint16_t)sign;
    else {
      mant |= 0x800000;
      int shift = 14 - exp;
      uint32_t m = mant >> shift;
      uint32_t rem = mant & ((1u << shift) - 1);
      uint32_t half = 1u << (shift - 1);
      if (rem > half || (rem == half && (m & 1))) m++;
      out = (uint16_t)(sign | m);
    }
  } else {
    uint32_t m = mant >> 13;
    uint32_t rem = mant & 0x1fff;
    out = (uint16_t)(sign | (exp << 10) | m);
    if (rem > 0x1000 || (rem == 0x1000 && (m & 1))) out++;
  }
  char buf[16]; snprintf(buf, sizeof(buf), "0x%04X", out);
  return buf;
}

bool constValue(Expr* e, double* out, bool* isFloat) {
  if (!e) return false;
  if (e->k == EK::Int) { *out = (double)e->ival; *isFloat = false; return true; }
  if (e->k == EK::Float) { *out = e->fval; *isFloat = true; return true; }
  if (e->k == EK::Cast) return constValue(e->a, out, isFloat);
  if (e->k == EK::Unary && e->s == "-") {
    if (constValue(e->a, out, isFloat)) { *out = -*out; return true; }
  }
  return false;
}

}  // namespace

struct Val {
  Type* t = nullptr;
  std::string r;
  AS space = AS::Generic;
  bool valid = false;
};

struct FnGen {
  CodeGen& cg;
  FuncDecl* fn;
  std::string body;
  std::string localDecl;
  std::string sharedDecl;
  std::string paramDecl;
  int nr = 0, nrd = 0, nf = 0, nfd = 0, np = 0, nrs = 0;
  int labelN = 0;
  int symN = 0;
  int localBytes = 0, dynShared = 0, staticShared = 0;
  std::vector<std::pair<std::string,int>> breaks, continues;
  std::set<VarDecl*> addrTaken;
  std::set<std::string> usedCallees;
  bool inKernel = false;

  FnGen(CodeGen& c, FuncDecl* f) : cg(c), fn(f) {}

  void emit(const std::string& s) { body += "  " + s + "\n"; }
  std::string label(const char* prefix = "L") { return "$" + std::string(prefix) + std::to_string(labelN++); }

  Val newReg(Type* t) {
    Val v; v.t = t; v.valid = true;
    switch (t->k) {
      case Ty::Bool: v.r = "%p" + std::to_string(np++); break;
      case Ty::F32: v.r = "%f" + std::to_string(nf++); break;
      case Ty::F64: v.r = "%fd" + std::to_string(nfd++); break;
      case Ty::F16: v.r = "%rs" + std::to_string(nrs++); break;
      case Ty::I64: case Ty::U64: case Ty::Ptr:
        v.r = "%rd" + std::to_string(nrd++); break;
      default: v.r = "%r" + std::to_string(nr++); break;
    }
    return v;
  }

  std::string regOf(Type* t) {
    switch (t->k) {
      case Ty::Bool: return ".pred";
      case Ty::F32: return ".f32";
      case Ty::F64: return ".f64";
      case Ty::F16: return ".b16";
      case Ty::I64: case Ty::U64: case Ty::Ptr: return ".b64";
      default: return ".b32";
    }
  }

  std::string regPrefix(Type* t) {
    switch (t->k) {
      case Ty::Bool: return "%p";
      case Ty::F32: return "%f";
      case Ty::F64: return "%fd";
      case Ty::F16: return "%rs";
      case Ty::I64: case Ty::U64: case Ty::Ptr: return "%rd";
      default: return "%r";
    }
  }

  void declareRegs() {
    std::string s;
    if (nr) s += "  .reg .b32 %r<" + std::to_string(nr) + ">;\n";
    if (nrd) s += "  .reg .b64 %rd<" + std::to_string(nrd) + ">;\n";
    if (nf) s += "  .reg .f32 %f<" + std::to_string(nf) + ">;\n";
    if (nfd) s += "  .reg .f64 %fd<" + std::to_string(nfd) + ">;\n";
    if (np) s += "  .reg .pred %p<" + std::to_string(np) + ">;\n";
    if (nrs) s += "  .reg .b16 %rs<" + std::to_string(nrs) + ">;\n";
    paramDecl = s + paramDecl;
  }

  void moveReg(const std::string& dst, const std::string& src, Type* t) {
    if (dst == src) return;
    if (t->k == Ty::Bool) emit("mov.pred " + dst + ", " + src + ";");
    else if (t->k == Ty::F32) emit("mov.f32 " + dst + ", " + src + ";");
    else if (t->k == Ty::F64) emit("mov.f64 " + dst + ", " + src + ";");
    else if (t->k == Ty::F16) emit("mov.b16 " + dst + ", " + src + ";");
    else if (t->size == 8) emit("mov.b64 " + dst + ", " + src + ";");
    else emit("mov.b32 " + dst + ", " + src + ";");
  }

  Val bindVar(VarDecl* v, Val val) {
    val = coerce(val, v->type);
    if (v->reg.empty()) {
      Val r = newReg(v->type);
      v->reg = r.r;
    }
    moveReg(v->reg, val.r, v->type);
    v->space = val.space;
    Val out; out.t = v->type; out.r = v->reg; out.space = v->space; out.valid = true;
    return out;
  }

  // ---- coercion -----------------------------------------------------------
  Val coerce(Val v, Type* t) {
    if (!v.valid) return v;
    if (ty::eq(v.t, t)) { return v; }
    if (t->k == Ty::Void) return v;
    if (v.t->k == Ty::Array) {
      Val p = newReg(ty::ptr(v.t->base, v.t->space));
      emit("cvta.to.global.u64 " + p.r + ", " + v.r + ";");
      p.t = t;
      return p;
    }
    if (v.t->k == Ty::Ptr && t->k == Ty::Ptr) {
      Val o = newReg(t);
      emit("mov.b64 " + o.r + ", " + v.r + ";");
      o.space = v.space;
      return o;
    }
    if (v.t->k == Ty::Bool && isInt(t)) {
      Val o = newReg(ty::basic(Ty::U32));
      emit("selp.b32 " + o.r + ", 1, 0, " + v.r + ";");
      return coerce(o, t);
    }
    if (isInt(v.t) && t->k == Ty::Bool) {
      Val o = newReg(ty::basic(Ty::Bool));
      std::string ct = (v.t->k == Ty::I64 || v.t->k == Ty::U64) ? "u64" : "s32";
      emit("setp.ne." + ct + " " + o.r + ", " + v.r + ", 0;");
      return o;
    }
    if (isFloat(v.t) && t->k == Ty::Bool) {
      Val o = newReg(ty::basic(Ty::Bool));
      emit("setp.neu." + ptxType(v.t) + " " + o.r + ", " + v.r + ", 0" + std::string(v.t->k == Ty::F64 ? "d0000000000000000" : "f00000000") + ";");
      return o;
    }
    if (v.t->k == Ty::Ptr && isInt(t)) {
      if (t->size == 8) {
        Val o = newReg(t);
        emit("mov.b64 " + o.r + ", " + v.r + ";");
        return o;
      }
      Val tmp = newReg(ty::basic(Ty::U64));
      emit("mov.b64 " + tmp.r + ", " + v.r + ";");
      Val o = newReg(t);
      emit("cvt.u32.u64 " + o.r + ", " + tmp.r + ";");
      return o;
    }
    if (isInt(v.t) && t->k == Ty::Ptr) {
      Val o = newReg(t);
      if (v.t->size == 8) emit("mov.b64 " + o.r + ", " + v.r + ";");
      else {
        Val tmp = newReg(ty::basic(Ty::U64));
        emit("cvt.u64." + cvtType(v.t) + " " + tmp.r + ", " + v.r + ";");
        emit("mov.b64 " + o.r + ", " + tmp.r + ";");
      }
      return o;
    }
    if (isInt(v.t) && isInt(t)) {
      if (v.t->size == t->size) {
        Val o = newReg(t);
        emit("mov.b" + std::to_string(t->size * 8) + " " + o.r + ", " + v.r + ";");
        return o;
      }
      Val o = newReg(t);
      emit("cvt." + cvtType(t) + "." + cvtType(v.t) + " " + o.r + ", " + v.r + ";");
      return o;
    }
    if (isInt(v.t) && isFloat(t)) {
      Val o = newReg(t);
      emit("cvt.rn." + cvtType(t) + "." + cvtType(v.t) + " " + o.r + ", " + v.r + ";");
      return o;
    }
    if (isFloat(v.t) && isInt(t)) {
      Val o = newReg(t);
      emit("cvt.rzi." + cvtType(t) + "." + cvtType(v.t) + " " + o.r + ", " + v.r + ";");
      return o;
    }
    if (isFloat(v.t) && isFloat(t)) {
      Val o = newReg(t);
      if (v.t->k == Ty::F64 && t->k == Ty::F32) emit("cvt.rn.f32.f64 " + o.r + ", " + v.r + ";");
      else if (v.t->k == Ty::F32 && t->k == Ty::F64) emit("cvt.f64.f32 " + o.r + ", " + v.r + ";");
      else if (t->k == Ty::F16) emit("cvt.rn.f16.f32 " + o.r + ", " + v.r + ";");
      else if (v.t->k == Ty::F16) emit("cvt.f32.f16 " + o.r + ", " + v.r + ";");
      return o;
    }
    return v;
  }

  void copyBytes(std::string dstAddr, std::string srcAddr, int size, AS dstSpace, AS srcSpace) {
    int off = 0;
    if (off + 4 <= size) {
      std::string tmp = "%r" + std::to_string(nr++);
      std::string a1 = dstAddr, a2 = srcAddr;
      if (off) { a1 = "%rd" + std::to_string(nrd++); a2 = "%rd" + std::to_string(nrd++);
        emit("add.u64 " + a1 + ", " + dstAddr + ", " + std::to_string(off) + ";");
        emit("add.u64 " + a2 + ", " + srcAddr + ", " + std::to_string(off) + ";"); }
      emit("ld" + spaceSuffix(srcSpace) + ".u32 " + tmp + ", [" + a2 + "];");
      emit("st" + spaceSuffix(dstSpace) + ".u32 [" + a1 + "], " + tmp + ";");
      off += 4;
    }
    while (off < size) {
      std::string tmp = "%r" + std::to_string(nr++);
      std::string a1 = dstAddr, a2 = srcAddr;
      if (off) { a1 = "%rd" + std::to_string(nrd++); a2 = "%rd" + std::to_string(nrd++);
        emit("add.u64 " + a1 + ", " + dstAddr + ", " + std::to_string(off) + ";");
        emit("add.u64 " + a2 + ", " + srcAddr + ", " + std::to_string(off) + ";"); }
      emit("ld" + spaceSuffix(srcSpace) + ".u8 " + tmp + ", [" + a2 + "];");
      emit("st" + spaceSuffix(dstSpace) + ".u8 [" + a1 + "], " + tmp + ";");
      off++;
    }
  }

  std::string spaceSuffix(AS s) {
    switch (s) {
      case AS::Global: return ".global";
      case AS::Shared: return ".shared";
      case AS::Local: return ".local";
      case AS::Const: return ".const";
      default: return "";
    }
  }

  // ---- address-taken analysis --------------------------------------------
  void markExpr(Expr* e) {
    if (!e) return;
    if (e->k == EK::Unary && e->s == "&" && e->a->k == EK::Var && e->a->var) addrTaken.insert(e->a->var);
    if (e->k == EK::Var && e->var && e->var->type->k == Ty::Array) addrTaken.insert(e->var);
    markExpr(e->a); markExpr(e->b); markExpr(e->c);
    for (auto* x : e->args) markExpr(x);
  }
  void markStmt(Stmt* s) {
    if (!s) return;
    markExpr(s->e); markExpr(s->e2); markExpr(s->e3);
    if (s->decl) markExpr(s->decl->init);
    for (auto* v : s->decls) { if (v->type->k == Ty::Array) addrTaken.insert(v); markExpr(v->init); }
    for (auto* b : s->body) markStmt(b);
    markStmt(s->s1); markStmt(s->s2);
  }

  void prepareVars() {
    if (fn->body) markStmt(fn->body);
    for (auto* v : fn->locals) {
      if (v->type->k == Ty::Array || v->type->k == Ty::Struct) { addrTaken.insert(v); }
    }
    for (auto* v : addrTaken) {
      if (v->isParam) continue;
      if (v->type->k == Ty::Array) continue;
      if (v->type->k == Ty::Struct) continue;
      v->inMemory = true;
    }
  }

  void assignVarSymbol(VarDecl* v, bool shared) {
    if (!v->memSym.empty()) return;
    v->memSym = "%__" + std::string(shared ? "s_" : "l_") + std::to_string(symN++) + "_" + v->name;
    int sz = v->type->size;
    if (sz <= 0) sz = 1;
    int al = v->type->align;
    if (shared) {
      sharedDecl += "  .shared .align " + std::to_string(al) + " .b8 " + v->memSym + "[" + std::to_string(sz) + "];\n";
      staticShared += ty::alignTo(sz, al);
    } else {
      localDecl += "  .local .align " + std::to_string(al) + " .b8 " + v->memSym + "[" + std::to_string(sz) + "];\n";
      localBytes += ty::alignTo(sz, al);
    }
  }

  // ---- lvalues ------------------------------------------------------------
  struct Addr { std::string r; AS space; Type* type; };

  Addr genAddr(Expr* e) {
    switch (e->k) {
      case EK::Var: {
        VarDecl* v = e->var;
        if (v->isBuiltin) fail("cannot take address of builtin", e->line);
        if (v->isParam) {
          // pointer parameter in a register
          Val pv; pv.t = v->type; pv.r = v->reg; pv.space = v->space; pv.valid = true;
          return {pv.r, v->space, v->type->base};
        }
        if (v->type->k == Ty::Array) {
          assignVarSymbol(v, v->space == AS::Shared);
          std::string r = "%rd" + std::to_string(nrd++);
          emit("mov.u64 " + r + ", " + v->memSym + ";");
          AS sp = v->space;
          return {r, sp, v->type};
        }
        if (v->type->k == Ty::Struct) {
          assignVarSymbol(v, v->space == AS::Shared);
          std::string r = "%rd" + std::to_string(nrd++);
          emit("mov.u64 " + r + ", " + v->memSym + ";");
          return {r, v->space, v->type};
        }
        if (v->type->k == Ty::Ptr) {
          Val pv = genValue(e);
          return {pv.r, pv.space, v->type->base};
        }
        if (!v->inMemory) { v->inMemory = true; }
        assignVarSymbol(v, false);
        std::string r = "%rd" + std::to_string(nrd++);
        emit("mov.u64 " + r + ", " + v->memSym + ";");
        return {r, AS::Local, v->type};
      }
      case EK::Unary:
        if (e->s == "*") {
          Val p = genValue(e->a);
          return {p.r, p.space, e->type};
        }
        fail("not an lvalue", e->line);
      case EK::Index: {
        Addr base = genAddr(e->a);
        if (!base.type) fail("invalid subscript base", e->line);
        Type* elemT = base.type->k == Ty::Array ? base.type->base : base.type;
        Val idx = genValue(e->b);
        Val i64 = coerce(idx, ty::basic(Ty::I64));
        std::string off;
        int esz = elemT->size;
        if (esz == 1) off = i64.r;
        else {
          off = "%rd" + std::to_string(nrd++);
          emit("mul.lo.s64 " + off + ", " + i64.r + ", " + std::to_string(esz) + ";");
        }
        std::string r = "%rd" + std::to_string(nrd++);
        emit("add.u64 " + r + ", " + base.r + ", " + off + ";");
        return {r, base.space, elemT};
      }
      case EK::Member: {
        Addr base = genAddr(e->a);
        int offs = e->field->offset;
        if (offs == 0) return {base.r, base.space, e->field->type};
        std::string r = "%rd" + std::to_string(nrd++);
        emit("add.u64 " + r + ", " + base.r + ", " + std::to_string(offs) + ";");
        return {r, base.space, e->field->type};
      }
      case EK::Cast:
        if (e->type->k == Ty::Ptr) {
          Val v = genValue(e->a);
          return {v.r, e->type->space, e->type->base};
        }
        fail("not an lvalue", e->line);
      default:
        fail("not an lvalue", e->line);
    }
  }

  Val load(const Addr& a, Type* t, bool nc = false) {
    if (t->k == Ty::Array || t->k == Ty::Struct) {
      Val v; v.t = ty::ptr(t->base ? t->base : t, a.space); v.r = a.r; v.space = a.space; v.valid = true;
      return v;
    }
    Val v = newReg(t);
    std::string sfx = spaceSuffix(a.space);
    if (nc && a.space == AS::Global) sfx = ".global.nc";
    std::string ty = (t->k == Ty::Bool || t->k == Ty::F16) ? ptxBits(t) : ptxType(t);
    emit("ld" + sfx + "." + ty + " " + v.r + ", [" + a.r + "];");
    if (t->k == Ty::Bool) {
      Val p = newReg(t);
      emit("setp.ne.u8 " + p.r + ", " + v.r + ", 0;");
      return p;
    }
    v.space = a.space;
    return v;
  }

  void store(const Addr& a, Val val) {
    Type* t = a.type;
    if (t->k == Ty::Array || t->k == Ty::Struct) {
      copyBytes(a.r, val.r, t->size, a.space, val.space);
      return;
    }
    val = coerce(val, t);
    std::string sfx = spaceSuffix(a.space);
    std::string ty = (t->k == Ty::Bool || t->k == Ty::F16) ? ptxBits(t) : ptxType(t);
    if (t->k == Ty::Bool) {
      Val tmp = newReg(ty::basic(Ty::U32));
      emit("selp.b32 " + tmp.r + ", 1, 0, " + val.r + ";");
      emit("st" + sfx + ".u8 [" + a.r + "], " + tmp.r + ";");
      return;
    }
    emit("st" + sfx + "." + ty + " [" + a.r + "], " + val.r + ";");
  }

  // ---- builtin variables --------------------------------------------------
  Val builtinMember(Expr* e) {
    VarDecl* v = e->a->var;
    if (!v->isBuiltin) return Val();
    if (v->paramIndex == 5) return Val();
    std::string comp = e->s;
    std::string src;
    const char* base = nullptr;
    switch (v->paramIndex) {
      case 1: base = "%tid"; break;
      case 2: base = "%ctaid"; break;
      case 3: base = "%ntid"; break;
      case 4: base = "%nctaid"; break;
    }
    if (!base) return Val();
    src = std::string(base) + "." + comp;
    if (e->field->type->k == Ty::U32) {
      Val o = newReg(e->field->type);
      emit("mov.u32 " + o.r + ", " + src + ";");
      return o;
    }
    return Val();
  }

  // ---- expressions --------------------------------------------------------
  Val genValue(Expr* e);
  Val genCond(Expr* e);
  Val genBinary(Expr* e);
  Val genAssign(Expr* e);
  Val genCall(Expr* e);
  Val genBuiltinCall(Expr* e);
  Val toGeneric(Val v);
  Val genCast(Val v, Type* t) { return coerce(v, t); }

  void genStmt(Stmt* s);
  void genBlock(Stmt* s);
  void genCondBranch(Expr* cond, const std::string& trueL, const std::string& falseL) {
    Val p = genCond(cond);
    if (trueL.empty()) emit("@" + std::string(1, '!') + p.r + " bra " + falseL + ";");
    else if (falseL.empty()) emit("@" + p.r + " bra " + trueL + ";");
    else {
      emit("@" + p.r + " bra " + trueL + ";");
      emit("bra " + falseL + ";");
    }
  }

  std::string genParamLoad(VarDecl* p, bool kernel);
  void buildFunction();
};

// ======================= expression codegen ==============================
Val FnGen::genValue(Expr* e) {
  switch (e->k) {
    case EK::Int: {
      Type* t = e->type;
      Val v = newReg(t);
      if (t->k == Ty::F32) emit("mov.b32 " + v.r + ", " + f32Imm((float)e->ival) + ";");
      else if (t->k == Ty::F64) emit("mov.b64 " + v.r + ", " + f64Imm((double)e->ival) + ";");
      else if (t->k == Ty::F16) emit("mov.b16 " + v.r + ", " + f16Imm((float)e->ival) + ";");
      else if (t->k == Ty::Bool) {
        std::string p = e->ival ? "1" : "0";
        Val tmp = newReg(ty::basic(Ty::U32));
        emit("mov.u32 " + tmp.r + ", " + p + ";");
        emit("setp.ne.u32 " + v.r + ", " + tmp.r + ", 0;");
      } else if (t->size == 8) emit("mov.b64 " + v.r + ", " + std::to_string(e->ival) + ";");
      else emit("mov.b32 " + v.r + ", " + std::to_string(e->ival) + ";");
      return v;
    }
    case EK::Float: {
      Type* t = e->type;
      Val v = newReg(t);
      if (t->k == Ty::F64) emit("mov.b64 " + v.r + ", " + f64Imm(e->fval) + ";");
      else if (t->k == Ty::F16) emit("mov.b16 " + v.r + ", " + f16Imm((float)e->fval) + ";");
      else emit("mov.b32 " + v.r + ", " + f32Imm((float)e->fval) + ";");
      return v;
    }
    case EK::Str: {
      std::string sym = "__vpm_str" + std::to_string(cg.strCounter++) ;
      std::string bytes;
      for (unsigned char ch : e->s) bytes += std::to_string((int)ch) + ",";
      bytes += "0";
      cg.moduleStrings += "  .global .align 1 .b8 " + sym + "[" + std::to_string(e->s.size() + 1) +
                          "] = {" + bytes + "};\n";
      Val v; v.t = ty::ptr(ty::basic(Ty::I8), AS::Global);
      v.r = "%rd" + std::to_string(nrd++);
      v.space = AS::Global; v.valid = true;
      emit("mov.u64 " + v.r + ", " + sym + ";");
      return v;
    }
    case EK::Var: {
      VarDecl* vd = e->var;
      if (vd->isBuiltin) {
        if (vd->paramIndex == 5) {
          Val v = newReg(ty::basic(Ty::I32));
          emit("mov.u32 " + v.r + ", 32;");
          return v;
        }
        fail("cannot use launch-geometry struct as a value", e->line);
      }
      if (vd->type->k == Ty::Array) {
        Addr a = genAddr(e);
        Val v; v.t = ty::ptr(vd->type->base, a.space); v.r = a.r; v.space = a.space; v.valid = true;
        return v;
      }
      if (vd->type->k == Ty::Struct) {
        Addr a = genAddr(e);
        Val v; v.t = vd->type; v.r = a.r; v.space = a.space; v.valid = true;
        return v;
      }
      if (vd->inMemory) {
        Addr a = genAddr(e);
        return load(a, vd->type);
      }
      Val v; v.t = vd->type; v.r = vd->reg; v.space = vd->space; v.valid = true;
      if (v.r.empty()) {
        // Uninitialized: zero it.
        v = newReg(vd->type);
        if (vd->type->k == Ty::Bool) emit("mov.pred " + v.r + ", 0;");
        else if (isFloat(vd->type)) {
          if (vd->type->k == Ty::F64) emit("mov.b64 " + v.r + ", 0d0000000000000000;");
          else if (vd->type->k == Ty::F16) emit("mov.b16 " + v.r + ", 0x0000;");
          else emit("mov.b32 " + v.r + ", 0f00000000;");
        } else if (vd->type->size == 8) emit("mov.b64 " + v.r + ", 0;");
        else emit("mov.b32 " + v.r + ", 0;");
        vd->reg = v.r;
      }
      return v;
    }
    case EK::Unary: {
      const std::string& op = e->s;
      if (op == "&") {
        Addr a = genAddr(e->a);
        Val v; v.t = e->type; v.r = a.r; v.space = a.space; v.valid = true;
        return v;
      }
      if (op == "*") {
        Val p = genValue(e->a);
        Addr a{p.r, p.space, e->type};
        if (e->type->k == Ty::Struct || e->type->k == Ty::Array) {
          Val v; v.t = e->type; v.r = p.r; v.space = p.space; v.valid = true; return v;
        }
        return load(a, e->type);
      }
      if (op == "!") {
        Val p = genCond(e->a);
        Val v = newReg(ty::basic(Ty::Bool));
        emit("not.pred " + v.r + ", " + p.r + ";");
        return v;
      }
      if (op == "-" || op == "+") {
        Val x = genValue(e->a);
        Type* t = e->type;
        x = coerce(x, t);
        if (op == "+") return x;
        Val v = newReg(t);
        if (t->k == Ty::F32) emit("neg.f32 " + v.r + ", " + x.r + ";");
        else if (t->k == Ty::F64) emit("neg.f64 " + v.r + ", " + x.r + ";");
        else if (t->k == Ty::F16) {
          Val f = coerce(x, ty::basic(Ty::F32));
          Val n = newReg(ty::basic(Ty::F32));
          emit("neg.f32 " + n.r + ", " + f.r + ";");
          return coerce(n, t);
        } else if (t->size == 8) emit("neg.s64 " + v.r + ", " + x.r + ";");
        else emit("neg.s32 " + v.r + ", " + x.r + ";");
        return v;
      }
      if (op == "~") {
        Val x = coerce(genValue(e->a), e->type);
        Val v = newReg(e->type);
        emit(std::string("not.b") + (e->type->size == 8 ? "64 " : "32 ") + v.r + ", " + x.r + ";");
        return v;
      }
      if (op == "++" || op == "--") {
        Val old = genValue(e->a);
        Type* t = e->type;
        Val one = newReg(ty::basic(Ty::I32));
        emit("mov.u32 " + one.r + ", 1;");
        Val nv;
        if (t->k == Ty::Ptr) {
          Val off = newReg(ty::basic(Ty::I64));
          emit("mul.lo.s64 " + off.r + ", " + coerce(one, ty::basic(Ty::I64)).r + ", " +
               std::to_string(t->base->size) + ";");
          nv = newReg(t);
          emit(std::string(op == "++" ? "add.u64 " : "sub.u64 ") + nv.r + ", " + old.r + ", " + off.r + ";");
        } else {
          Val c = coerce(one, t);
          nv = newReg(t);
          if (t->k == Ty::F32) emit(std::string(op == "++" ? "add.rn.f32 " : "sub.rn.f32 ") + nv.r + ", " + old.r + ", " + c.r + ";");
          else if (t->k == Ty::F64) emit(std::string(op == "++" ? "add.rn.f64 " : "sub.rn.f64 ") + nv.r + ", " + old.r + ", " + c.r + ";");
          else if (t->size == 8) emit(std::string(op == "++" ? "add.s64 " : "sub.s64 ") + nv.r + ", " + old.r + ", " + c.r + ";");
          else emit(std::string(op == "++" ? "add.s32 " : "sub.s32 ") + nv.r + ", " + old.r + ", " + c.r + ";");
        }
        // write back
        if (e->a->k == EK::Var && !e->a->var->inMemory && e->a->var->type->k != Ty::Array) {
          return bindVar(e->a->var, nv);
        } else {
          Addr a = genAddr(e->a);
          store(a, nv);
        }
        return nv;
      }
      fail("unsupported unary operator " + op, e->line);
    }
    case EK::Post: {
      Val old = genValue(e->a);
      Type* t = e->type;
      Val one = newReg(ty::basic(Ty::I32));
      emit("mov.u32 " + one.r + ", 1;");
      Val nv;
      if (t->k == Ty::Ptr) {
        Val off = newReg(ty::basic(Ty::I64));
        emit("mul.lo.s64 " + off.r + ", " + coerce(one, ty::basic(Ty::I64)).r + ", " +
             std::to_string(t->base->size) + ";");
        nv = newReg(t);
        emit(std::string(e->s == "++" ? "add.u64 " : "sub.u64 ") + nv.r + ", " + old.r + ", " + off.r + ";");
      } else {
        Val c = coerce(one, t);
        nv = newReg(t);
        if (t->k == Ty::F32) emit(std::string(e->s == "++" ? "add.rn.f32 " : "sub.rn.f32 ") + nv.r + ", " + old.r + ", " + c.r + ";");
        else if (t->k == Ty::F64) emit(std::string(e->s == "++" ? "add.rn.f64 " : "sub.rn.f64 ") + nv.r + ", " + old.r + ", " + c.r + ";");
        else if (t->size == 8) emit(std::string(e->s == "++" ? "add.s64 " : "sub.s64 ") + nv.r + ", " + old.r + ", " + c.r + ";");
        else emit(std::string(e->s == "++" ? "add.s32 " : "sub.s32 ") + nv.r + ", " + old.r + ", " + c.r + ";");
      }
      if (e->a->k == EK::Var && !e->a->var->inMemory && e->a->var->type->k != Ty::Array) {
        bindVar(e->a->var, nv);
      } else {
        Addr a = genAddr(e->a);
        store(a, nv);
      }
      return old;
    }
    case EK::Binary: return genBinary(e);
    case EK::Assign: return genAssign(e);
    case EK::Cond: {
      std::string lElse = label(), lEnd = label();
      Val p = genCond(e->a);
      emit("@" + std::string("!") + p.r + " bra " + lElse + ";");
      Val t = genValue(e->b);
      t = coerce(t, e->type);
      emit("bra " + lEnd + ";");
      body += lElse + ":\n";
      Val f = genValue(e->c);
      f = coerce(f, e->type);
      emit("mov.b" + std::to_string(e->type->size * 8) + " " + t.r + ", " + f.r + ";");
      body += lEnd + ":\n";
      return t;
    }
    case EK::Index:
    case EK::Member: {
      if (e->k == EK::Member && e->a->k == EK::Var && e->a->var->isBuiltin) {
        Val v = builtinMember(e);
        if (v.valid) return v;
      }
      Addr a = genAddr(e);
      if (e->type->k == Ty::Struct || e->type->k == Ty::Array) {
        Val v; v.t = e->type; v.r = a.r; v.space = a.space; v.valid = true; return v;
      }
      return load(a, e->type);
    }
    case EK::Cast: {
      Val v = genValue(e->a);
      return coerce(v, e->castTy);
    }
    case EK::Sizeof: {
      Val v = newReg(ty::basic(Ty::U64));
      emit("mov.b64 " + v.r + ", " + std::to_string((long long)(e->castTy ? e->castTy->size : 8)) + ";");
      return v;
    }
    case EK::Comma: {
      genValue(e->a);
      return genValue(e->b);
    }
    case EK::Call: {
      static const char* builtins[] = {"__syncthreads", "__syncthreads_count", "__syncthreads_and",
        "__syncthreads_or", "__syncwarp", "__threadfence", "__threadfence_block", "__threadfence_system",
        "atomicAdd", "atomicSub", "atomicExch", "atomicMin", "atomicMax", "atomicInc", "atomicDec",
        "atomicCAS", "atomicAnd", "atomicOr", "atomicXor", "__shfl_down_sync", "__shfl_up_sync",
        "__shfl_xor_sync", "__shfl_sync", "__ballot_sync", "__any_sync", "__all_sync", "__activemask",
        "__popc", "__popcll", "__clz", "__clzll", "__ffs", "__ffsll", "__brev", "__ldg", "__ldca",
        "__ldcg", "__float_as_int", "__float_as_uint", "__int_as_float", "__uint_as_float",
        "__double2float_rn", "__float2half_rn", "__half2float", "__double2int_rn", "__int2float_rn",
        "__saturatef", "__fmaf_rn", "__fadd_rn", "__fmul_rn", "__fdiv_rn", "__frcp_rn", "__fsqrt_rn",
        "__expf", "__logf", "__log2f", "__powf", "__sinf", "__cosf", "__tanf", "__fdividef",
        "__exp10f", "__log10f", "expf", "exp", "exp2f", "exp2", "logf", "log", "log2f", "log2",
        "sqrtf", "sqrt", "rsqrtf", "powf", "pow", "tanhf", "tanh", "sinf", "cosf", "tanf", "fabsf",
        "fabs", "fmaxf", "fmax", "fminf", "fmin", "fmaf", "fma", "floorf", "floor", "ceilf", "ceil",
        "roundf", "round", "truncf", "trunc", "nearbyintf", "nearbyint", "copysignf", "copysign",
        "min", "max", "abs", "clock", "clock64", "__nanosleep", "__trap", "trap", "__brkpt",
        "__prof_trigger", "printf", "__printf", "assert"};
      bool isBuiltin = false;
      for (auto b : builtins) if (e->s == b) { isBuiltin = true; break; }
      if (isBuiltin) return genBuiltinCall(e);
      return genCall(e);
    }
    default:
      fail("unsupported expression", e->line);
  }
}

Val FnGen::genCond(Expr* e) {
  Val v = genValue(e);
  if (e->type->k == Ty::Bool) return v;
  return coerce(v, ty::basic(Ty::Bool));
}

Val FnGen::genBinary(Expr* e) {
  const std::string& op = e->s;
  if (op == "&&" || op == "||") {
    std::string lFalse = label(), lTrue = label(), lEnd = label();
    Val res = newReg(ty::basic(Ty::Bool));
    Val a = genCond(e->a);
    if (op == "&&") {
      emit("@" + std::string("!") + a.r + " bra " + lFalse + ";");
      Val b = genCond(e->b);
      emit("@" + std::string("!") + b.r + " bra " + lFalse + ";");
      emit("mov.pred " + res.r + ", 1;");
      emit("bra " + lEnd + ";");
      body += lFalse + ":\n";
      emit("mov.pred " + res.r + ", 0;");
      body += lEnd + ":\n";
    } else {
      emit("@" + a.r + " bra " + lTrue + ";");
      Val b = genCond(e->b);
      emit("@" + b.r + " bra " + lTrue + ";");
      emit("mov.pred " + res.r + ", 0;");
      emit("bra " + lEnd + ";");
      body += lTrue + ":\n";
      emit("mov.pred " + res.r + ", 1;");
      body += lEnd + ":\n";
    }
    return res;
  }
  if (op == "==" || op == "!=" || op == "<" || op == ">" || op == "<=" || op == ">=") {
    Val a = genValue(e->a), b = genValue(e->b);
    Type* ct = a.t;
    if (a.t->k == Ty::Ptr) ct = ty::basic(Ty::U64);
    a = coerce(a, ct);
    b = coerce(b, ct);
    Val r = newReg(ty::basic(Ty::Bool));
    const char* cmp = "eq";
    if (op == "==") cmp = "eq"; else if (op == "!=") cmp = "ne";
    else if (op == "<") cmp = isFloat(ct) ? "lt" : (isSignedInt(ct) ? "lt" : "lo");
    else if (op == ">") cmp = isFloat(ct) ? "gt" : (isSignedInt(ct) ? "gt" : "hi");
    else if (op == "<=") cmp = isFloat(ct) ? "le" : (isSignedInt(ct) ? "le" : "ls");
    else if (op == ">=") cmp = isFloat(ct) ? "ge" : (isSignedInt(ct) ? "ge" : "hs");
    emit(std::string("setp.") + cmp + "." + ptxType(ct) + " " + r.r + ", " + a.r + ", " + b.r + ";");
    return r;
  }
  // pointer arithmetic
  if (op == "+" || op == "-") {
    if (e->type->k == Ty::Ptr) {
      Val p, idx;
      bool pLeft = e->a->type->k == Ty::Ptr;
      p = genValue(e->a);
      idx = genValue(e->b);
      if (!pLeft) { std::swap(p, idx); }
      Val i = coerce(idx, ty::basic(Ty::I64));
      std::string off = i.r;
      int esz = e->type->base->size;
      if (esz != 1) {
        off = "%rd" + std::to_string(nrd++);
        emit("mul.lo.s64 " + off + ", " + i.r + ", " + std::to_string(esz) + ";");
      }
      Val r = newReg(e->type);
      emit((op == "+" ? "add.u64 " : "sub.u64 ") + r.r + ", " + p.r + ", " + off + ";");
      r.space = p.space;
      return r;
    }
    if (op == "-" && e->a->type->k == Ty::Ptr && e->b->type->k == Ty::Ptr) {
      Val a = genValue(e->a), b = genValue(e->b);
      Val d = newReg(ty::basic(Ty::I64));
      emit("sub.s64 " + d.r + ", " + a.r + ", " + b.r + ";");
      int esz = e->a->type->base->size;
      if (esz != 1) {
        Val q = newReg(ty::basic(Ty::I64));
        emit("div.s64 " + q.r + ", " + d.r + ", " + std::to_string(esz) + ";");
        return q;
      }
      return d;
    }
  }
  Val a = genValue(e->a), b = genValue(e->b);
  Type* t = e->type;
  a = coerce(a, t); b = coerce(b, t);
  Val r = newReg(t);
  std::string sfx = t->k == Ty::F64 ? "f64" : (t->k == Ty::F32 ? "f32" : "");
  if (isFloat(t)) {
    if (t->k == Ty::F16) {
      Val af = coerce(a, ty::basic(Ty::F32)), bf = coerce(b, ty::basic(Ty::F32));
      Val rf = newReg(ty::basic(Ty::F32));
      std::string in = op == "+" ? "add.rn.f32" : op == "-" ? "sub.rn.f32" : op == "*" ? "mul.rn.f32" : "div.rn.f32";
      emit(in + " " + rf.r + ", " + af.r + ", " + bf.r + ";");
      return coerce(rf, t);
    }
    std::string in;
    if (op == "+") in = "add.rn." + sfx;
    else if (op == "-") in = "sub.rn." + sfx;
    else if (op == "*") in = "mul.rn." + sfx;
    else if (op == "/") in = "div.rn." + sfx;
    else fail("bad float operator " + op, e->line);
    emit(in + " " + r.r + ", " + a.r + ", " + b.r + ";");
    return r;
  }
  int sz = t->size;
  std::string bits = sz == 8 ? "64" : "32";
  bool sg = isSignedInt(t);
  if (op == "+") emit("add.s" + bits + " " + r.r + ", " + a.r + ", " + b.r + ";");
  else if (op == "-") emit("sub.s" + bits + " " + r.r + ", " + a.r + ", " + b.r + ";");
  else if (op == "*") emit(std::string("mul.lo.s") + bits + " " + r.r + ", " + a.r + ", " + b.r + ";");
  else if (op == "/") emit(std::string("div.") + (sg ? "s" : "u") + bits + " " + r.r + ", " + a.r + ", " + b.r + ";");
  else if (op == "%") emit(std::string("rem.") + (sg ? "s" : "u") + bits + " " + r.r + ", " + a.r + ", " + b.r + ";");
  else if (op == "&") emit(std::string("and.b") + bits + " " + r.r + ", " + a.r + ", " + b.r + ";");
  else if (op == "|") emit(std::string("or.b") + bits + " " + r.r + ", " + a.r + ", " + b.r + ";");
  else if (op == "^") emit(std::string("xor.b") + bits + " " + r.r + ", " + a.r + ", " + b.r + ";");
  else if (op == "<<") emit(std::string("shl.b") + bits + " " + r.r + ", " + a.r + ", " + b.r + ";");
  else if (op == ">>") emit(std::string(sg ? "shr.s" : "shr.u") + bits + " " + r.r + ", " + a.r + ", " + b.r + ";");
  else fail("unsupported operator " + op, e->line);
  return r;
}

Val FnGen::genAssign(Expr* e) {
  const std::string& op = e->s;
  Type* t = e->a->type;
  Val rhs = genValue(e->b);
  if (op != "=") {
    std::string baseOp = op.substr(0, op.size() - 1);
    Val cur;
    if (e->a->k == EK::Var && !e->a->var->inMemory && e->a->var->type->k != Ty::Array &&
        e->a->var->type->k != Ty::Struct) {
      cur = genValue(e->a);
    } else {
      Addr a = genAddr(e->a);
      cur = load(a, t);
    }
    if (t->k == Ty::Ptr) {
      Val idx = coerce(rhs, ty::basic(Ty::I64));
      std::string off = idx.r;
      if (t->base->size != 1) {
        off = "%rd" + std::to_string(nrd++);
        emit("mul.lo.s64 " + off + ", " + idx.r + ", " + std::to_string(t->base->size) + ";");
      }
      Val r = newReg(t);
      emit((baseOp == "+" ? "add.u64 " : "sub.u64 ") + r.r + ", " + cur.r + ", " + off + ";");
      r.space = cur.space;
      rhs = r;
    } else if (isFloat(t)) {
      Val ca = coerce(cur, t), cb = coerce(rhs, t);
      if (t->k == Ty::F16) {
        Val af = coerce(ca, ty::basic(Ty::F32)), bf = coerce(cb, ty::basic(Ty::F32));
        Val rf = newReg(ty::basic(Ty::F32));
        std::string in = baseOp == "+" ? "add.rn.f32" : baseOp == "-" ? "sub.rn.f32" :
                         baseOp == "*" ? "mul.rn.f32" : "div.rn.f32";
        emit(in + " " + rf.r + ", " + af.r + ", " + bf.r + ";");
        rhs = coerce(rf, t);
      } else {
        std::string in = baseOp == "+" ? "add.rn" : baseOp == "-" ? "sub.rn" :
                         baseOp == "*" ? "mul.rn" : "div.rn";
        Val r = newReg(t);
        emit(in + "." + ptxType(t) + " " + r.r + ", " + ca.r + ", " + cb.r + ";");
        rhs = r;
      }
    } else {
      Val ca = coerce(cur, t), cb = coerce(rhs, t);
      int sz = t->size; std::string bits = sz == 8 ? "64" : "32";
      bool sg = isSignedInt(t);
      Val r = newReg(t);
      if (baseOp == "+") emit("add.s" + bits + " " + r.r + ", " + ca.r + ", " + cb.r + ";");
      else if (baseOp == "-") emit("sub.s" + bits + " " + r.r + ", " + ca.r + ", " + cb.r + ";");
      else if (baseOp == "*") emit("mul.lo.s" + bits + " " + r.r + ", " + ca.r + ", " + cb.r + ";");
      else if (baseOp == "/") emit(std::string("div.") + (sg ? "s" : "u") + bits + " " + r.r + ", " + ca.r + ", " + cb.r + ";");
      else if (baseOp == "%") emit(std::string("rem.") + (sg ? "s" : "u") + bits + " " + r.r + ", " + ca.r + ", " + cb.r + ";");
      else if (baseOp == "&") emit("and.b" + bits + " " + r.r + ", " + ca.r + ", " + cb.r + ";");
      else if (baseOp == "|") emit("or.b" + bits + " " + r.r + ", " + ca.r + ", " + cb.r + ";");
      else if (baseOp == "^") emit("xor.b" + bits + " " + r.r + ", " + ca.r + ", " + cb.r + ";");
      else if (baseOp == "<<") emit("shl.b" + bits + " " + r.r + ", " + ca.r + ", " + cb.r + ";");
      else if (baseOp == ">>") emit(std::string(sg ? "shr.s" : "shr.u") + bits + " " + r.r + ", " + ca.r + ", " + cb.r + ";");
      else fail("unsupported compound operator " + op, e->line);
      rhs = r;
    }
  }
  Val v = coerce(rhs, t);
  if (e->a->k == EK::Var && !e->a->var->inMemory && e->a->var->type->k != Ty::Array &&
      e->a->var->type->k != Ty::Struct) {
    return bindVar(e->a->var, v);
  }
  Addr a = genAddr(e->a);
  store(a, v);
  return v;
}


Val FnGen::toGeneric(Val v) {
  if (!v.valid || v.t->k != Ty::Ptr) return v;
  if (v.space == AS::Generic) return v;
  Val o = newReg(v.t);
  std::string op = v.space == AS::Shared ? "cvta.shared.u64" : v.space == AS::Local ? "cvta.local.u64" : "cvta.global.u64";
  emit(op + " " + o.r + ", " + v.r + ";");
  o.space = AS::Generic;
  o.t = ty::ptr(v.t->base, AS::Generic);
  return o;
}

Val FnGen::genCall(Expr* e) {
  FuncDecl* callee = e->fn;
  if (!callee) fail("call to unknown function", e->line);
  std::vector<std::string> args;
  for (size_t i = 0; i < e->args.size(); i++) {
    Val v = genValue(e->args[i]);
    Type* pt = callee->params[i]->type;
    if (pt->k == Ty::Ptr) {
      if (v.space != AS::Generic && pt->space == AS::Generic) v = toGeneric(v);
      v = coerce(v, pt);
      args.push_back(v.r);
    } else {
      v = coerce(v, pt);
      args.push_back(v.r);
    }
  }
  std::string argl;
  for (size_t i = 0; i < args.size(); i++) { if (i) argl += ", "; argl += args[i]; }
  if (callee->ret->k == Ty::Void) {
    emit("call.uni " + callee->name + ", (" + argl + ");");
    return Val();
  }
  Val r = newReg(callee->ret);
  emit("call.uni (" + r.r + "), " + callee->name + ", (" + argl + ");");
  return coerce(r, e->type);
}

static bool isF32Name(const std::string& n) {
  static const char* l[] = {"expf", "exp2f", "logf", "log2f", "sqrtf", "rsqrtf", "tanhf", "sinf",
    "cosf", "tanf", "fabsf", "fmaxf", "fminf", "fmaf", "floorf", "ceilf", "roundf", "truncf",
    "nearbyintf", "copysignf", "__expf", "__logf", "__log2f", "__powf", "__sinf", "__cosf",
    "__tanf", "__exp10f", "__log10f", "__fmaf_rn", "__fadd_rn", "__fmul_rn", "__fdiv_rn",
    "__frcp_rn", "__fsqrt_rn", "__saturatef", "__fdividef"};
  for (auto s : l) if (n == s) return true;
  return false;
}
static bool isF64Name(const std::string& n) {
  static const char* l[] = {"exp", "exp2", "log", "log2", "sqrt", "tanh", "sin", "cos", "tan",
    "fabs", "fmax", "fmin", "fma", "floor", "ceil", "round", "trunc", "nearbyint", "copysign",
    "pow"};
  for (auto s : l) if (n == s) return true;
  return false;
}

Val FnGen::genBuiltinCall(Expr* e) {
  const std::string& n = e->s;
  auto arg = [&](size_t i) { return genValue(e->args[i]); };
  auto numArgs = e->args.size();

  if (n == "__syncthreads") { emit("bar.sync 0;"); return Val(); }
  if (n == "__syncthreads_count") {
    Val p = genCond(e->args[0]);
    Val r = newReg(ty::basic(Ty::I32));
    emit("bar.red.popc.u32 " + r.r + ", 0, " + p.r + ";");
    return r;
  }
  if (n == "__syncthreads_and" || n == "__syncthreads_or") {
    Val p = genCond(e->args[0]);
    Val r = newReg(ty::basic(Ty::Bool));
    emit(std::string("bar.red.") + (n == "__syncthreads_and" ? "and" : "or") + ".pred " + r.r + ", 0, " + p.r + ";");
    return r;
  }
  if (n == "__syncwarp") {
    Val m = coerce(arg(0), ty::basic(Ty::U32));
    emit("bar.warp.sync " + m.r + ";");
    return Val();
  }
  if (n == "__threadfence") { emit("membar.gl;"); return Val(); }
  if (n == "__threadfence_block") { emit("membar.cta;"); return Val(); }
  if (n == "__threadfence_system") { emit("membar.sys;"); return Val(); }

  if (n.compare(0, 6, "atomic") == 0) {
    Val p = arg(0);
    if (p.t->k != Ty::Ptr) fail("atomic operation requires a pointer", e->line);
    Type* vt = p.t->base;
    std::string sp = spaceSuffix(p.space);
    if (n == "atomicCAS") {
      Val cmpv = coerce(arg(1), vt);
      Val newv = coerce(arg(2), vt);
      Val out = newReg(vt);
      std::string bits = vt->size == 8 ? "b64" : "b32";
      emit("atom" + sp + ".cas." + bits + " " + out.r + ", [" + p.r + "], " + cmpv.r + ", " + newv.r + ";");
      return out;
    }
    Val v = coerce(arg(1), vt);
    Val out = newReg(vt);
    auto atomOp = [&](const std::string& op, const std::string& ty, const std::string& a, const std::string& b) {
      emit("atom" + sp + "." + op + "." + ty + " " + out.r + ", [" + p.r + "], " + a + ";");
      (void)b;
    };
    if (n == "atomicAdd") {
      if (vt->k == Ty::F32) atomOp("add", "f32", v.r, "");
      else if (vt->k == Ty::F64) atomOp("add", "f64", v.r, "");
      else if (vt->size == 8) atomOp("add", "u64", v.r, "");
      else atomOp("add", "u32", v.r, "");
    } else if (n == "atomicSub") {
      if (vt->k == Ty::F32) {
        Val nv = newReg(ty::basic(Ty::F32));
        emit("neg.f32 " + nv.r + ", " + v.r + ";");
        atomOp("add", "f32", nv.r, "");
      } else if (vt->size == 8) {
        Val nv = newReg(vt);
        emit("neg.s64 " + nv.r + ", " + v.r + ";");
        atomOp("add", "u64", nv.r, "");
      } else {
        Val nv = newReg(vt);
        emit("neg.s32 " + nv.r + ", " + v.r + ";");
        atomOp("add", "u32", nv.r, "");
      }
    } else if (n == "atomicExch") {
      atomOp("exch", vt->size == 8 ? "b64" : "b32", v.r, "");
    } else if (n == "atomicMin" || n == "atomicMax") {
      if (isFloat(vt)) fail("atomicMin/atomicMax on float are not supported", e->line);
      bool isMin = n == "atomicMin";
      bool sg = isSignedInt(vt);
      if (vt->size == 8) atomOp(isMin ? "min" : "max", std::string(sg ? "s" : "u") + "64", v.r, "");
      else atomOp(isMin ? "min" : "max", std::string(sg ? "s" : "u") + "32", v.r, "");
    } else if (n == "atomicAnd" || n == "atomicOr" || n == "atomicXor") {
      std::string op = n == "atomicAnd" ? "and" : n == "atomicOr" ? "or" : "xor";
      atomOp(op, vt->size == 8 ? "b64" : "b32", v.r, "");
    } else if (n == "atomicInc" || n == "atomicDec") {
      fail("atomicInc/atomicDec are not implemented", e->line);
    } else {
      fail("unsupported atomic " + n, e->line);
    }
    return out;
  }

  if (n == "__shfl_down_sync" || n == "__shfl_up_sync" || n == "__shfl_xor_sync" || n == "__shfl_sync") {
    Val mask = coerce(arg(0), ty::basic(Ty::U32));
    Val src = arg(1);
    Val delta = coerce(arg(2), ty::basic(Ty::U32));
    int width = 32;
    if (numArgs > 3) {
      if (e->args[3]->k == EK::Int) width = (int)e->args[3]->ival;
      else { Val w = coerce(arg(3), ty::basic(Ty::U32)); (void)w; }
    }
    if (src.t->size != 4) fail("warp shuffle supports 32-bit values only", e->line);
    Val out = newReg(src.t);
    std::string kind = n == "__shfl_down_sync" ? "down" : n == "__shfl_up_sync" ? "up" :
                       n == "__shfl_xor_sync" ? "bfly" : "idx";
    int clamp = (kind == "up") ? 0 : (width - 1);
    emit("shfl.sync." + kind + ".b32 " + out.r + ", " + src.r + ", " + delta.r + ", " +
         std::to_string(clamp) + ", " + mask.r + ";");
    return out;
  }
  if (n == "__ballot_sync") {
    Val mask = coerce(arg(0), ty::basic(Ty::U32));
    Val p = genCond(e->args[1]);
    Val out = newReg(ty::basic(Ty::U32));
    emit("vote.sync.ballot.b32 " + out.r + ", " + p.r + ", " + mask.r + ";");
    return out;
  }
  if (n == "__any_sync" || n == "__all_sync") {
    Val mask = coerce(arg(0), ty::basic(Ty::U32));
    Val p = genCond(e->args[1]);
    Val out = newReg(ty::basic(Ty::Bool));
    emit(std::string("vote.sync.") + (n == "__any_sync" ? "any" : "all") + ".pred " + out.r + ", " + p.r + ", " + mask.r + ";");
    return out;
  }
  if (n == "__activemask") {
    Val out = newReg(ty::basic(Ty::U32));
    emit("activemask.b32 " + out.r + ";");
    return out;
  }
  if (n == "__popc" || n == "__popcll") {
    Val v = coerce(arg(0), ty::basic(n == "__popc" ? Ty::U32 : Ty::U64));
    Val out = newReg(ty::basic(Ty::I32));
    emit(std::string("popc.b") + (n == "__popc" ? "32 " : "64 ") + out.r + ", " + v.r + ";");
    return out;
  }
  if (n == "__clz" || n == "__clzll") {
    Val v = coerce(arg(0), ty::basic(n == "__clz" ? Ty::U32 : Ty::U64));
    Val out = newReg(ty::basic(Ty::I32));
    emit(std::string("clz.b") + (n == "__clz" ? "32 " : "64 ") + out.r + ", " + v.r + ";");
    return out;
  }
  if (n == "__ffs" || n == "__ffsll") {
    Val v = coerce(arg(0), ty::basic(n == "__ffs" ? Ty::U32 : Ty::U64));
    Val rev = newReg(v.t);
    emit(std::string("brev.b") + (n == "__ffs" ? "32 " : "64 ") + rev.r + ", " + v.r + ";");
    Val bf = newReg(ty::basic(Ty::U32));
    emit(std::string("bfind.u") + (n == "__ffs" ? "32 " : "64 ") + bf.r + ", " + rev.r + ";");
    Val out = newReg(ty::basic(Ty::I32));
    if (n == "__ffs") emit("sub.s32 " + out.r + ", 31, " + bf.r + ";");
    else emit("sub.s32 " + out.r + ", 63, " + bf.r + ";");
    return out;
  }
  if (n == "__brev") {
    Val v = coerce(arg(0), ty::basic(Ty::U32));
    Val out = newReg(v.t);
    emit("brev.b32 " + out.r + ", " + v.r + ";");
    return out;
  }
  if (n == "__ldg" || n == "__ldca" || n == "__ldcg") {
    Val p = arg(0);
    Addr a{p.r, p.space, p.t->base};
    return load(a, p.t->base, n == "__ldg");
  }
  if (n == "__float_as_int" || n == "__float_as_uint" || n == "__int_as_float" || n == "__uint_as_float") {
    Val v = arg(0);
    Type* t = n == "__float_as_int" ? ty::basic(Ty::I32) :
              n == "__float_as_uint" ? ty::basic(Ty::U32) : ty::basic(Ty::F32);
    Val out = newReg(t);
    emit("mov.b32 " + out.r + ", " + v.r + ";");
    return out;
  }
  if (n == "__double2float_rn") {
    Val v = coerce(arg(0), ty::basic(Ty::F64));
    Val out = newReg(ty::basic(Ty::F32));
    emit("cvt.rn.f32.f64 " + out.r + ", " + v.r + ";");
    return out;
  }
  if (n == "__double2int_rn") {
    Val v = coerce(arg(0), ty::basic(Ty::F64));
    Val out = newReg(ty::basic(Ty::I32));
    emit("cvt.rni.s32.f64 " + out.r + ", " + v.r + ";");
    return out;
  }
  if (n == "__int2float_rn") {
    Val v = coerce(arg(0), ty::basic(Ty::I32));
    Val out = newReg(ty::basic(Ty::F32));
    emit("cvt.rn.f32.s32 " + out.r + ", " + v.r + ";");
    return out;
  }
  if (n == "__float2half_rn" || n == "__float2half") {
    Val v = coerce(arg(0), ty::basic(Ty::F32));
    Val out = newReg(ty::basic(Ty::F16));
    emit("cvt.rn.f16.f32 " + out.r + ", " + v.r + ";");
    return out;
  }
  if (n == "__half2float" || n == "__half2float_rn") {
    Val v = coerce(arg(0), ty::basic(Ty::F16));
    Val out = newReg(ty::basic(Ty::F32));
    emit("cvt.f32.f16 " + out.r + ", " + v.r + ";");
    return out;
  }
  if (n == "clock") {
    Val out = newReg(ty::basic(Ty::U32));
    emit("mov.u32 " + out.r + ", %clock;");
    return out;
  }
  if (n == "clock64") {
    Val out = newReg(ty::basic(Ty::U64));
    emit("mov.u64 " + out.r + ", %clock64;");
    return out;
  }
  if (n == "__nanosleep") {
    Val v = coerce(arg(0), ty::basic(Ty::U32));
    emit("nanosleep.u32 " + v.r + ";");
    return Val();
  }
  if (n == "__trap" || n == "trap") { emit("trap;"); return Val(); }
  if (n == "__brkpt") { emit("brkpt;"); return Val(); }
  if (n == "printf" || n == "__printf") fail("printf is not supported by VP MODA", e->line);
  if (n == "assert") fail("assert is not supported by VP MODA", e->line);

  // --- math -----------------------------------------------------------
  if (n == "expf" || n == "__expf" || n == "exp2f" || n == "__powf" || n == "powf" ||
      n == "logf" || n == "__logf" || n == "log2f" || n == "__log2f" || n == "log10f" ||
      n == "__log10f" || n == "exp10f" || n == "__exp10f") {
    Val x = coerce(arg(0), ty::basic(Ty::F32));
    if (n == "expf" || n == "__expf") {
      Val t = newReg(ty::basic(Ty::F32));
      emit("mul.rn.f32 " + t.r + ", " + x.r + ", 0f3FB8AA3B;");
      Val r = newReg(ty::basic(Ty::F32));
      emit("ex2.approx.f32 " + r.r + ", " + t.r + ";");
      return r;
    }
    if (n == "exp2f") { Val r = newReg(ty::basic(Ty::F32)); emit("ex2.approx.f32 " + r.r + ", " + x.r + ";"); return r; }
    if (n == "logf" || n == "__logf") {
      Val t = newReg(ty::basic(Ty::F32));
      emit("lg2.approx.f32 " + t.r + ", " + x.r + ";");
      Val r = newReg(ty::basic(Ty::F32));
      emit("mul.rn.f32 " + r.r + ", " + t.r + ", 0f3F317218;");
      return r;
    }
    if (n == "log2f" || n == "__log2f") { Val r = newReg(ty::basic(Ty::F32)); emit("lg2.approx.f32 " + r.r + ", " + x.r + ";"); return r; }
    if (n == "log10f" || n == "__log10f") {
      Val t = newReg(ty::basic(Ty::F32));
      emit("lg2.approx.f32 " + t.r + ", " + x.r + ";");
      Val r = newReg(ty::basic(Ty::F32));
      emit("mul.rn.f32 " + r.r + ", " + t.r + ", 0f3E9A209B;");
      return r;
    }
    if (n == "exp10f" || n == "__exp10f") {
      Val t = newReg(ty::basic(Ty::F32));
      emit("mul.rn.f32 " + t.r + ", " + x.r + ", 0f40549A78;");
      Val r = newReg(ty::basic(Ty::F32));
      emit("ex2.approx.f32 " + r.r + ", " + t.r + ";");
      return r;
    }
    // powf(x,y) = exp2(y*log2(x))
    Val y = coerce(arg(1), ty::basic(Ty::F32));
    Val lg = newReg(ty::basic(Ty::F32));
    emit("lg2.approx.f32 " + lg.r + ", " + x.r + ";");
    Val t = newReg(ty::basic(Ty::F32));
    emit("mul.rn.f32 " + t.r + ", " + lg.r + ", " + y.r + ";");
    Val r = newReg(ty::basic(Ty::F32));
    emit("ex2.approx.f32 " + r.r + ", " + t.r + ";");
    return r;
  }
  if (n == "sqrtf" || n == "__fsqrt_rn") {
    Val x = coerce(arg(0), ty::basic(Ty::F32));
    Val r = newReg(ty::basic(Ty::F32));
    emit("sqrt.rn.f32 " + r.r + ", " + x.r + ";");
    return r;
  }
  if (n == "rsqrtf") {
    Val x = coerce(arg(0), ty::basic(Ty::F32));
    Val r = newReg(ty::basic(Ty::F32));
    emit("rsqrt.approx.f32 " + r.r + ", " + x.r + ";");
    return r;
  }
  if (n == "tanhf" || n == "sinf" || n == "cosf" || n == "tanf" || n == "__sinf" || n == "__cosf" || n == "__tanf") {
    Val x = coerce(arg(0), ty::basic(Ty::F32));
    Val r = newReg(ty::basic(Ty::F32));
    if (n == "tanhf" && cg.opts.arch < 75) {
      // sm_70 has no tanh.approx: 2/(1+exp(-2x)) - 1
      Val t = newReg(ty::basic(Ty::F32));
      emit("mul.rn.f32 " + t.r + ", " + x.r + ", 0fC038AA3B;");
      Val e = newReg(ty::basic(Ty::F32));
      emit("ex2.approx.f32 " + e.r + ", " + t.r + ";");
      Val one = newReg(ty::basic(Ty::F32));
      emit("mov.b32 " + one.r + ", 0f3F800000;");
      Val den = newReg(ty::basic(Ty::F32));
      emit("add.rn.f32 " + den.r + ", " + one.r + ", " + e.r + ";");
      Val num = newReg(ty::basic(Ty::F32));
      emit("mov.b32 " + num.r + ", 0f40000000;");
      Val q = newReg(ty::basic(Ty::F32));
      emit("div.rn.f32 " + q.r + ", " + num.r + ", " + den.r + ";");
      emit("sub.rn.f32 " + r.r + ", " + q.r + ", " + one.r + ";");
      return r;
    }
    std::string op = n == "tanhf" ? "tanh.approx.f32" : n == "sinf" || n == "__sinf" ? "sin.approx.f32" :
                     n == "cosf" || n == "__cosf" ? "cos.approx.f32" : "tan.approx.f32";
    emit(op + " " + r.r + ", " + x.r + ";");
    return r;
  }
  if (n == "fabsf") {
    Val x = coerce(arg(0), ty::basic(Ty::F32));
    Val r = newReg(ty::basic(Ty::F32));
    emit("abs.f32 " + r.r + ", " + x.r + ";");
    return r;
  }
  if (n == "fmaxf" || n == "fminf") {
    Val a = coerce(arg(0), ty::basic(Ty::F32)), b = coerce(arg(1), ty::basic(Ty::F32));
    Val r = newReg(ty::basic(Ty::F32));
    emit(std::string(n == "fmaxf" ? "max.f32 " : "min.f32 ") + r.r + ", " + a.r + ", " + b.r + ";");
    return r;
  }
  if (n == "__fmaf_rn" || n == "fmaf") {
    Val a = coerce(arg(0), ty::basic(Ty::F32)), b = coerce(arg(1), ty::basic(Ty::F32)), c = coerce(arg(2), ty::basic(Ty::F32));
    Val r = newReg(ty::basic(Ty::F32));
    emit("fma.rn.f32 " + r.r + ", " + a.r + ", " + b.r + ", " + c.r + ";");
    return r;
  }
  if (n == "__fadd_rn" || n == "__fmul_rn" || n == "__fdiv_rn") {
    Val a = coerce(arg(0), ty::basic(Ty::F32)), b = coerce(arg(1), ty::basic(Ty::F32));
    Val r = newReg(ty::basic(Ty::F32));
    std::string op = n == "__fadd_rn" ? "add.rn.f32" : n == "__fmul_rn" ? "mul.rn.f32" : "div.rn.f32";
    emit(op + " " + r.r + ", " + a.r + ", " + b.r + ";");
    return r;
  }
  if (n == "__frcp_rn") {
    Val a = coerce(arg(0), ty::basic(Ty::F32));
    Val one = newReg(ty::basic(Ty::F32));
    emit("mov.b32 " + one.r + ", 0f3F800000;");
    Val r = newReg(ty::basic(Ty::F32));
    emit("div.rn.f32 " + r.r + ", " + one.r + ", " + a.r + ";");
    return r;
  }
  if (n == "__saturatef") {
    Val x = coerce(arg(0), ty::basic(Ty::F32));
    Val lo = newReg(ty::basic(Ty::F32));
    emit("max.f32 " + lo.r + ", " + x.r + ", 0f00000000;");
    Val r = newReg(ty::basic(Ty::F32));
    emit("min.f32 " + r.r + ", " + lo.r + ", 0f3F800000;");
    return r;
  }
  if (n == "floorf" || n == "ceilf" || n == "truncf" || n == "roundf" || n == "nearbyintf") {
    Val x = coerce(arg(0), ty::basic(Ty::F32));
    Val r = newReg(ty::basic(Ty::F32));
    std::string op = n == "floorf" ? "cvt.rmi.f32.f32" : n == "ceilf" ? "cvt.rpi.f32.f32" :
                     n == "truncf" ? "cvt.rzi.f32.f32" : "cvt.rni.f32.f32";
    emit(op + " " + r.r + ", " + x.r + ";");
    return r;
  }
  if (isF64Name(n)) {
    if (n == "sqrt") {
      Val x = coerce(arg(0), ty::basic(Ty::F64));
      Val r = newReg(ty::basic(Ty::F64));
      emit("sqrt.rn.f64 " + r.r + ", " + x.r + ";");
      return r;
    }
    if (n == "fabs") {
      Val x = coerce(arg(0), ty::basic(Ty::F64));
      Val r = newReg(ty::basic(Ty::F64));
      emit("abs.f64 " + r.r + ", " + x.r + ";");
      return r;
    }
    if (n == "fmax" || n == "fmin") {
      Val a = coerce(arg(0), ty::basic(Ty::F64)), b = coerce(arg(1), ty::basic(Ty::F64));
      Val r = newReg(ty::basic(Ty::F64));
      emit(std::string(n == "fmax" ? "max.f64 " : "min.f64 ") + r.r + ", " + a.r + ", " + b.r + ";");
      return r;
    }
    if (n == "fma") {
      Val a = coerce(arg(0), ty::basic(Ty::F64)), b = coerce(arg(1), ty::basic(Ty::F64)), c = coerce(arg(2), ty::basic(Ty::F64));
      Val r = newReg(ty::basic(Ty::F64));
      emit("fma.rn.f64 " + r.r + ", " + a.r + ", " + b.r + ", " + c.r + ";");
      return r;
    }
    if (n == "floor" || n == "ceil" || n == "trunc" || n == "round" || n == "nearbyint") {
      Val x = coerce(arg(0), ty::basic(Ty::F64));
      Val r = newReg(ty::basic(Ty::F64));
      std::string op = n == "floor" ? "cvt.rmi.f64.f64" : n == "ceil" ? "cvt.rpi.f64.f64" :
                       n == "trunc" ? "cvt.rzi.f64.f64" : "cvt.rni.f64.f64";
      emit(op + " " + r.r + ", " + x.r + ";");
      return r;
    }
    // Double transcendentals: computed in single precision (documented limitation).
    std::vector<Val> conv;
    for (size_t i = 0; i < numArgs; i++) conv.push_back(coerce(arg(i), ty::basic(Ty::F32)));
    std::string mapped = n + "f";
    Val r32;
    if (n == "pow") {
      Val t = newReg(ty::basic(Ty::F32));
      emit("lg2.approx.f32 " + t.r + ", " + conv[0].r + ";");
      Val m = newReg(ty::basic(Ty::F32));
      emit("mul.rn.f32 " + m.r + ", " + t.r + ", " + conv[1].r + ";");
      r32 = newReg(ty::basic(Ty::F32));
      emit("ex2.approx.f32 " + r32.r + ", " + m.r + ";");
    } else if (n == "tanh") {
      r32 = newReg(ty::basic(Ty::F32));
      emit("tanh.approx.f32 " + r32.r + ", " + conv[0].r + ";");
    } else if (n == "sin" || n == "cos" || n == "tan") {
      r32 = newReg(ty::basic(Ty::F32));
      emit(n + ".approx.f32 " + r32.r + ", " + conv[0].r + ";");
    } else if (n == "exp" || n == "exp2") {
      if (n == "exp") {
        Val t = newReg(ty::basic(Ty::F32));
        emit("mul.rn.f32 " + t.r + ", " + conv[0].r + ", 0f3FB8AA3B;");
        r32 = newReg(ty::basic(Ty::F32));
        emit("ex2.approx.f32 " + r32.r + ", " + t.r + ";");
      } else {
        r32 = newReg(ty::basic(Ty::F32));
        emit("ex2.approx.f32 " + r32.r + ", " + conv[0].r + ";");
      }
    } else if (n == "log" || n == "log2") {
      if (n == "log") {
        Val t = newReg(ty::basic(Ty::F32));
        emit("lg2.approx.f32 " + t.r + ", " + conv[0].r + ";");
        r32 = newReg(ty::basic(Ty::F32));
        emit("mul.rn.f32 " + r32.r + ", " + t.r + ", 0f3F317218;");
      } else {
        r32 = newReg(ty::basic(Ty::F32));
        emit("lg2.approx.f32 " + r32.r + ", " + conv[0].r + ";");
      }
    } else {
      fail("unsupported double math function " + n, e->line);
    }
    Val out = newReg(ty::basic(Ty::F64));
    emit("cvt.f64.f32 " + out.r + ", " + r32.r + ";");
    return out;
  }
  if (n == "min" || n == "max") {
    Val a = genValue(e->args[0]), b = genValue(e->args[1]);
    Type* t = e->type;
    a = coerce(a, t); b = coerce(b, t);
    Val r = newReg(t);
    std::string op = std::string(n == "min" ? "min." : "max.");
    if (t->k == Ty::F32) emit(op + "f32 " + r.r + ", " + a.r + ", " + b.r + ";");
    else if (t->k == Ty::F64) emit(op + "f64 " + r.r + ", " + a.r + ", " + b.r + ";");
    else if (t->size == 8) emit(op + (isSignedInt(t) ? "s64 " : "u64 ") + r.r + ", " + a.r + ", " + b.r + ";");
    else emit(op + (isSignedInt(t) ? "s32 " : "u32 ") + r.r + ", " + a.r + ", " + b.r + ";");
    return r;
  }
  if (n == "abs") {
    Val a = genValue(e->args[0]);
    Type* t = e->type;
    a = coerce(a, t);
    Val r = newReg(t);
    if (t->k == Ty::F32) emit("abs.f32 " + r.r + ", " + a.r + ";");
    else if (t->k == Ty::F64) emit("abs.f64 " + r.r + ", " + a.r + ";");
    else emit("abs.s32 " + r.r + ", " + a.r + ";");
    return r;
  }
  if (n == "copysignf") {
    Val a = coerce(arg(0), ty::basic(Ty::F32)), b = coerce(arg(1), ty::basic(Ty::F32));
    Val ma = newReg(ty::basic(Ty::F32));
    emit("abs.f32 " + ma.r + ", " + a.r + ";");
    Val mb = newReg(ty::basic(Ty::F32));
    emit("and.b32 " + mb.r + ", " + b.r + ", 0f80000000;");
    Val r = newReg(ty::basic(Ty::F32));
    emit("or.b32 " + r.r + ", " + ma.r + ", " + mb.r + ";");
    return r;
  }
  fail("unimplemented builtin " + n, e->line);
}

// ======================= statements ======================================
void FnGen::genStmt(Stmt* s) {
  if (!s) return;
  switch (s->k) {
    case SK::Block: for (auto* b : s->body) genStmt(b); break;
    case SK::Empty: break;
    case SK::Expr: genValue(s->e); break;
    case SK::Decl: {
      for (auto* v : s->decls) {
        if (v->type->k == Ty::Array) {
          VarDecl* vd = v;
          assignVarSymbol(vd, vd->space == AS::Shared);
          if (!vd->initList.empty()) {
            std::string base = "%rd" + std::to_string(nrd++);
            emit("mov.u64 " + base + ", " + vd->memSym + ";");
            Type* et = vd->type->base;
            for (size_t i = 0; i < vd->initList.size() && i < (size_t)vd->type->len; i++) {
              int off = (int)i * et->size;
              std::string ea = "%rd" + std::to_string(nrd++);
              emit("add.u64 " + ea + ", " + base + ", " + std::to_string(off) + ";");
              Val ev = genValue(vd->initList[i]);
              store({ea, vd->space, et}, ev);
            }
          }
          continue;
        }
        if (v->type->k == Ty::Struct) {
          VarDecl* vd = v;
          assignVarSymbol(vd, vd->space == AS::Shared);
          if (!vd->initList.empty()) {
            std::string base = "%rd" + std::to_string(nrd++);
            emit("mov.u64 " + base + ", " + vd->memSym + ";");
            const auto& fields = vd->type->si->fields;
            for (size_t i = 0; i < vd->initList.size() && i < fields.size(); i++) {
              std::string ea = base;
              if (fields[i].offset) {
                ea = "%rd" + std::to_string(nrd++);
                emit("add.u64 " + ea + ", " + base + ", " + std::to_string(fields[i].offset) + ";");
              }
              Val ev = genValue(vd->initList[i]);
              store({ea, vd->space, fields[i].type}, ev);
            }
          }
          continue;
        }
        if (v->inMemory) {
          assignVarSymbol(v, v->space == AS::Shared);
          if (v->init) {
            Addr a = genAddr(([&]() {
              auto* x = new Expr(); x->k = EK::Var; x->var = v; x->type = v->type; x->line = v->line; return x;
            })());
            Val iv = genValue(v->init);
            store(a, iv);
          }
        } else {
          // register-allocated local
          {
            Val r = newReg(v->type);
            v->reg = r.r;
            if (v->type->k == Ty::Bool) emit("mov.pred " + r.r + ", 0;");
            else if (v->type->k == Ty::F32) emit("mov.f32 " + r.r + ", 0f00000000;");
            else if (v->type->k == Ty::F64) emit("mov.f64 " + r.r + ", 0d0000000000000000;");
            else if (v->type->k == Ty::F16) emit("mov.b16 " + r.r + ", 0x0000;");
            else if (v->type->size == 8) emit("mov.b64 " + r.r + ", 0;");
            else emit("mov.b32 " + r.r + ", 0;");
            if (v->init) {
              Val iv = genValue(v->init);
              bindVar(v, iv);
            }
          }
        }
      }
      break;
    }
    case SK::If: {
      std::string lElse = label(), lEnd = label();
      Val p = genCond(s->e);
      emit("@" + std::string("!") + p.r + " bra " + lElse + ";");
      genStmt(s->s1);
      if (s->s2) {
        emit("bra " + lEnd + ";");
        body += lElse + ":\n";
        genStmt(s->s2);
        body += lEnd + ":\n";
      } else {
        body += lElse + ":\n";
      }
      break;
    }
    case SK::For: {
      genStmt(s->s1);
      std::string lCond = label("L"), lCont = label("L"), lEnd = label("L");
      body += lCond + ":\n";
      if (s->e) {
        Val p = genCond(s->e);
        emit("@" + std::string("!") + p.r + " bra " + lEnd + ";");
      }
      breaks.push_back({"", 0});
      continues.push_back({"", 0});
      breaks.back().first = lEnd;
      continues.back().first = lCont;
      genStmt(s->s2);
      body += lCont + ":\n";
      if (s->e2) genValue(s->e2);
      emit("bra " + lCond + ";");
      body += lEnd + ":\n";
      breaks.pop_back(); continues.pop_back();
      break;
    }
    case SK::While: {
      std::string lCond = label("L"), lEnd = label("L");
      body += lCond + ":\n";
      Val p = genCond(s->e);
      emit("@" + std::string("!") + p.r + " bra " + lEnd + ";");
      breaks.push_back({lEnd, 0});
      continues.push_back({lCond, 0});
      genStmt(s->s1);
      emit("bra " + lCond + ";");
      body += lEnd + ":\n";
      breaks.pop_back(); continues.pop_back();
      break;
    }
    case SK::Do: {
      std::string lBody = label("L"), lCont = label("L"), lEnd = label("L");
      body += lBody + ":\n";
      breaks.push_back({lEnd, 0});
      continues.push_back({lCont, 0});
      genStmt(s->s1);
      body += lCont + ":\n";
      Val p = genCond(s->e);
      emit("@" + p.r + " bra " + lBody + ";");
      body += lEnd + ":\n";
      breaks.pop_back(); continues.pop_back();
      break;
    }
    case SK::Return: {
      if (fn->ret->k == Ty::Void) { emit("ret;"); break; }
      Val v = genValue(s->e);
      v = coerce(v, fn->ret);
      if (fn->isKernel) { emit("ret;"); break; }
      emit("st.param." + ptxType(fn->ret) + " [__retval], " + v.r + ";");
      emit("ret;");
      break;
    }
    case SK::Break:
      if (breaks.empty()) fail("break outside loop", s->line);
      emit("bra " + breaks.back().first + ";");
      break;
    case SK::Continue:
      if (continues.empty()) fail("continue outside loop", s->line);
      emit("bra " + continues.back().first + ";");
      break;
  }
}

void FnGen::buildFunction() {
  prepareVars();
  bool kernel = fn->isKernel;
  std::string sig;
  std::string retParam;
  if (!kernel && fn->ret->k != Ty::Void) retParam = "(.param ." + ptxType(fn->ret) + " __retval) ";
  sig = kernel ? ".visible .entry " + fn->name + "(" : ".func " + retParam + fn->name + "(";
  std::string plist;
  for (size_t i = 0; i < fn->params.size(); i++) {
    VarDecl* p = fn->params[i];
    if (p->type->k == Ty::Struct || p->type->k == Ty::Array)
      fail("aggregate kernel/device function parameters are not supported", p->line);
    std::string ty = p->type->k == Ty::Bool ? "b8" : ptxType(p->type);
    if (i) plist += ",\n    ";
    plist += ".param ." + ty + " p" + std::to_string(i);
  }
  sig += plist + ")\n{\n";

  // prologue
  for (size_t i = 0; i < fn->params.size(); i++) {
    VarDecl* p = fn->params[i];
    Val r = newReg(p->type);
    std::string ty = p->type->k == Ty::Bool ? "b8" : ptxType(p->type);
    if (p->type->k == Ty::F16) ty = "b16";
    emit("ld.param." + ty + " " + r.r + ", [p" + std::to_string(i) + "];");
    if (p->type->k == Ty::Bool) {
      Val pr = newReg(p->type);
      emit("setp.ne.u8 " + pr.r + ", " + r.r + ", 0;");
      r = pr;
    }
    if (p->type->k == Ty::Ptr) {
      r.space = kernel ? AS::Global : AS::Generic;
      p->space = r.space;
      if (kernel) emit("cvta.to.global.u64 " + r.r + ", " + r.r + ";");
    }
    p->reg = r.r;
    p->isRegister = true;
  }
  genStmt(fn->body);
  if (fn->ret->k == Ty::Void) emit("ret;");
  else if (!kernel) { emit("ret;"); }
  else emit("ret;");

  declareRegs();
  std::string out;
  out += sig;
  out += paramDecl;
  out += localDecl;
  out += sharedDecl;
  out += body;
  out += "}\n\n";
  fn->localBytes = localBytes;

  body = out;  // reuse for retrieval
  if (kernel) {
    KernelMeta km;
    km.name = fn->name;
    km.dynamicShared = dynShared;
    km.staticShared = staticShared;
    for (auto* p : fn->params) {
      ParamMeta pm;
      pm.name = p->name;
      pm.type = ty::typeStr(p->type);
      pm.size = p->type->size;
      pm.isPtr = p->type->k == Ty::Ptr;
      pm.space = p->space;
      km.params.push_back(pm);
    }
    cg.kernelMetas().push_back(km);
  }
}

// ======================= module ==========================================
CodeGen::CodeGen(Program& p, CGOptions o) : prog(p), opts(o) {}

static std::string globalElemType(const Type* t) {
  switch (t->k) {
    case Ty::I8: return "s8";
    case Ty::U8: case Ty::Bool: return "u8";
    case Ty::I16: return "s16";
    case Ty::U16: return "u16";
    case Ty::I32: return "s32";
    case Ty::U32: return "u32";
    case Ty::I64: return "s64";
    case Ty::U64: case Ty::Ptr: return "u64";
    case Ty::F16: return "f16";
    case Ty::F32: return "f32";
    case Ty::F64: return "f64";
    default: return "b8";
  }
}

static std::string immFor(Expr* e, const Type* t) {
  double dv = 0; bool isF = false;
  constValue(e, &dv, &isF);
  if (t->k == Ty::F32) return f32Imm((float)dv);
  if (t->k == Ty::F64) return f64Imm(dv);
  if (t->k == Ty::F16) return f16Imm((float)dv);
  return std::to_string((long long)dv);
}

void CodeGen::generate() {
  std::string out;
  out += "//\n// Generated by VP MODA (CUDA-compatible compiler)\n// target: sm_" +
         std::to_string(opts.arch) + "\n//\n";
  out += ".version 8.0\n.target sm_" + std::to_string(opts.arch) + "\n.address_size 64\n\n";
  out += ".extern .shared .align 16 .b8 __dyn_smem[];\n";

  // globals
  for (VarDecl* v : prog.globals) {
    std::string sec = v->sc == SC::Constant ? ".const" : ".global";
    if (v->type->k == Ty::Array) {
      Type* et = v->type->base;
      int64_t n = v->type->len;
      out += sec + " .align " + std::to_string(v->type->align) + " ." + globalElemType(et) + " " +
             v->name + "[" + std::to_string(n) + "]";
      if (!v->initList.empty()) {
        out += " = {";
        for (int64_t i = 0; i < n; i++) {
          if (i) out += ", ";
          if (i < (int64_t)v->initList.size()) out += immFor(v->initList[i], et);
          else out += et->k == Ty::F32 ? "0f00000000" : (et->k == Ty::F64 ? "0d0000000000000000" : "0");
        }
        out += "}";
      }
      out += ";\n";
    } else {
      out += sec + " .align " + std::to_string(v->type->align) + " ." + globalElemType(v->type) + " " + v->name;
      if (v->init) out += " = " + immFor(v->init, v->type);
      out += ";\n";
    }
  }
  out += "\n";
  out += moduleStrings;

  // order device functions before kernels, DFS on calls
  std::map<std::string, FuncDecl*> fmap;
  for (auto* f : prog.funcs) fmap[f->name] = f;
  std::vector<FuncDecl*> ordered;
  std::set<std::string> visiting, done;
  std::function<void(FuncDecl*)> visit = [&](FuncDecl* f) {
    if (!f || done.count(f->name) || visiting.count(f->name)) return;
    visiting.insert(f->name);
    std::function<void(Expr*)> walkE = [&](Expr* e) {
      if (!e) return;
      if (e->k == EK::Call && e->fn) visit(e->fn);
      walkE(e->a); walkE(e->b); walkE(e->c);
      for (auto* x : e->args) walkE(x);
    };
    std::function<void(Stmt*)> walkS = [&](Stmt* s) {
      if (!s) return;
      walkE(s->e); walkE(s->e2); walkE(s->e3);
      for (auto* v : s->decls) walkE(v->init);
      for (auto* b : s->body) walkS(b);
      walkS(s->s1); walkS(s->s2);
    };
    walkS(f->body);
    visiting.erase(f->name);
    done.insert(f->name);
    ordered.push_back(f);
  };
  for (auto* f : prog.funcs) if (!f->isKernel) visit(f);
  for (auto* f : prog.funcs) if (f->isKernel) visit(f);

  for (auto* f : ordered) {
    if (!f->body) continue;
    FnGen g(*this, f);
    g.inKernel = f->isKernel;
    g.buildFunction();
    out += g.body;
  }
  (void)fmap;
  ptx = out;
  // attach module text to each kernel meta
  for (auto& k : kernels) k.ptx = out;
}

