#include "parser.h"
#include <cstring>

static bool inList(const std::string& s, std::initializer_list<const char*> l) {
  for (auto p : l) if (s == p) return true;
  return false;
}

static int precOf(const std::string& op) {
  if (op == "||") return 4;
  if (op == "&&") return 5;
  if (op == "|") return 6;
  if (op == "^") return 7;
  if (op == "&") return 8;
  if (op == "==" || op == "!=") return 9;
  if (op == "<" || op == ">" || op == "<=" || op == ">=") return 10;
  if (op == "<<" || op == ">>") return 11;
  if (op == "+" || op == "-") return 12;
  if (op == "*" || op == "/" || op == "%") return 13;
  return 0;
}

Expr* Parser::makeInt(long long v, Type* t) {
  auto* e = new Expr();
  e->k = EK::Int; e->ival = v; e->line = peek().line;
  if (!t) {
    if (v >= 0 && v <= 2147483647LL) t = ty::basic(Ty::I32);
    else if (v >= 0 && v <= 4294967295LL) t = ty::basic(Ty::U32);
    else t = ty::basic(Ty::I64);
  }
  e->type = t;
  return e;
}

Expr* Parser::makeUnary(const std::string& op, Expr* a) {
  auto* e = new Expr();
  e->k = (op == "++" || op == "--") ? EK::Unary : EK::Unary;
  e->s = op; e->a = a; e->line = a->line;
  if (op == "!") e->type = ty::basic(Ty::Bool);
  else if (op == "&") e->type = ty::ptr(a->type, a->type->space);
  else if (op == "*") {
    if (a->type->k != Ty::Ptr) fail("dereference of non-pointer", e->line);
    e->type = a->type->base;
  } else if (op == "+" || op == "-" || op == "~") {
    Type* t = a->type;
    if (t->k == Ty::Bool || t->k == Ty::I8 || t->k == Ty::U8 || t->k == Ty::I16 || t->k == Ty::U16)
      t = ty::basic(Ty::I32);
    if (op == "~" && isFloat(t)) fail("bitwise not on float", e->line);
    e->type = t;
  } else if (op == "++" || op == "--") e->type = a->type;
  else fail("bad unary operator " + op, e->line);
  return e;
}

Type* Parser::usualArith(Type* a, Type* b) {
  if (a->k == Ty::F64 || b->k == Ty::F64) return ty::basic(Ty::F64);
  if (a->k == Ty::F32 || b->k == Ty::F32 || a->k == Ty::F16 || b->k == Ty::F16)
    return ty::basic(Ty::F32);
  if (a->k == Ty::Ptr || b->k == Ty::Ptr) return a->k == Ty::Ptr ? a : b;
  int ra = ty::intRank(a), rb = ty::intRank(b);
  bool ua = (a->k == Ty::U8 || a->k == Ty::U16 || a->k == Ty::U32 || a->k == Ty::U64);
  bool ub = (b->k == Ty::U8 || b->k == Ty::U16 || b->k == Ty::U32 || b->k == Ty::U64);
  int r = std::max(ra, rb);
  if (r < 3) r = 3;
  bool u = (r == ra && ua) || (r == rb && ub);
  if (ra == rb) u = ua || ub;
  if (r == 3) return ty::basic(u ? Ty::U32 : Ty::I32);
  return ty::basic(u ? Ty::U64 : Ty::I64);
}

Expr* Parser::implicitCast(Expr* e, Type* t) {
  if (!t) return e;
  if (ty::eq(e->type, t)) return e;
  auto* c = new Expr();
  c->k = EK::Cast; c->a = e; c->type = t; c->castTy = t; c->line = e->line;
  return c;
}

Expr* Parser::makeBin(const std::string& op, Expr* a, Expr* b) {
  auto* e = new Expr();
  e->k = EK::Binary; e->s = op; e->a = a; e->b = b; e->line = a->line;
  if (op == "&&" || op == "||" || op == "==" || op == "!=" || op == "<" || op == ">" ||
      op == "<=" || op == ">=") {
    e->type = ty::basic(Ty::Bool);
    if (a->type->k == Ty::Ptr || b->type->k == Ty::Ptr) {
      if (a->type->k != Ty::Ptr) a = implicitCast(a, ty::basic(Ty::U64));
      if (b->type->k != Ty::Ptr) b = implicitCast(b, ty::basic(Ty::U64));
      e->a = a; e->b = b;
    } else {
      Type* t = usualArith(a->type, b->type);
      e->a = implicitCast(a, t); e->b = implicitCast(b, t);
    }
    return e;
  }
  if (op == "+" || op == "-") {
    if (a->type->k == Ty::Ptr && isInt(b->type)) {
      e->type = a->type;
      e->b = implicitCast(b, ty::basic(Ty::I64));
      return e;
    }
    if (b->type->k == Ty::Ptr && isInt(a->type)) {
      e->type = b->type;
      e->a = implicitCast(a, ty::basic(Ty::I64));
      return e;
    }
    if (op == "-" && a->type->k == Ty::Ptr && b->type->k == Ty::Ptr) {
      e->type = ty::basic(Ty::I64);
      return e;
    }
  }
  if (op == "%" || op == "&" || op == "|" || op == "^" || op == "<<" || op == ">>") {
    Type* t = usualArith(a->type, b->type);
    if (isFloat(t)) t = ty::basic(Ty::I32);
    if (t->k == Ty::Bool) t = ty::basic(Ty::I32);
    e->type = t;
    if (op == "<<" || op == ">>") {
      e->a = implicitCast(a, t);
      e->b = implicitCast(b, ty::basic(Ty::I32));
    } else {
      e->a = implicitCast(a, t); e->b = implicitCast(b, t);
    }
    return e;
  }
  Type* t = usualArith(a->type, b->type);
  e->type = t;
  e->a = implicitCast(a, t);
  e->b = implicitCast(b, t);
  return e;
}

Expr* Parser::parseComma() {
  Expr* e = parseAssign();
  while (at(",")) {
    next();
    Expr* r = parseAssign();
    auto* c = new Expr();
    c->k = EK::Comma; c->a = e; c->b = r; c->type = r->type; c->line = e->line;
    e = c;
  }
  return e;
}

Expr* Parser::parseAssign() {
  Expr* lhs = parseCond();
  static const char* ops[] = {"=", "+=", "-=", "*=", "/=", "%=", "<<=", ">>=", "&=", "|=", "^="};
  for (const char* opc : ops) {
    std::string op = opc;
    if (at(op.c_str())) {
      int line = peek().line;
      next();
      Expr* rhs = parseAssign();
      auto* e = new Expr();
      e->k = EK::Assign; e->s = op; e->a = lhs; e->b = rhs; e->line = line;
      if (lhs->type->k == Ty::Array) fail("cannot assign to array", line);
      if (op == "=") e->b = implicitCast(rhs, lhs->type);
      e->type = lhs->type;
      return e;
    }
  }
  return lhs;
}

Expr* Parser::parseCond() {
  Expr* c = parseBinary(4);
  if (at("?")) {
    next();
    Expr* a = parseComma();
    expect(":");
    Expr* b = parseCond();
    auto* e = new Expr();
    e->k = EK::Cond; e->a = c; e->b = a; e->c = b; e->line = c->line;
    Type* t = usualArith(a->type, b->type);
    if (c->type->k != Ty::Bool && !isInt(c->type)) c = implicitCast(c, ty::basic(Ty::Bool));
    if (ty::eq(a->type, b->type)) t = a->type;
    e->type = t;
    e->b = implicitCast(a, t); e->c = implicitCast(b, t);
    e->a = c;
    return e;
  }
  return c;
}

Expr* Parser::parseBinary(int minPrec) {
  Expr* lhs = parseUnary();
  while (true) {
    const Token& t = peek();
    if (t.k != Token::Punct) break;
    int p = precOf(t.s);
    if (p < minPrec || p == 0) break;
    std::string op = next().s;
    Expr* rhs = parseBinary(p + 1);
    lhs = makeBin(op, lhs, rhs);
  }
  return lhs;
}

Expr* Parser::parseUnary() {
  const Token& t = peek();
  if (t.k == Token::Punct) {
    if (t.s == "++" || t.s == "--") {
      next();
      Expr* a = parseUnary();
      return makeUnary(t.s == "++" ? "++" : "--", a);
    }
    if (t.s == "+" || t.s == "-" || t.s == "!" || t.s == "~" || t.s == "*" || t.s == "&") {
      next();
      Expr* a = parseUnary();
      return makeUnary(t.s, a);
    }
    if (t.s == "(") {
      // Cast if the parenthesized content starts with a type.
      size_t save = pos;
      next();
      if (isTypeStart(peek(), true)) {
        try {
          Type* ty = parseTypeName();
          if (at(")")) {
            next();
            Expr* a = parseUnary();
            auto* e = new Expr();
            e->k = EK::Cast; e->a = a; e->type = ty; e->castTy = ty; e->line = t.line;
            return e;
          }
        } catch (CompileError&) {
          // fall through to reparse as expression
        }
        pos = save;
      } else {
        pos = save;
      }
    }
  }
  if (isId("sizeof")) {
    int line = next().line;
    Type* ty = nullptr;
    if (at("(")) {
      size_t save = pos;
      next();
      if (isTypeStart(peek(), true)) {
        try { ty = parseTypeName(); if (!at(")")) { ty = nullptr; } } catch (CompileError&) { ty = nullptr; }
        if (!ty) pos = save;
        else next();  // ')'
      } else pos = save;
    }
    Expr* a = nullptr;
    if (!ty) {
      if (accept("(")) {
        a = parseComma();
        expect(")");
      } else {
        a = parseUnary();
      }
      ty = a->type;
    }
    auto* e = new Expr();
    e->k = EK::Sizeof; e->castTy = ty; e->type = ty::basic(Ty::U64); e->line = line;
    e->a = a;
    return e;
  }
  return parsePostfix();
}

Expr* Parser::parsePostfix() {
  Expr* e = parsePrimary();
  while (true) {
    if (at("[")) {
      int line = next().line;
      Expr* idx = parseComma();
      expect("]");
      auto* n = new Expr();
      n->k = EK::Index; n->a = e; n->b = idx; n->line = line;
      Type* t = e->type;
      if (t->k == Ty::Array) n->type = t->base;
      else if (t->k == Ty::Ptr) n->type = t->base;
      else fail("subscript on non-array", line);
      if (!isInt(idx->type)) n->b = implicitCast(idx, ty::basic(Ty::I64));
      e = n;
    } else if (at(".") || at("->")) {
      bool arrow = at("->");
      int line = next().line;
      if (arrow) e = makeUnary("*", e);
      std::string field = peek().s;
      if (peek().k != Token::Id) fail("expected member name", line);
      next();
      auto* m = new Expr();
      m->k = EK::Member; m->a = e; m->s = field; m->line = line;
      if (e->type->k != Ty::Struct) fail("member access on non-struct", line);
      FieldInfo* fi = nullptr;
      for (auto& f : e->type->si->fields) if (f.name == field) { fi = &f; break; }
      if (!fi) fail("no member '" + field + "' in " + e->type->si->name, line);
      m->field = fi; m->type = fi->type;
      e = m;
    } else if (at("(")) {
      int line = next().line;
      auto* c = new Expr();
      c->k = EK::Call; c->s = e->k == EK::Var ? e->s : "";
      c->a = e; c->line = line;
      if (at(")")) { next(); }
      else {
        do {
          c->args.push_back(parseAssign());
        } while (accept(","));
        expect(")");
      }
      FuncDecl* fn = nullptr;
      if (e->k == EK::Var) {
        auto it = prog.funcMap.find(e->s);
        if (it != prog.funcMap.end()) fn = it->second;
      }
      c->fn = fn;
      static const char* builtins[] = {
          "__syncthreads", "__syncthreads_count", "__syncthreads_and", "__syncthreads_or",
          "__syncwarp", "__threadfence", "__threadfence_block", "__threadfence_system",
          "atomicAdd", "atomicSub", "atomicExch", "atomicMin", "atomicMax", "atomicInc",
          "atomicDec", "atomicCAS", "atomicAnd", "atomicOr", "atomicXor",
          "__shfl_down_sync", "__shfl_up_sync", "__shfl_xor_sync", "__shfl_sync",
          "__ballot_sync", "__any_sync", "__all_sync", "__activemask", "__popc", "__popcll",
          "__clz", "__clzll", "__ffs", "__ffsll", "__brev", "__ldg", "__ldca", "__ldcg",
          "__float_as_int", "__float_as_uint", "__int_as_float", "__uint_as_float",
          "__double2float_rn", "__float2half_rn", "__half2float", "__double2int_rn",
          "__int2float_rn", "__saturatef", "__fmaf_rn", "__fadd_rn", "__fmul_rn",
          "__fdiv_rn", "__frcp_rn", "__fsqrt_rn", "__expf", "__logf", "__log2f", "__powf",
          "__sinf", "__cosf", "__tanf", "__fdividef", "__exp10f", "__log10f",
          "expf", "exp", "exp2f", "exp2", "logf", "log", "log2f", "log2", "sqrtf", "sqrt",
          "rsqrtf", "powf", "pow", "tanhf", "tanh", "sinf", "cosf", "tanf", "fabsf", "fabs",
          "fmaxf", "fmax", "fminf", "fmin", "fmaf", "fma", "floorf", "floor", "ceilf", "ceil",
          "roundf", "round", "truncf", "trunc", "nearbyintf", "nearbyint", "copysignf",
          "copysign", "fmodf", "fmod", "min", "max", "abs", "clock", "clock64",
          "__match_any_sync", "__match_all_sync", "__reduce_add_sync", "__reduce_max_sync",
          "__reduce_min_sync", "__isnanf", "__isinf", "__printf", "printf",
          "__nanosleep", "__trap", "trap", "__brkpt", "__prof_trigger", "assert",
          "atomicAdd_block", "atomicAdd_system", "__float2half", "__half2float_rn",
          "__shfl_sync", "__syncwarp"};
      bool isB = false;
      for (auto b : builtins) if (c->s == b) { isB = true; break; }
      if (!fn && !isB) fail("unknown function '" + c->s + "'", line);

      if (fn) {
        if (c->args.size() != fn->params.size())
          fail("function '" + c->s + "' expects " + std::to_string(fn->params.size()) +
                   " args, got " + std::to_string(c->args.size()), line);
        for (size_t i = 0; i < c->args.size(); i++) {
          Type* pt = fn->params[i]->type;
          if (isInt(c->args[i]->type) && (pt->k == Ty::F32 || pt->k == Ty::F64))
            c->args[i] = implicitCast(c->args[i], pt);
          else if (isFloat(c->args[i]->type) && isInt(pt))
            c->args[i] = implicitCast(c->args[i], pt);
        }
        c->type = fn->ret;
      } else {
        // Builtin return type resolution.
        Type* t = ty::basic(Ty::Void);
        auto argT = [&](size_t i) -> Type* { return i < c->args.size() ? c->args[i]->type : ty::basic(Ty::I32); };
        if (inList(c->s, {"__syncthreads", "__syncthreads_count", "__syncthreads_and",
                          "__syncthreads_or", "__syncwarp", "__threadfence",
                          "__threadfence_block", "__threadfence_system", "__nanosleep",
                          "__trap", "trap", "__brkpt", "__prof_trigger", "assert", "__printf"}))
          t = ty::basic(Ty::Void);
        else if (inList(c->s, {"atomicAdd", "atomicSub", "atomicExch", "atomicMin", "atomicMax",
                               "atomicInc", "atomicDec", "atomicCAS", "atomicAnd", "atomicOr",
                               "atomicXor", "atomicAdd_block", "atomicAdd_system"})) {
          if (c->args.size() >= 1) {
            Type* p = c->args[0]->type;
            if (p->k == Ty::Ptr) t = p->base;
            else t = ty::basic(Ty::I32);
            if (c->s == "atomicCAS" && c->args.size() >= 3) t = c->args[1]->type;
          }
        } else if (c->s == "__ballot_sync" || c->s == "__match_any_sync" || c->s == "__activemask" ||
                   c->s == "__reduce_add_sync" || c->s == "__reduce_max_sync" ||
                   c->s == "__reduce_min_sync" || c->s == "__brev" || c->s == "__float_as_uint" ||
                   c->s == "__uint_as_float")
          t = (c->s == "__uint_as_float") ? ty::basic(Ty::F32) : ty::basic(Ty::U32);
        else if (c->s == "__float_as_int" || c->s == "__int_as_float")
          t = (c->s == "__int_as_float") ? ty::basic(Ty::F32) : ty::basic(Ty::I32);
        else if (c->s == "__popc" || c->s == "__clz" || c->s == "__ffs" || c->s == "__isnanf" ||
                 c->s == "__isinf" || c->s == "printf" || c->s == "__printf" || c->s == "clock")
          t = ty::basic(Ty::I32);
        else if (c->s == "__popcll" || c->s == "__clzll" || c->s == "__ffsll" || c->s == "clock64" ||
                 c->s == "__double2int_rn")
          t = (c->s == "__double2int_rn") ? ty::basic(Ty::I32) : ty::basic(Ty::U64);
        else if (c->s == "__double2float_rn" || c->s == "__int2float_rn")
          t = ty::basic(Ty::F32);
        else if (c->s == "__float2half_rn" || c->s == "__float2half")
          t = ty::basic(Ty::F16);
        else if (c->s == "__half2float" || c->s == "__half2float_rn")
          t = ty::basic(Ty::F32);
        else if (c->s == "__ldg" || c->s == "__ldca" || c->s == "__ldcg")
          t = argT(0)->k == Ty::Ptr ? argT(0)->base : ty::basic(Ty::I32);
        else if (c->s == "__shfl_down_sync" || c->s == "__shfl_up_sync" || c->s == "__shfl_xor_sync" ||
                 c->s == "__shfl_sync")
          t = c->args.size() > 1 ? c->args[1]->type : ty::basic(Ty::I32);
        else if (inList(c->s, {"__saturatef", "__fmaf_rn", "__fadd_rn", "__fmul_rn", "__fdiv_rn",
                               "__frcp_rn", "__fsqrt_rn", "__expf", "__logf", "__log2f", "__powf",
                               "__sinf", "__cosf", "__tanf", "__fdividef", "__exp10f", "__log10f",
                               "expf", "exp2f", "logf", "log2f", "sqrtf", "rsqrtf", "powf", "tanhf",
                               "sinf", "cosf", "tanf", "fabsf", "fmaxf", "fminf", "fmaf", "floorf",
                               "ceilf", "roundf", "truncf", "nearbyintf", "copysignf", "fmodf",
                               "sinhf", "coshf"}))
          t = ty::basic(Ty::F32);
        else if (inList(c->s, {"exp", "exp2", "log", "log2", "sqrt", "pow", "tanh", "sin", "cos",
                               "tan", "fabs", "fmax", "fmin", "fma", "floor", "ceil", "round",
                               "trunc", "nearbyint", "copysign", "fmod", "sinh", "cosh"}))
          t = ty::basic(Ty::F64);
        else if (c->s == "min" || c->s == "max")
          t = usualArith(argT(0)->k == Ty::F16 ? ty::basic(Ty::F32) : argT(0), argT(1));
        else if (c->s == "abs")
          t = isFloat(argT(0)) ? ty::basic(Ty::F32) : ty::basic(Ty::I32);
        else
          t = ty::basic(Ty::I32);
        c->type = t;
      }
      e = c;
    } else if (at("++") || at("--")) {
      std::string op = next().s;
      auto* n = new Expr();
      n->k = EK::Post; n->s = op; n->a = e; n->type = e->type; n->line = e->line;
      e = n;
    } else break;
  }
  return e;
}

Expr* Parser::parsePrimary() {
  const Token& t = peek();
  int line = t.line;
  if (t.k == Token::Int) { next(); return makeInt(t.ival); }
  if (t.k == Token::Float) {
    next();
    auto* e = new Expr();
    e->k = EK::Float; e->fval = t.fval; e->type = ty::basic(Ty::F32); e->line = line;
    const std::string& s = t.s;
    if (!s.empty() && (s.back() == 'f' || s.back() == 'F' || s.back() == 'h' || s.back() == 'H'))
      e->type = (s.back() == 'h' || s.back() == 'H') ? ty::basic(Ty::F16) : ty::basic(Ty::F32);
    else e->type = ty::basic(Ty::F64);
    return e;
  }
  if (t.k == Token::Chr) { next(); return makeInt(t.ival); }
  if (t.k == Token::Str) {
    next();
    std::string s = t.s;
    while (peek().k == Token::Str) s += next().s;
    auto* e = new Expr();
    e->k = EK::Str; e->s = s; e->type = ty::ptr(ty::basic(Ty::I8), AS::Generic); e->line = line;
    return e;
  }
  if (t.k == Token::Id) {
    if (t.s == "true") { next(); return makeInt(1, ty::basic(Ty::Bool)); }
    if (t.s == "false") { next(); return makeInt(0, ty::basic(Ty::Bool)); }
    if (t.s == "nullptr") { next(); return makeInt(0, ty::ptr(ty::basic(Ty::Void), AS::Generic)); }
    if (t.s == "this") fail("'this' is not supported", line);
    next();
    if (auto* c = lookupConst(t.s)) return makeInt(*c);
    if (VarDecl* v = lookupVar(t.s)) {
      auto* e = new Expr();
      e->k = EK::Var; e->var = v; e->s = t.s; e->type = v->type; e->line = line;
      return e;
    }
    if (prog.funcMap.count(t.s) || (peek().k == Token::Punct && peek().s == "(")) {
      auto* e = new Expr();
      e->k = EK::Var; e->s = t.s; e->type = ty::basic(Ty::Void); e->line = line;
      return e;
    }
    fail("unknown identifier '" + t.s + "'", line);
  }
  if (at("(")) {
    next();
    Expr* e = parseComma();
    expect(")");
    return e;
  }
  fail("unexpected token '" + t.s + "'", line);
}
