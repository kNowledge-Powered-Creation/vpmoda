#include "parser.h"

void Parser::parseTopLevel() {
  if (at(";")) { next(); return; }
  if (isId("extern") && peek(1).k == Token::Str && peek(1).s == "C") {
    next();
    if (peek().k == Token::Str) next();
    if (accept("{")) {
      while (!at("}")) {
        if (peek().k == Token::End) err("unterminated extern \"C\" block");
        parseTopLevel();
      }
      expect("}");
      return;
    }
    // extern "C" applied to a single declaration: fall through
  }
  DeclSpec ds = parseDeclSpecs();
  if (!ds.base) err("expected declaration at file scope");
  if (accept(";")) {
    if (ds.isTypedef) err("typedef requires a name");
    return;
  }
  bool first = true;
  while (true) {
    if (!first) expect(",");
    first = false;
    std::string name;
    std::vector<Expr*> dims;
    std::vector<VarDecl*> params;
    bool isFunc = false;
    int declLine = peek().line;
    Type* ty = parseDeclaratorSuffix(ds.base, &name, &dims, &params, &isFunc, AS::Generic);
    if (name.empty()) err("expected declarator name");
    if (isFunc) {
      if (ds.isTypedef) err("function typedef is not supported");
      if (!first || !at(";")) {
        // function declarations terminate the declaration list
      }
      // pointer params: kernel params are global
      if (ds.isKernel) {
        for (auto* p : params) {
          if (p->type->k == Ty::Ptr) p->type = ty::ptr(p->type->base, AS::Global);
          else if (p->type->k == Ty::Array) p->type = ty::ptr(p->type->base, AS::Global);
        }
      } else {
        for (auto* p : params) {
          if (p->type->k == Ty::Ptr) p->type = ty::ptr(p->type->base, AS::Generic);
        }
      }
      int lb = 0;
      if (isId("__launch_bounds__")) {
        next();
        if (accept("(")) { if (peek().k == Token::Int) lb = (int)next().ival; while (!at(")") && peek().k != Token::End) next(); expect(")"); }
      }
      auto* fn = new FuncDecl();
      fn->name = name; fn->ret = ty; fn->params = params;
      fn->isKernel = ds.isKernel; fn->isDevice = ds.isDevice; fn->isHost = ds.isHost;
      fn->isInline = ds.isInline; fn->line = declLine; fn->launchBounds = lb;
      for (size_t i = 0; i < params.size(); i++) params[i]->paramIndex = (int)i;
      if (at(";")) {
        next();
        prog.funcMap[name] = fn;
        return;
      }
      if (!at("{")) err("expected function body");
      if (prog.funcMap.count(name) && prog.funcMap[name]->body) err("redefinition of '" + name + "'");
      prog.funcMap[name] = fn;
      prog.funcs.push_back(fn);
      pushScope();
      for (auto* p : params) {
        if (p->name.empty()) err("function parameter requires a name");
        scopes.back().vars[p->name] = p;
      }
      FuncDecl* save = curFn;
      curFn = fn;
      fn->body = parseBlock();
      curFn = save;
      popScope();
      // optional trailing semicolon
      accept(";");
      return;
    }
    // variable
    auto* v = new VarDecl();
    v->name = name; v->type = ty; v->line = declLine;
    if (ty->k == Ty::Array) v->elemType = ty->base;
    else v->elemType = ty;
    v->isConst = ds.isConst;
    v->sc = ds.sc;
    if (ds.sc == SC::Constant || (ds.isConst && ds.sc == SC::None)) v->sc = SC::Constant;
    if (ds.sc == SC::Device || ds.sc == SC::Managed) v->space = AS::Global;
    else if (v->sc == SC::Constant) v->space = AS::Const;
    else if (ds.isDevice) v->space = AS::Global;
    v->isGlobal = true;
    if (at("=")) {
      next();
      if (at("{")) parseInitializer(ty, &v->initList);
      else v->init = parseAssign();
    }
    if (ds.isTypedef) {
      addTypedef(name, ty);
    } else {
      prog.globals.push_back(v);
      prog.globalMap[name] = v;
    }
    if (!at(",")) break;
  }
  expect(";");
}

Program Parser::parse() {
  while (peek().k != Token::End) parseTopLevel();
  return prog;
}
