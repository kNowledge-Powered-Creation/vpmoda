#include "parser.h"

bool Parser::isDeclStart() const {
  const Token& t = peek();
  if (t.k != Token::Id) return false;
  if (isQualifier(t.s)) return true;
  return isTypeStart(t, false);
}

VarDecl* Parser::parseOneVar(Type* base, SC sc, bool isConst, bool isParam, AS space) {
  std::string name;
  std::vector<Expr*> dims;
  std::vector<VarDecl*> params;
  bool isFn = false;
  Type* t = parseDeclaratorSuffix(base, &name, &dims, &params, &isFn, space);
  auto* v = new VarDecl();
  v->name = name; v->type = t; v->sc = sc; v->isConst = isConst; v->isParam = isParam;
  v->line = peek().line; v->space = space;
  if (t->k == Ty::Array) v->elemType = t->base;
  else v->elemType = t;
  if (name.empty() && !isParam) err("expected variable name");
  return v;
}

Stmt* Parser::parseBlock() {
  int line = peek().line;
  expect("{");
  pushScope();
  auto* s = new Stmt();
  s->k = SK::Block; s->line = line;
  while (!at("}")) {
    if (peek().k == Token::End) err("unterminated block");
    s->body.push_back(parseStmt());
  }
  expect("}");
  popScope();
  return s;
}

Stmt* Parser::parseDeclStmt() {
  int line = peek().line;
  DeclSpec ds = parseDeclSpecs();
  if (!ds.base) err("expected declaration");
  auto* s = new Stmt();
  s->k = SK::Decl; s->line = line;
  if (accept(";")) return s;
  while (true) {
    std::string name;
    std::vector<Expr*> dims;
    std::vector<VarDecl*> params;
    bool isFn = false;
    Type* t = parseDeclaratorSuffix(ds.base, &name, &dims, &params, &isFn, AS::Generic);
    auto* v = new VarDecl();
    v->name = name; v->type = t; v->sc = ds.sc; v->isConst = ds.isConst;
    v->line = peek().line;
    v->space = ds.sc == SC::Shared ? AS::Shared : AS::Local;
    if (t->k == Ty::Array) { v->elemType = t->base; }
    else v->elemType = t;

    if (ds.isExtern && ds.sc == SC::Shared && dims.empty()) {
      v->isExternShared = true;
      v->type = ty::ptr(t, AS::Shared);
      v->elemType = t;
      v->space = AS::Shared;
    } else if (ds.sc == SC::Shared) {
      v->space = AS::Shared;
    }
    if (lookupVar(name) && name.empty() == false) {
      // shadowing is legal; no error
    }
    declareVar(v);
    if (curFn) curFn->locals.push_back(v);
    if (at("=")) {
      next();
      if (at("{")) {
        parseInitializer(t, &v->initList);
      } else {
        v->init = parseAssign();
        if (!ty::eq(v->init->type, t) && (t->k == Ty::F32 || t->k == Ty::F64 || t->k == Ty::F16))
          v->init = implicitCast(v->init, t);
      }
    }
    s->decls.push_back(v);
    if (!accept(",")) break;
  }
  expect(";");
  return s;
}

Expr* Parser::parseInitializer(Type* type, std::vector<Expr*>* list) {
  expect("{");
  if (!at("}")) {
    do {
      if (at("{")) {
        // nested aggregate: flatten recursively
        Type* sub = type->k == Ty::Array ? type->base : type;
        parseInitializer(sub, list);
      } else {
        list->push_back(parseAssign());
      }
    } while (accept(","));
  }
  expect("}");
  return nullptr;
}

Stmt* Parser::parseStmt() {
  const Token& t = peek();
  int line = t.line;
  if (at("{")) return parseBlock();
  if (at(";")) { next(); auto* s = new Stmt(); s->k = SK::Empty; s->line = line; return s; }
  if (t.k == Token::Id) {
    if (t.s == "if") {
      next();
      expect("(");
      Expr* c = parseComma();
      expect(")");
      if (!ty::eq(c->type, ty::basic(Ty::Bool))) c = implicitCast(c, ty::basic(Ty::Bool));
      auto* s = new Stmt();
      s->k = SK::If; s->e = c; s->s1 = parseStmt();
      if (isId("else")) { next(); s->s2 = parseStmt(); }
      s->line = line;
      return s;
    }
    if (t.s == "for") {
      next();
      expect("(");
      pushScope();
      auto* s = new Stmt();
      s->k = SK::For; s->line = line;
      Stmt* init = nullptr;
      if (at(";")) { next(); }
      else if (isDeclStart()) {
        init = parseDeclStmt();
      } else {
        init = new Stmt();
        init->k = SK::Expr; init->e = parseComma(); init->line = line;
        expect(";");
      }
      s->s1 = init;
      if (!at(";")) { s->e = parseComma(); if (!ty::eq(s->e->type, ty::basic(Ty::Bool))) s->e = implicitCast(s->e, ty::basic(Ty::Bool)); }
      expect(";");
      if (!at(")")) s->e2 = parseComma();
      expect(")");
      s->s2 = parseStmt();
      popScope();
      return s;
    }
    if (t.s == "while") {
      next();
      expect("(");
      Expr* c = parseComma();
      expect(")");
      if (!ty::eq(c->type, ty::basic(Ty::Bool))) c = implicitCast(c, ty::basic(Ty::Bool));
      auto* s = new Stmt();
      s->k = SK::While; s->e = c; s->s1 = parseStmt(); s->line = line;
      return s;
    }
    if (t.s == "do") {
      next();
      auto* s = new Stmt();
      s->k = SK::Do; s->s1 = parseStmt(); s->line = line;
      if (!isId("while")) err("expected 'while'");
      next();
      expect("(");
      s->e = parseComma();
      if (!ty::eq(s->e->type, ty::basic(Ty::Bool))) s->e = implicitCast(s->e, ty::basic(Ty::Bool));
      expect(")");
      expect(";");
      return s;
    }
    if (t.s == "return") {
      next();
      auto* s = new Stmt();
      s->k = SK::Return; s->line = line;
      if (!at(";")) s->e = parseAssign();
      expect(";");
      return s;
    }
    if (t.s == "break") {
      next(); expect(";");
      auto* s = new Stmt(); s->k = SK::Break; s->line = line; return s;
    }
    if (t.s == "continue") {
      next(); expect(";");
      auto* s = new Stmt(); s->k = SK::Continue; s->line = line; return s;
    }
    if (t.s == "switch" || t.s == "case" || t.s == "default" || t.s == "goto") {
      fail("'" + t.s + "' is not supported by VP MODA", line);
    }
    if (t.s == "asm" || t.s == "__asm__") {
      fail("inline assembly is not supported by VP MODA", line);
    }
    if (t.s == "typedef") {
      fail("typedef is only allowed at file scope", line);
    }
    if (isDeclStart()) {
      Stmt* s = parseDeclStmt();
      if (s->decls.empty() && !at(";")) {
        // struct definition alone
      }
      return s;
    }
  }
  auto* s = new Stmt();
  s->k = SK::Expr; s->e = parseComma(); s->line = line;
  expect(";");
  return s;
}
