// VP MODA parser: CUDA C++ subset -> typed AST.
#pragma once
#include "lexer.h"
#include "ast.h"
#include <map>
#include <set>

class Parser {
 public:
  Parser(std::vector<Token> toks, std::string file);
  Program parse();

  // diagnostics
  [[noreturn]] void err(const std::string& msg) { fail(msg, peek().line); }

 private:
  std::vector<Token> toks;
  size_t pos = 0;
  std::string file;
  Program prog;

  struct Scope {
    std::map<std::string, VarDecl*> vars;
    std::map<std::string, long long> consts;
  };
  std::vector<Scope> scopes;
  std::map<std::string, Type*> typedefs;
  std::map<Ty, Type*> builtinAlias;

  const Token& peek(int off = 0) const {
    size_t i = pos + off;
    if (i >= toks.size()) return toks.back();
    return toks[i];
  }
  Token next() { Token t = peek(); if (pos + 1 < toks.size()) pos++; return t; }
  bool at(Token::Kind k, const char* s) const { return peek().k == k && peek().s == s; }
  bool at(const char* s) const { return peek().s == s; }
  bool accept(const char* s) { if (at(s)) { next(); return true; } return false; }
  void expect(const char* s) { if (!accept(s)) err(std::string("expected '") + s + "' but got '" + peek().s + "'"); }
  bool isId(const char* s) const { return peek().k == Token::Id && peek().s == s; }

  // ---- types ----
  bool isTypeStart(const Token& t, bool allowQual = true) const;
  bool isQualifier(const std::string& s) const;
  struct DeclSpec {
    Type* base = nullptr;
    SC sc = SC::None;
    bool isConst = false;
    bool isTypedef = false;
    bool isKernel = false;
    bool isDevice = false;
    bool isHost = false;
    bool isInline = false;
    bool isExtern = false;
    int align = 0;
  };
  DeclSpec parseDeclSpecs(bool allowStorage = true);
  Type* parseBaseType(DeclSpec& ds);
  Type* parseTypeName();
  Type* parseDeclaratorSuffix(Type* base, std::string* name, std::vector<Expr*>* dims,
                              std::vector<VarDecl*>* params, bool* isFunc, AS ptrSpace);
  Type* buildPointer(Type* base, AS space);

  // ---- expressions ----
  Expr* parseExpr();
  Expr* parseComma();
  Expr* parseAssign();
  Expr* parseCond();
  Expr* parseBinary(int minPrec);
  Expr* parseUnary();
  Expr* parsePostfix();
  Expr* parsePrimary();
  Expr* makeBin(const std::string& op, Expr* a, Expr* b);
  Expr* makeUnary(const std::string& op, Expr* a);
  Expr* makeInt(long long v, Type* t = nullptr);
  Expr* implicitCast(Expr* e, Type* t);
  Type* usualArith(Type* a, Type* b);
  long long evalConst(Expr* e);
  bool isConstExpr(Expr* e);
  Expr* parseInitializer(Type* type, std::vector<Expr*>* list);

  // ---- statements ----
  Stmt* parseStmt();
  Stmt* parseBlock();
  Stmt* parseDeclStmt();
  bool isDeclStart() const;
  VarDecl* parseOneVar(Type* base, SC sc, bool isConst, bool isParam, AS space);

  // ---- decls ----
  void parseTopLevel();
  void parseFunctionRest(DeclSpec& ds, Type* ret, const std::string& name,
                         std::vector<VarDecl*> params, int line);
  void parseStructBody(StructInfo* si);

  // ---- scopes ----
  void pushScope() { scopes.emplace_back(); }
  void popScope() { scopes.pop_back(); }
  void declareVar(VarDecl* v);
  VarDecl* lookupVar(const std::string& n);
  long long* lookupConst(const std::string& n);
  void addTypedef(const std::string& n, Type* t) { typedefs[n] = t; }
  void initBuiltins();

  FuncDecl* curFn = nullptr;
  StructInfo* parseStructDef(const std::string& tag, bool isUnion);
  Type* structTypeForTag(const std::string& tag, bool create);
  std::map<std::string, StructInfo*> structs;
  std::map<std::string, Type*> enumTypes;
};
