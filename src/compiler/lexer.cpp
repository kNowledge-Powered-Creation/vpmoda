#include "lexer.h"
#include <fstream>
#include <sstream>
#include <set>
#include <cctype>
#include <cstring>

namespace {

std::string readFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) fail("cannot open source file '" + path + "'");
  std::stringstream ss;
  ss << f.rdbuf();
  std::string s = ss.str();
  if (s.size() >= 3 && (unsigned char)s[0] == 0xEF && (unsigned char)s[1] == 0xBB &&
      (unsigned char)s[2] == 0xBF)
    s.erase(0, 3);
  std::string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size(); i++) {
    if (s[i] == '\r') { if (i + 1 < s.size() && s[i + 1] == '\n') continue; out.push_back('\n'); }
    else out.push_back(s[i]);
  }
  return out;
}

bool startsWith(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }

std::string trim(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && isspace((unsigned char)s[a])) a++;
  while (b > a && isspace((unsigned char)s[b - 1])) b--;
  return s.substr(a, b - a);
}

// ---------------------- pp tokenizer --------------------------------------
struct PTok {
  std::string s;
  int kind = 0;  // 0 id, 1 number, 2 string/char, 3 punct
  bool space = false;
};

bool idStart(char c) { return isalpha((unsigned char)c) || c == '_' || c == '$'; }
bool idChar(char c) { return isalnum((unsigned char)c) || c == '_' || c == '$'; }

std::vector<PTok> ppTokenize(const std::string& line) {
  std::vector<PTok> out;
  size_t i = 0, n = line.size();
  bool sp = false;
  static const char* ops[] = {"<<=", ">>=", "...", "->", "++", "--", "<<", ">>", "<=",
                              ">=", "==", "!=", "&&", "||", "+=", "-=", "*=", "/=",
                              "%=", "&=", "|=", "^=", "##", "::"};
  while (i < n) {
    char c = line[i];
    if (isspace((unsigned char)c)) { i++; sp = true; continue; }
    PTok t; t.space = sp; sp = false;
    if (idStart(c)) {
      size_t j = i;
      while (j < n && idChar(line[j])) j++;
      t.s = line.substr(i, j - i); t.kind = 0; i = j;
    } else if (isdigit((unsigned char)c) || (c == '.' && i + 1 < n && isdigit((unsigned char)line[i + 1]))) {
      size_t j = i;
      if (c == '0' && i + 1 < n && (line[i + 1] == 'x' || line[i + 1] == 'X')) {
        j = i + 2;
        while (j < n && (isxdigit((unsigned char)line[j]) || line[j] == '.' ||
                         line[j] == 'p' || line[j] == 'P' || line[j] == '-' || line[j] == '+')) {
          if ((line[j] == 'p' || line[j] == 'P') && j + 1 < n && (line[j+1] == '+' || line[j+1] == '-')) j++;
          j++;
        }
      } else {
        while (j < n && (isalnum((unsigned char)line[j]) || line[j] == '.' ||
                         line[j] == '\'' || line[j] == '_' ||
                         ((line[j] == '+' || line[j] == '-') && j > i &&
                          (line[j-1] == 'e' || line[j-1] == 'E'))))
          j++;
      }
      t.s = line.substr(i, j - i); t.kind = 1; i = j;
    } else if (c == '"' || c == '\'') {
      char q = c; size_t j = i + 1;
      while (j < n) {
        if (line[j] == '\\' && j + 1 < n) { j += 2; continue; }
        if (line[j] == q) { j++; break; }
        j++;
      }
      t.s = line.substr(i, j - i); t.kind = 2; i = j;
    } else {
      t.kind = 3; t.s = std::string(1, c);
      for (const char* op : ops) {
        size_t l = strlen(op);
        if (line.compare(i, l, op) == 0) { t.s = op; i += l; goto pushed; }
      }
      i++;
    }
  pushed:
    out.push_back(t);
  }
  return out;
}

std::string joinTokens(const std::vector<PTok>& v) {
  std::string s;
  for (size_t i = 0; i < v.size(); i++) {
    if (i && v[i].space) s += ' ';
    s += v[i].s;
  }
  return s;
}

// ---------------------- macro machinery -----------------------------------
struct Macro {
  bool fn = false;
  std::vector<std::string> params;
  bool variadic = false;
  std::vector<PTok> body;
};

struct PP {
  std::map<std::string, Macro> macros;
  std::vector<std::string> incDirs;
  int arch = 89;
  std::set<std::string> includeOnce;
  std::set<std::string> includedSet;
  int depth = 0;

  bool isDefined(const std::string& n) { return macros.count(n) != 0; }

  std::string replaceAll(std::string s, const std::string& from, const std::string& to) {
    size_t p = 0;
    while ((p = s.find(from, p)) != std::string::npos) {
      s.replace(p, from.size(), to);
      p += to.size();
    }
    return s;
  }

  // Expand tokens; disabled prevents infinite recursion of one macro.
  std::vector<PTok> expand(std::vector<PTok> in, std::set<std::string> disabled, int depth = 0) {
    if (depth > 64) fail("macro expansion too deep");
    std::vector<PTok> out;
    for (size_t i = 0; i < in.size(); i++) {
      PTok t = in[i];
      auto it = macros.find(t.s);
      if (t.kind != 0 || it == macros.end() || disabled.count(t.s)) { out.push_back(t); continue; }
      Macro& m = it->second;
      if (!m.fn) {
        std::set<std::string> d2 = disabled; d2.insert(t.s);
        auto rep = expand(m.body, d2, depth + 1);
        if (!rep.empty()) rep[0].space = t.space;
        out.insert(out.end(), rep.begin(), rep.end());
        continue;
      }
      // function-like: need '('
      size_t j = i + 1;
      while (j < in.size() && in[j].kind == 3 && in[j].s == "(") break;
      if (j >= in.size() || in[j].s != "(") { out.push_back(t); continue; }
      // parse args
      std::vector<std::vector<PTok>> args; std::vector<PTok> cur;
      int paren = 0; bool closed = false; size_t k = j + 1;
      for (; k < in.size(); k++) {
        const std::string& s = in[k].s;
        if (in[k].kind == 3 && (s == "(" || s == "[" || s == "{")) { paren++; cur.push_back(in[k]); }
        else if (in[k].kind == 3 && (s == ")" || s == "]" || s == "}")) {
          if (s == ")" && paren == 0) { closed = true; break; }
          paren--; cur.push_back(in[k]);
        } else if (in[k].kind == 3 && s == "," && paren == 0) { args.push_back(cur); cur.clear(); }
        else cur.push_back(in[k]);
      }
      if (!closed) fail("unterminated macro invocation of '" + t.s + "'");
      if (!(args.empty() && cur.empty()) || !m.params.empty()) args.push_back(cur);
      std::vector<PTok> rep;
      for (auto& b : m.body) {
        bool matched = false;
        if (b.kind == 0) {
          for (size_t pi = 0; pi < m.params.size(); pi++) {
            if (b.s == m.params[pi]) {
              if (pi < args.size()) {
                auto& a = args[pi];
                for (auto x : a) rep.push_back(x);
              }
              matched = true; break;
            }
          }
          if (matched) continue;
        }
        rep.push_back(b);
      }
      std::set<std::string> d2 = disabled; d2.insert(t.s);
      auto rep2 = expand(rep, d2, depth + 1);
      if (!rep2.empty()) rep2[0].space = t.space;
      out.insert(out.end(), rep2.begin(), rep2.end());
      i = k;
    }
    return out;
  }

  // `defined X` / `defined(X)` substitution for #if.
  std::vector<PTok> substDefined(std::vector<PTok> v) {
    std::vector<PTok> out;
    for (size_t i = 0; i < v.size(); i++) {
      if (v[i].kind == 0 && v[i].s == "defined") {
        std::string name;
        if (i + 1 < v.size() && v[i+1].s == "(") {
          if (i + 3 < v.size()) { name = v[i+2].s; i += 3; }
          else fail("bad defined()");
        } else if (i + 1 < v.size()) { name = v[i+1].s; i += 1; }
        PTok t; t.kind = 1; t.s = isDefined(name) ? "1" : "0";
        out.push_back(t);
      } else out.push_back(v[i]);
    }
    return out;
  }

  long long evalConst(const std::string& expr, int line) {
    std::string s = expr;
    // expand identifiers (macros) then parse
    auto toks = ppTokenize(s);
    toks = substDefined(toks);
    toks = expand(toks, {});
    // convert remaining identifiers to 0
    for (auto& t : toks) if (t.kind == 0) { t.kind = 1; t.s = "0"; }
    struct Ev {
      std::vector<PTok>& v; size_t i = 0; int line;
      long long parse() { long long r = parseOr(); if (i != v.size()) fail("bad #if expression", line); return r; }
      long long parseOr() { long long a = parseAnd(); while (i < v.size() && v[i].s == "||") { i++; long long b = parseAnd(); a = (a || b); } return a; }
      long long parseAnd() { long long a = parseBit(); while (i < v.size() && v[i].s == "&&") { i++; long long b = parseBit(); a = (a && b); } return a; }
      long long parseBit() {
        long long a = parseEq();
        while (i < v.size() && (v[i].s == "|" || v[i].s == "^" || v[i].s == "&")) {
          std::string op = v[i].s; i++;
          long long b = parseEq();
          if (op == "|") a |= b; else if (op == "^") a ^= b; else a &= b;
        }
        return a;
      }
      long long parseEq() {
        long long a = parseRel();
        while (i < v.size() && (v[i].s == "==" || v[i].s == "!=")) {
          std::string op = v[i].s; i++;
          long long b = parseRel();
          a = (op == "==") ? (a == b) : (a != b);
        }
        return a;
      }
      long long parseRel() {
        long long a = parseShift();
        while (i < v.size() && (v[i].s == "<" || v[i].s == ">" || v[i].s == "<=" || v[i].s == ">=")) {
          std::string op = v[i].s; i++;
          long long b = parseShift();
          if (op == "<") a = a < b; else if (op == ">") a = a > b;
          else if (op == "<=") a = a <= b; else a = a >= b;
        }
        return a;
      }
      long long parseShift() {
        long long a = parseAdd();
        while (i < v.size() && (v[i].s == "<<" || v[i].s == ">>")) {
          std::string op = v[i].s; i++;
          long long b = parseAdd();
          a = op == "<<" ? (a << b) : (a >> b);
        }
        return a;
      }
      long long parseAdd() {
        long long a = parseMul();
        while (i < v.size() && (v[i].s == "+" || v[i].s == "-")) {
          std::string op = v[i].s; i++;
          long long b = parseMul();
          a = op == "+" ? a + b : a - b;
        }
        return a;
      }
      long long parseMul() {
        long long a = parseUnary();
        while (i < v.size() && (v[i].s == "*" || v[i].s == "/" || v[i].s == "%")) {
          std::string op = v[i].s; i++;
          long long b = parseUnary();
          if (op == "*") a *= b; else if (op == "/") a = b ? a / b : 0; else a = b ? a % b : 0;
        }
        return a;
      }
      long long parseUnary() {
        if (i < v.size() && (v[i].s == "!" || v[i].s == "-" || v[i].s == "+" || v[i].s == "~")) {
          std::string op = v[i].s; i++;
          long long a = parseUnary();
          if (op == "!") return !a;
          if (op == "-") return -a;
          if (op == "~") return ~a;
          return a;
        }
        if (i < v.size() && v[i].s == "(") { i++; long long a = parseOr(); if (i < v.size() && v[i].s == ")") i++; return a; }
        if (i >= v.size()) fail("bad #if expression", line);
        std::string s = v[i].s; i++;
        char* end = nullptr;
        long long val = strtoll(s.c_str(), &end, 0);
        return val;
      }
    } ev{toks, 0, line};
    return ev.parse();
  }

  bool fileExists(const std::string& p) {
    std::ifstream f(p);
    return (bool)f;
  }

  std::string processText(const std::string& text, const std::string& path) {
    if (depth > 40) fail("include nesting too deep");
    std::string src = stripComments(text);
    // logical lines
    std::vector<std::string> lines;
    std::string cur;
    std::stringstream ss(src);
    std::string ln;
    while (std::getline(ss, ln)) {
      if (!ln.empty() && ln.back() == '\\') { cur += ln.substr(0, ln.size() - 1); continue; }
      cur += ln; lines.push_back(cur); cur.clear();
    }
    if (!cur.empty()) lines.push_back(cur);
    std::string out;
    std::vector<std::pair<bool,bool>> cond;  // parentActive, active; plus else seen in second field
    auto active = [&]() { return cond.empty() ? true : cond.back().second; };
    std::string baseDir;
    size_t slash = path.find_last_of("/\\");
    if (slash != std::string::npos) baseDir = path.substr(0, slash + 1);
    for (size_t li = 0; li < lines.size(); li++) {
      const std::string& line = lines[li];
      size_t p = 0;
      while (p < line.size() && isspace((unsigned char)line[p])) p++;
      if (p < line.size() && line[p] == '#') {
        std::string dir = trim(line.substr(p + 1));
        std::string name;
        size_t q = 0;
        while (q < dir.size() && (isalpha((unsigned char)dir[q]) || dir[q] == '_')) q++;
        name = dir.substr(0, q);
        std::string rest = trim(dir.substr(q));
        if (name == "if" || name == "ifdef" || name == "ifndef") {
          bool parent = active();
          bool v = false;
          if (name == "ifdef") v = isDefined(trim(rest));
          else if (name == "ifndef") v = !isDefined(trim(rest));
          else v = evalConst(rest, (int)li + 1) != 0;
          cond.push_back({parent, parent && v});
          out += "\n";
          continue;
        } else if (name == "elif") {
          if (cond.empty()) fail("#elif without #if");
          if (cond.back().first && !cond.back().second && !cond.back().second) {
            bool v = evalConst(rest, (int)li + 1) != 0;
            cond.back().second = cond.back().first && v;
          } else cond.back().second = false;
          out += "\n"; continue;
        } else if (name == "else") {
          if (cond.empty()) fail("#else without #if");
          cond.back().second = cond.back().first && !cond.back().second;
          out += "\n"; continue;
        } else if (name == "endif") {
          if (cond.empty()) fail("#endif without #if");
          cond.pop_back(); out += "\n"; continue;
        }
        if (!active()) { out += "\n"; continue; }
        if (name == "define") {
          std::string d = rest;
          size_t a = 0;
          while (a < d.size() && idChar(d[a])) a++;
          std::string mname = d.substr(0, a);
          if (mname.empty()) fail("bad #define");
          Macro m;
          size_t b = a;
          if (b < d.size() && d[b] == '(') {
            m.fn = true;
            size_t c = b + 1;
            while (c < d.size() && d[c] != ')') {
              size_t s0 = c;
              while (c < d.size() && d[c] != ',' && d[c] != ')') c++;
              std::string param = trim(d.substr(s0, c - s0));
              if (param == "...") { m.variadic = true; m.params.push_back("__VA_ARGS__"); }
              else if (!param.empty()) m.params.push_back(param);
              if (c < d.size() && d[c] == ',') c++;
            }
            if (c >= d.size()) fail("bad macro parameter list");
            b = c + 1;
          }
          std::string body = trim(d.substr(b));
          m.body = ppTokenize(body);
          macros[mname] = m;
          out += "\n"; continue;
        } else if (name == "undef") {
          macros.erase(trim(rest)); out += "\n"; continue;
        } else if (name == "include") {
          std::string inc = trim(rest);
          std::string target;
          if (!inc.empty() && inc[0] == '"') {
            size_t e = inc.find('"', 1);
            target = inc.substr(1, e - 1);
            std::string full = baseDir + target;
            if (!fileExists(full)) {
              for (auto& d : incDirs) if (fileExists(d + "/" + target)) { full = d + "/" + target; break; }
            }
            if (!fileExists(full)) fail("include file not found: " + target, (int)li + 1);
            if (includeOnce.count(full)) { out += "\n"; continue; }
            includeOnce.insert(full);
            depth++;
            out += processText(readFile(full), full);
            depth--;
          } else {
            // angle include: resolve against provided include dirs if present, otherwise
            // treat as a CUDA/system header (its builtin declarations are native to VP MODA)
            std::string nm = inc;
            if (!nm.empty() && nm[0] == '<') { size_t e = nm.find('>'); if (e != std::string::npos) nm = nm.substr(1, e - 1); }
            bool found = false;
            for (auto& d : incDirs) {
              std::string full = d + "/" + nm;
              if (fileExists(full)) {
                if (includeOnce.count(full)) { found = true; break; }
                includeOnce.insert(full);
                depth++;
                out += processText(readFile(full), full);
                depth--;
                found = true; break;
              }
            }
            if (!found) out += "\n";
          }
          continue;
        } else if (name == "pragma") {
          out += "\n"; continue;
        } else if (name == "error") {
          fail("#error " + rest, (int)li + 1);
        } else if (name == "line" || name == "warning") {
          out += "\n"; continue;
        } else {
          out += "\n"; continue;
        }
      }
      if (!active()) { out += "\n"; continue; }
      auto toks = ppTokenize(line);
      toks = expand(toks, {});
      out += joinTokens(toks);
      out += "\n";
    }
    return out;
  }
};

}  // namespace

// ---------------------- comment stripping ---------------------------------
std::string stripComments(const std::string& src) {
  std::string out;
  out.reserve(src.size());
  size_t i = 0, n = src.size();
  bool inStr = false, inChr = false;
  while (i < n) {
    char c = src[i];
    if (inStr || inChr) {
      out.push_back(c);
      if (c == '\\' && i + 1 < n) { out.push_back(src[i + 1]); i += 2; continue; }
      if (inStr && c == '"') inStr = false;
      if (inChr && c == '\'') inChr = false;
      i++; continue;
    }
    if (c == '"') { inStr = true; out.push_back(c); i++; continue; }
    if (c == '\'') { inChr = true; out.push_back(c); i++; continue; }
    if (c == '/' && i + 1 < n && src[i + 1] == '/') {
      while (i < n && src[i] != '\n') i++;
      if (i < n) out.push_back('\n');
      continue;
    }
    if (c == '/' && i + 1 < n && src[i + 1] == '*') {
      i += 2;
      int nl = 0;
      while (i + 1 < n && !(src[i] == '*' && src[i + 1] == '/')) {
        if (src[i] == '\n') nl++;
        i++;
      }
      i = std::min(i + 2, n);
      for (int k = 0; k < nl; k++) out.push_back('\n');
      out.push_back(' ');
      continue;
    }
    out.push_back(c); i++;
  }
  return out;
}

std::string preprocessFile(const std::string& path, int arch,
                           const std::vector<std::string>& includeDirs,
                           const std::vector<std::string>& defines) {
  PP pp;
  pp.arch = arch;
  pp.incDirs = includeDirs;
  auto def = [&](const std::string& name, const std::string& val) {
    Macro m; m.body = ppTokenize(val); pp.macros[name] = m;
  };
  def("__CUDACC__", "1");
  def("__NVCC__", "1");
  def("__CUDA_ARCH__", std::to_string(arch * 10));
  def("VP_MODA", "1");
  def("__device_builtin__", "");
  def("__cudart_builtin__", "");
  def("CUDARTAPI", "");
  for (auto& d : defines) {
    size_t eq = d.find('=');
    if (eq == std::string::npos) def(trim(d), "1");
    else def(trim(d.substr(0, eq)), trim(d.substr(eq + 1)));
  }
  std::string text = readFile(path);
  return pp.processText(text, path);
}

// ---------------------- main lexer ----------------------------------------
namespace {
bool isIdStart(char c) { return isalpha((unsigned char)c) || c == '_' || c == '$'; }
bool isIdChar(char c) { return isalnum((unsigned char)c) || c == '_' || c == '$'; }

long long parseCharLit(const std::string& s, int line) {
  if (s.size() < 2) fail("bad character literal", line);
  size_t i = 1;
  if (i < s.size() && (s[i] == 'L' || s[i] == 'u' || s[i] == 'U')) i++;
  if (i < s.size() && s[i] == '\'') i++;
  if (i >= s.size()) fail("bad character literal", line);
  char c = s[i];
  if (c != '\\') return (unsigned char)c;
  i++;
  if (i >= s.size()) fail("bad escape", line);
  char e = s[i];
  switch (e) {
    case 'n': return '\n';
    case 't': return '\t';
    case 'r': return '\r';
    case '0': case '1': case '2': case '3': case '4': case '5': case '6': case '7': {
      int v = 0, k = 0;
      while (i < s.size() && k < 3 && s[i] >= '0' && s[i] <= '7') { v = v * 8 + (s[i] - '0'); i++; k++; }
      return v;
    }
    case 'x': {
      int v = 0; i++;
      while (i < s.size() && isxdigit((unsigned char)s[i])) {
        char h = s[i];
        v = v * 16 + (isdigit((unsigned char)h) ? h - '0' : (tolower(h) - 'a' + 10));
        i++;
      }
      return v;
    }
    case '\\': return '\\';
    case '\'': return '\'';
    case '"': return '"';
    case 'a': return '\a';
    case 'b': return '\b';
    case 'f': return '\f';
    case 'v': return '\v';
    default: return (unsigned char)e;
  }
}

double parseFloatLit(const std::string& s) {
  std::string t = s;
  while (!t.empty() && (t.back() == 'f' || t.back() == 'F' || t.back() == 'h' || t.back() == 'H' ||
                        t.back() == 'l' || t.back() == 'L'))
    t.pop_back();
  char* end = nullptr;
  double v = strtod(t.c_str(), &end);
  return v;
}
}  // namespace

std::vector<Token> lexSource(const std::string& src, const std::string& file) {
  std::vector<Token> out;
  size_t i = 0, n = src.size();
  int line = 1;
  bool ws = false;
  static const char* ops[] = {
      "<<=", ">>=", "...", "->*", "->", "++", "--", "<<", ">>", "<=", ">=", "==", "!=",
      "&&", "||", "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "::", ".*"};
  while (i < n) {
    char c = src[i];
    if (c == '\n') { line++; i++; ws = true; continue; }
    if (isspace((unsigned char)c)) { i++; ws = true; continue; }
    Token t; t.line = line; t.wsBefore = ws;
    ws = false;
    if (isIdStart(c)) {
      size_t j = i;
      while (j < n && isIdChar(src[j])) j++;
      t.k = Token::Id; t.s = src.substr(i, j - i); i = j;
      static const char* prefixes[] = {"L", "u8", "u", "U"};
      if ((t.s == "L" || t.s == "u" || t.s == "U" || t.s == "u8") && i < n && src[i] == '"') {
        // wide string prefix ignored
        size_t j2 = i + 1;
        while (j2 < n) { if (src[j2] == '\\') { j2 += 2; continue; } if (src[j2] == '"') { j2++; break; } j2++; }
        t.k = Token::Str; t.s = src.substr(i, j2 - i - 2); i = j2;
      }
    } else if (isdigit((unsigned char)c) || (c == '.' && i + 1 < n && isdigit((unsigned char)src[i + 1]))) {
      size_t j = i;
      bool isFloat = false;
      if (c == '0' && i + 1 < n && (src[i+1] == 'x' || src[i+1] == 'X')) {
        j = i + 2;
        bool dot = false;
        while (j < n) {
          char d = src[j];
          if (isxdigit((unsigned char)d)) j++;
          else if (d == '.' && !dot) { dot = true; j++; }
          else if ((d == 'p' || d == 'P')) { j++; if (j < n && (src[j] == '+' || src[j] == '-')) j++; }
          else break;
        }
        isFloat = dot || (j < n && (src[j] == 'p' || src[j] == 'P')) ||
                  src.find_first_of("pP", i) < j;
      } else {
        bool dot = false;
        while (j < n) {
          char d = src[j];
          if (isdigit((unsigned char)d) || d == '\'') j++;
          else if (d == '.' && !dot) { dot = true; isFloat = true; j++; }
          else if (d == 'e' || d == 'E') { isFloat = true; j++; if (j < n && (src[j] == '+' || src[j] == '-')) j++; }
          else break;
        }
      }
      size_t k = j;
      while (k < n && (src[k] == 'u' || src[k] == 'U' || src[k] == 'l' || src[k] == 'L' ||
                       src[k] == 'f' || src[k] == 'F' || src[k] == 'h' || src[k] == 'H'))
        k++;
      std::string txt = src.substr(i, k - i);
      if (!isFloat && k > j && txt.find_first_of("fFhH") != std::string::npos) isFloat = true;
      t.s = txt;
      if (isFloat) {
        t.k = Token::Float; t.fval = parseFloatLit(txt);
      } else {
        t.k = Token::Int;
        std::string body = txt;
        while (!body.empty() && (body.back() == 'u' || body.back() == 'U' || body.back() == 'l' || body.back() == 'L'))
          body.pop_back();
        if (startsWith(body, "0b") || startsWith(body, "0B")) {
          long long v = 0;
          for (size_t q = 2; q < body.size(); q++) if (body[q] == '0' || body[q] == '1') v = v * 2 + (body[q] - '0');
          t.ival = v;
        } else {
          std::string b2;
          for (char ch : body) if (ch != '\'') b2.push_back(ch);
          t.ival = (long long)strtoull(b2.c_str(), nullptr, 0);
        }
      }
      i = k;
    } else if (c == '"') {
      size_t j = i + 1;
      std::string val;
      while (j < n) {
        if (src[j] == '\\') {
          if (j + 1 >= n) break;
          char e = src[j + 1];
          switch (e) {
            case 'n': val.push_back('\n'); break;
            case 't': val.push_back('\t'); break;
            case 'r': val.push_back('\r'); break;
            case '\\': val.push_back('\\'); break;
            case '"': val.push_back('"'); break;
            case '\'': val.push_back('\''); break;
            case '0': val.push_back('\0'); break;
            default: val.push_back(e); break;
          }
          j += 2; continue;
        }
        if (src[j] == '"') { j++; break; }
        val.push_back(src[j]); j++;
      }
      t.k = Token::Str; t.s = val; i = j;
    } else if (c == '\'') {
      size_t j = i + 1;
      if (j < n && src[j] == '\\') j += 2;
      else j++;
      while (j < n && src[j] != '\'') j++;
      if (j < n) j++;
      t.k = Token::Chr; t.s = src.substr(i, j - i);
      t.ival = parseCharLit(t.s, line);
      i = j;
    } else {
      t.k = Token::Punct;
      bool found = false;
      for (const char* op : ops) {
        size_t l = strlen(op);
        if (i + l <= n && src.compare(i, l, op) == 0) {
          t.s = op; i += l; found = true; break;
        }
      }
      if (!found) { t.s = std::string(1, c); i++; }
    }
    out.push_back(t);
  }
  Token e; e.k = Token::End; e.line = line; e.s = "";
  out.push_back(e);
  return out;
}