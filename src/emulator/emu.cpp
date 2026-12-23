// VP MODA GPU emulator: functional PTX interpreter with per-architecture
// resource models. Executes the exact PTX emitted by the VP MODA backend.
#include "emu.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <cstdio>
#include <cstdlib>

namespace vpemu {
namespace {

constexpr uint64_t SHARED_TAG = 0x100000000000ull;
constexpr uint64_t LOCAL_TAG  = 0x200000000000ull;
constexpr uint64_t CONST_TAG  = 0x400000000000ull;
constexpr uint64_t TAG_MASK   = 0x00000FFFFFFFFFFFull;
constexpr uint64_t LIMIT_INSTR = 800000000ull;

enum { RUN = 0, BARRIER = 1, COLLECT = 2, DONE = 3 };
enum { C_SHFL = 1, C_VOTE = 2, C_BARRED = 3 };

struct Instr {
  std::string op;
  std::vector<std::string> a;
  std::string pred;
  bool predNeg = false;
  int pc = 0;
};

struct Func {
  std::string name;
  bool entry = false;
  std::vector<Instr> code;
  std::map<std::string, int> labels;
  std::map<std::string, int> localSyms;
  std::map<std::string, int> sharedSyms;
  std::vector<std::string> params;
  std::map<std::string, int> paramIdx;
  int retSlot = -1;
  int localSize = 0;
  int sharedSize = 0;
};

struct GlobSym { uint64_t addr = 0; int size = 0; int align = 4; };

struct Module {
  std::map<std::string, Func> funcs;
  std::map<std::string, GlobSym> globalSyms;
  std::map<std::string, GlobSym> constSyms;
  std::vector<std::pair<std::string, std::vector<uint8_t>>> pending;  // "G:name"/"C:name"
};

struct Regs {
  std::vector<uint64_t> r, rd, f, fd, rs;
  std::vector<uint8_t> p;
  Regs() : r(512), rd(512), f(512), fd(512), rs(512), p(512) {}
};

struct Thread;

struct Block {
  Func* fn = nullptr;
  std::vector<uint8_t> shared;
  std::vector<Thread> threads;
  int gx = 1, gy = 1, gz = 1, bx = 1, by = 1, bz = 1;
  int bidx = 0, bidy = 0, bidz = 0;
  std::vector<uint64_t> params;
  int localStride = 0;
};

struct Thread {
  Regs regs;
  int pc = 0;
  int status = RUN;
  int kind = 0;
  int tid = 0, lane = 0, warp = 0;
  uint64_t localBase = 0;
  Block* blk = nullptr;
  std::string cdst, ckind, cpdst;
  uint32_t cval = 0, cmask = 0xffffffff;
  int cdelta = 0, cclamp = 0;
  uint8_t cpred = 0;
  std::string bop;
  uint32_t bval = 0;
};

inline float bitsF32(uint64_t u) { uint32_t x = (uint32_t)u; float f; memcpy(&f, &x, 4); return f; }
inline uint64_t f32Bits(float f) { uint32_t x; memcpy(&x, &f, 4); return x; }
inline double bitsF64(uint64_t u) { double d; memcpy(&d, &u, 8); return d; }
inline uint64_t f64Bits(double d) { uint64_t x; memcpy(&x, &d, 8); return x; }

float halfToFloat(uint16_t h) {
  uint32_t sign = (h >> 15) & 1, exp = (h >> 10) & 0x1f, mant = h & 0x3ff;
  uint32_t f;
  if (exp == 0) {
    if (mant == 0) f = sign << 31;
    else {
      int e = -1;
      do { mant <<= 1; e++; } while (!(mant & 0x400));
      mant &= 0x3ff;
      f = (sign << 31) | ((uint32_t)(127 - 15 - e) << 23) | (mant << 13);
    }
  } else if (exp == 31) f = (sign << 31) | 0x7f800000u | (mant << 13);
  else f = (sign << 31) | ((exp - 15 + 127) << 23) | (mant << 13);
  float out; memcpy(&out, &f, 4); return out;
}
uint16_t floatToHalf(float value) {
  uint32_t x; memcpy(&x, &value, 4);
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
  return out;
}

std::string trim(const std::string& s) {
  size_t a = 0, b = s.size();
  while (a < b && isspace((unsigned char)s[a])) a++;
  while (b > a && isspace((unsigned char)s[b-1])) b--;
  return s.substr(a, b - a);
}

std::vector<std::string> splitArgs(const std::string& s) {
  std::vector<std::string> out;
  int depth = 0;
  std::string cur;
  for (char c : s) {
    if (c == '[' || c == '(' || c == '{') depth++;
    if (c == ']' || c == ')' || c == '}') depth--;
    if (c == ',' && depth == 0) { out.push_back(trim(cur)); cur.clear(); }
    else cur.push_back(c);
  }
  if (!trim(cur).empty()) out.push_back(trim(cur));
  return out;
}

bool isReg(const std::string& s) {
  if (s.size() < 2 || s[0] != '%' || s[1] == '_') return false;
  return true;
}
int regIndex(const std::string& s) {
  size_t i = 1;
  if (s.compare(0, 3, "%rd") == 0 || s.compare(0, 3, "%fd") == 0 || s.compare(0, 3, "%rs") == 0) i = 3;
  else if (s[1] == 'r' || s[1] == 'f' || s[1] == 'p') i = 2;
  else return -1;
  int v = 0; bool any = false;
  while (i < s.size() && isdigit((unsigned char)s[i])) { v = v * 10 + (s[i] - '0'); i++; any = true; }
  return any && i == s.size() ? v : -1;
}

void regClass(const std::string& s, char& cls, int& idx) {
  idx = regIndex(s);
  cls = 0;
  if (idx < 0) return;
  if (s.compare(0, 3, "%rd") == 0) cls = 'd';
  else if (s.compare(0, 3, "%fd") == 0) cls = 'D';
  else if (s.compare(0, 3, "%rs") == 0) cls = 'h';
  else cls = s[1];
}

int typeBytes(const std::string& ty) {
  if (ty == "b8" || ty == "u8" || ty == "s8") return 1;
  if (ty == "b16" || ty == "u16" || ty == "s16" || ty == "f16") return 2;
  if (ty == "b32" || ty == "u32" || ty == "s32" || ty == "f32") return 4;
  if (ty == "b64" || ty == "u64" || ty == "s64" || ty == "f64") return 8;
  return 4;
}
bool typeSigned(const std::string& ty) { return ty.size() && ty[0] == 's'; }
bool typeFloat(const std::string& ty) { return ty.size() && ty[0] == 'f'; }
bool typeVec(const std::string& ty) { return ty.size() > 1 && ty[1] == 'v'; }

}  // namespace

struct Emulator::Impl {
  Module mod;
  std::vector<uint8_t> gmem, cmem;
  uint64_t gbump = 0, cbump = 0;
  int arch = 89;
  uint64_t instrCount = 0;
};

// ------------------------------ parser -----------------------------------
namespace {

void parseSignature(const std::string& hdr, Func& fn) {
  size_t ep = hdr.find("entry");
  bool entry = ep != std::string::npos;
  if (!entry) ep = hdr.find("func");
  fn.entry = entry;
  size_t p = ep + (entry ? 5 : 4);
  while (p < hdr.size() && !(isalnum((unsigned char)hdr[p]) || hdr[p] == '_')) p++;
  size_t ne = p;
  while (ne < hdr.size() && (isalnum((unsigned char)hdr[ne]) || hdr[ne] == '_')) ne++;
  fn.name = hdr.substr(p, ne - p);
  size_t lp = hdr.find('(', ne);
  size_t rp = hdr.find(')', lp);
  if (lp == std::string::npos || rp == std::string::npos) return;
  if (!entry) {
    size_t rlp = hdr.find('(');
    if (rlp < lp) {
      std::string ret = hdr.substr(rlp + 1, hdr.find(')', rlp) - rlp - 1);
      auto t = splitArgs(ret);
      if (!t.empty() && t[0].find(".param") != std::string::npos && t.size() >= 2) {
        fn.retSlot = 0;
        fn.params.push_back(t[1]);
      }
    }
  }
  auto parts = splitArgs(hdr.substr(lp + 1, rp - lp - 1));
  for (auto& s : parts) {
    std::istringstream ss(s);
    std::string w, ty, name;
    ss >> w;
    if (w != ".param") continue;
    ss >> ty;
    if (ty == ".ptr") { std::string t2; ss >> t2; }
    ss >> name;
    if (!name.empty()) {
      fn.paramIdx[name] = (int)fn.params.size();
      fn.params.push_back(name);
    }
  }
}

struct Parser {
  Module m;
  std::string text;
  size_t pos = 0;

  std::string nextLine() {
    while (pos < text.size()) {
      size_t e = text.find('\n', pos);
      std::string l = text.substr(pos, e == std::string::npos ? std::string::npos : e - pos);
      pos = e == std::string::npos ? text.size() : e + 1;
      size_t c = l.find("//");
      if (c != std::string::npos) l = l.substr(0, c);
      return l;
    }
    return "";
  }

  void globDecl(const std::string& s) {
    bool isConst = s.rfind(".const", 0) == 0;
    std::vector<std::string> tk;
    std::istringstream ss(s);
    std::string w;
    while (ss >> w) tk.push_back(w);
    size_t i = 1;
    int align = 4;
    if (i < tk.size() && tk[i] == ".align") { align = atoi(tk[i+1].c_str()); i += 2; }
    if (i >= tk.size()) return;
    std::string ty = tk[i++];
    std::string tail;
    for (; i < tk.size(); i++) { if (!tail.empty()) tail += " "; tail += tk[i]; }
    size_t eq = tail.find('=');
    std::string decl = trim(tail.substr(0, eq));
    std::string init = eq == std::string::npos ? "" : trim(tail.substr(eq + 1));
    size_t br = decl.find('[');
    std::string name = decl.substr(0, br);
    if (name.empty()) return;
    int n = 1;
    if (br != std::string::npos) n = atoi(decl.substr(br + 1).c_str());
    int esz = typeBytes(ty);
    int size = n * esz;
    std::vector<uint8_t> bytes(size, 0);
    if (!init.empty()) {
      size_t lb = init.find('{'), rb = init.rfind('}');
      if (lb != std::string::npos && rb != std::string::npos) {
        auto vals = splitArgs(init.substr(lb + 1, rb - lb - 1));
        for (size_t k = 0; k < vals.size() && k < (size_t)n; k++) {
          std::string v = trim(vals[k]);
          if (v.rfind("0f", 0) == 0) { uint32_t u = strtoul(v.c_str() + 2, nullptr, 16); memcpy(&bytes[k*esz], &u, 4); }
          else if (v.rfind("0d", 0) == 0) { uint64_t u = strtoull(v.c_str() + 2, nullptr, 16); memcpy(&bytes[k*esz], &u, 8); }
          else { long long x = strtoll(v.c_str(), nullptr, 0); memcpy(&bytes[k*esz], &x, esz); }
        }
      } else {
        std::string v = init;
        if (esz == 4) {
          if (v.rfind("0f", 0) == 0) { uint32_t u = strtoul(v.c_str() + 2, nullptr, 16); memcpy(bytes.data(), &u, 4); }
          else { int32_t x = (int32_t)strtoll(v.c_str(), nullptr, 0); memcpy(bytes.data(), &x, 4); }
        } else if (esz == 8) {
          if (v.rfind("0d", 0) == 0) { uint64_t u = strtoull(v.c_str() + 2, nullptr, 16); memcpy(bytes.data(), &u, 8); }
          else { int64_t x = strtoll(v.c_str(), nullptr, 0); memcpy(bytes.data(), &x, 8); }
        } else if (esz == 2) { uint16_t u = (uint16_t)strtoul(v.c_str(), nullptr, 0); memcpy(bytes.data(), &u, 2); }
        else bytes[0] = (uint8_t)strtol(v.c_str(), nullptr, 0);
      }
    }
    GlobSym gs; gs.size = size; gs.align = align;
    (isConst ? m.constSyms : m.globalSyms)[name] = gs;
    m.pending.push_back({(isConst ? "C:" : "G:") + name, bytes});
  }

  void parse() {
    while (true) {
      std::string raw = nextLine();
      std::string s = trim(raw);
      if (s.empty()) { if (pos >= text.size()) break; continue; }
      if (s.rfind(".global", 0) == 0 || s.rfind(".const", 0) == 0) { globDecl(s); continue; }
      if (s.rfind(".visible .entry", 0) == 0 || s.rfind(".entry", 0) == 0 || s.rfind(".func", 0) == 0) {
        std::string hdr = s;
        while (hdr.find('{') == std::string::npos) {
          std::string l2 = nextLine();
          if (l2.empty() && pos >= text.size()) break;
          hdr += " " + trim(l2);
        }
        size_t brace = hdr.find('{');
        Func f;
        parseSignature(hdr.substr(0, brace), f);
        int pc = 0;
        while (true) {
          std::string l2 = nextLine();
          if (l2.empty() && pos >= text.size()) break;
          std::string b = trim(l2);
          if (b.empty()) continue;
          if (b == "}") break;
          if (b[0] == '$') {
            size_t c = b.find(':');
            if (c != std::string::npos) f.labels[b.substr(0, c)] = pc;
            continue;
          }
          if (b[0] == '.') {
            if (b.rfind(".local", 0) == 0 || b.rfind(".shared", 0) == 0) {
              bool shared = b.rfind(".shared", 0) == 0;
              size_t dot = b.find(".b8 ");
              if (dot == std::string::npos) dot = b.find(".b32 ");
              if (dot == std::string::npos) continue;
              std::string rest = trim(b.substr(dot + 4));
              size_t br = rest.find('[');
              std::string name = rest.substr(0, br);
              int sz = atoi(rest.substr(br + 1).c_str());
              int al = 4;
              size_t ap = b.find(".align");
              if (ap != std::string::npos) al = atoi(b.c_str() + ap + 6);
              int& total = shared ? f.sharedSize : f.localSize;
              total = (total + al - 1) / al * al;
              (shared ? f.sharedSyms : f.localSyms)[name] = total;
              total += sz;
            }
            continue;
          }
          Instr ins;
          std::string body = b;
          if (!body.empty() && body.back() == ';') body.pop_back();
          body = trim(body);
          if (!body.empty() && body[0] == '@') {
            size_t sp = body.find(' ');
            if (sp == std::string::npos) continue;
            std::string p = body.substr(1, sp - 1);
            ins.predNeg = !p.empty() && p[0] == '!';
            if (ins.predNeg) p = p.substr(1);
            ins.pred = p;
            body = trim(body.substr(sp + 1));
          }
          size_t sp = body.find(' ');
          if (sp == std::string::npos) ins.op = body;
          else { ins.op = body.substr(0, sp); ins.a = splitArgs(body.substr(sp + 1)); }
          ins.pc = pc++;
          f.code.push_back(ins);
        }
        m.funcs[f.name] = f;
        continue;
      }
      if (s.rfind(".extern", 0) == 0) continue;
      if (s[0] == '.') continue;
    }
  }
};

}  // namespace

// ------------------------------ executor --------------------------------
namespace {

struct Exec {
  Emulator::Impl* im;
  Block* B;
  Func* F;
  Thread* t;
  int arch;
  std::string curPred;
  bool curPredNeg = false;

  uint64_t val(const std::string& s);
  double fval(const std::string& s);
  void set(const std::string& name, uint64_t v);
  uint8_t* mem(uint64_t addr, size_t n, bool write);
  void readVal(uint64_t addr, int size, bool sign, uint64_t& out);
  void writeVal(uint64_t addr, int size, uint64_t v);
  bool pred();
  void step();
};

uint8_t* Exec::mem(uint64_t addr, size_t n, bool write) {
  uint64_t tag = addr & 0xF00000000000ull;
  uint64_t off = addr & TAG_MASK;
  if (tag == SHARED_TAG) {
    if (off + n > B->shared.size()) throw std::runtime_error("shared memory out of bounds");
    return B->shared.data() + off;
  }
  if (tag == CONST_TAG) {
    if (off + n > im->cmem.size()) throw std::runtime_error("const memory out of bounds");
    return im->cmem.data() + off;
  }
  if (addr + n > im->gmem.size()) throw std::runtime_error("global memory out of bounds");
  return im->gmem.data() + addr;
}

// thread-local storage is kept in a per-thread arena attached to Block
struct LocalArena {
  std::vector<uint8_t> data;
};
static std::map<const Thread*, LocalArena> g_local;

uint8_t* localMem(Thread* t, uint64_t addr, size_t n) {
  uint64_t off = addr & TAG_MASK;
  if (off < t->localBase || off - t->localBase + n > g_local[t].data.size())
    throw std::runtime_error("local memory out of bounds");
  return g_local[t].data.data() + (off - t->localBase);
}

uint8_t* memFor(Exec& e, uint64_t addr, size_t n, bool write) {
  uint64_t tag = addr & 0xF00000000000ull;
  if (tag == LOCAL_TAG) return localMem(e.t, addr, n);
  return e.mem(addr, n, write);
}

uint64_t Exec::val(const std::string& s) {
  if (s.empty()) return 0;
  if (s[0] == '%' && s.compare(0, 3, "%__") != 0) {
    if (s.compare(0, 5, "%tid.") == 0) {
      int v = s[5] == 'x' ? t->tid % B->bx : s[5] == 'y' ? (t->tid / B->bx) % B->by : t->tid / (B->bx * B->by);
      return v;
    }
    if (s.compare(0, 6, "%ntid.") == 0) return s[6] == 'x' ? B->bx : s[6] == 'y' ? B->by : B->bz;
    if (s.compare(0, 7, "%ctaid.") == 0) return s[7] == 'x' ? B->bidx : s[7] == 'y' ? B->bidy : B->bidz;
    if (s.compare(0, 8, "%nctaid.") == 0) return s[8] == 'x' ? B->gx : s[8] == 'y' ? B->gy : B->gz;
    if (s == "%clock") return (uint64_t)(im->instrCount & 0xffffffff);
    if (s == "%clock64") return im->instrCount;
    char cls; int idx;
    regClass(s, cls, idx);
    if (idx < 0) throw std::runtime_error("bad register " + s);
    switch (cls) {
      case 'r': return t->regs.r[idx];
      case 'd': return t->regs.rd[idx];
      case 'f': return t->regs.f[idx];
      case 'D': return t->regs.fd[idx];
      case 'h': return t->regs.rs[idx];
      case 'p': return t->regs.p[idx];
    }
  }
  if (s[0] == '[' && s.back() == ']') {
    std::string in = s.substr(1, s.size() - 2);
    return val(in);
  }
  if (s.rfind("0f", 0) == 0) return strtoul(s.c_str() + 2, nullptr, 16);
  if (s.rfind("0d", 0) == 0) return strtoull(s.c_str() + 2, nullptr, 16);
  if (isdigit((unsigned char)s[0]) || s[0] == '-' || s[0] == '+')
    return (uint64_t)strtoll(s.c_str(), nullptr, 0);
  auto pi = F->paramIdx.find(s);
  if (pi != F->paramIdx.end()) return B->params[pi->second];
  auto li = F->localSyms.find(s);
  if (li != F->localSyms.end()) return LOCAL_TAG | (t->localBase + li->second);
  auto si = F->sharedSyms.find(s);
  if (si != F->sharedSyms.end()) return SHARED_TAG | (uint64_t)si->second;
  auto gi = im->mod.globalSyms.find(s);
  if (gi != im->mod.globalSyms.end()) return gi->second.addr;
  auto ci = im->mod.constSyms.find(s);
  if (ci != im->mod.constSyms.end()) return CONST_TAG | ci->second.addr;
  throw std::runtime_error("unknown operand " + s);
}

double Exec::fval(const std::string& s) {
  if (s.size() > 1 && s[0] == '%') {
    char cls; int idx;
    regClass(s, cls, idx);
    if (idx >= 0) {
      if (cls == 'f') return bitsF32(t->regs.f[idx]);
      if (cls == 'D') return bitsF64(t->regs.fd[idx]);
      if (cls == 'h') return halfToFloat((uint16_t)t->regs.rs[idx]);
    }
  }
  if (s.rfind("0f", 0) == 0) return bitsF32(strtoul(s.c_str() + 2, nullptr, 16));
  if (s.rfind("0d", 0) == 0) return bitsF64(strtoull(s.c_str() + 2, nullptr, 16));
  return (double)(int64_t)val(s);
}

void Exec::set(const std::string& name, uint64_t v) {
  char cls; int idx;
  regClass(name, cls, idx);
  if (idx < 0) {
    if (name == "__retval") { if (F->retSlot >= 0) B->params[F->retSlot] = v; return; }
    return;
  }
  switch (cls) {
    case 'r': t->regs.r[idx] = v & 0xffffffffull; break;
    case 'd': t->regs.rd[idx] = v; break;
    case 'f': t->regs.f[idx] = v & 0xffffffffull; break;
    case 'D': t->regs.fd[idx] = v; break;
    case 'h': t->regs.rs[idx] = v & 0xffffull; break;
    case 'p': t->regs.p[idx] = (uint8_t)(v != 0); break;
  }
}

void Exec::readVal(uint64_t addr, int size, bool sign, uint64_t& out) {
  uint8_t* p = memFor(*this, addr, size, false);
  switch (size) {
    case 1: out = sign ? (uint64_t)(int64_t)(int8_t)p[0] : (uint64_t)p[0]; break;
    case 2: { uint16_t v; memcpy(&v, p, 2); out = sign ? (uint64_t)(int64_t)(int16_t)v : (uint64_t)v; break; }
    case 4: { uint32_t v; memcpy(&v, p, 4); out = sign ? (uint64_t)(int64_t)(int32_t)v : (uint64_t)v; break; }
    case 8: { uint64_t v; memcpy(&v, p, 8); out = v; break; }
  }
}
void Exec::writeVal(uint64_t addr, int size, uint64_t v) {
  uint8_t* p = memFor(*this, addr, size, true);
  if (size == 1) p[0] = (uint8_t)v;
  else if (size == 2) { uint16_t x = (uint16_t)v; memcpy(p, &x, 2); }
  else if (size == 4) { uint32_t x = (uint32_t)v; memcpy(p, &x, 4); }
  else { memcpy(p, &v, 8); }
}

bool Exec::pred() {
  if (curPred.empty()) return true;
  char cls; int idx;
  regClass(curPred, cls, idx);
  bool v = idx >= 0 ? t->regs.p[idx] != 0 : false;
  return curPredNeg ? !v : v;
}

void Exec::step() {
  if (t->pc >= (int)F->code.size()) { t->status = DONE; return; }
  Instr& in = F->code[t->pc];
  curPred = in.pred;
  curPredNeg = in.predNeg;
  if (getenv("EMU_TRACE") && in.op == "bra") fprintf(stderr, "bra-instr pred='%s' neg=%d pc=%d\n", in.pred.c_str(), (int)in.predNeg, t->pc);
  if (!in.pred.empty() && !pred()) { t->pc++; return; }
  im->instrCount++;
  const std::string& op = in.op;
  auto parts = [&] {
    std::vector<std::string> v;
    size_t p = 0;
    while (p <= op.size()) {
      size_t d = op.find('.', p);
      if (d == std::string::npos) { v.push_back(op.substr(p)); break; }
      v.push_back(op.substr(p, d - p));
      p = d + 1;
    }
    return v;
  }();
  const std::string& base = parts[0];
  auto& a = in.a;

  if (base == "mov") {
    std::string ty = parts.size() > 1 ? parts[1] : "u32";
    std::string dst = a[0], src = a.size() > 1 ? a[1] : "0";
    if (dst.size() && dst[0] == '%') {
      char cls; int idx; regClass(dst, cls, idx);
      if (cls == 'p') { set(dst, val(src) != 0); }
      else if (ty == "f32") set(dst, f32Bits((float)fval(src)));
      else if (ty == "f64") set(dst, f64Bits(fval(src)));
      else if (ty == "f16" || ty == "b16") {
        if (src.rfind("0f", 0) == 0) set(dst, floatToHalf(bitsF32(strtoul(src.c_str()+2, nullptr, 16))));
        else if (src.rfind("0d", 0) == 0) set(dst, floatToHalf((float)bitsF64(strtoull(src.c_str()+2, nullptr, 16))));
        else set(dst, val(src));
      } else set(dst, val(src));
    }
    t->pc++; return;
  }
  if (base == "ld") {
    std::string space = parts.size() > 1 ? parts[1] : "";
    std::string ty = parts.back();
    std::string dst = a[0];
    if (space == "param") {
      std::string inner = a[1].substr(1, a[1].size() - 2);
      auto it = F->paramIdx.find(inner);
      uint64_t v = it != F->paramIdx.end() ? B->params[it->second] : 0;
      if (typeFloat(ty)) {
        if (ty == "f32") set(dst, v & 0xffffffffull);
        else if (ty == "f64") set(dst, v);
        else set(dst, floatToHalf(bitsF32(v)));
      } else set(dst, v);
      t->pc++; return;
    }
    uint64_t addr = val(a[1]);
    int sz = typeBytes(ty);
    uint64_t v;
    readVal(addr, sz, typeSigned(ty), v);
    if (ty == "f32") set(dst, v & 0xffffffffull);
    else set(dst, v);
    t->pc++; return;
  }
  if (base == "st") {
    std::string space = parts.size() > 1 ? parts[1] : "";
    std::string ty = parts.back();
    if (space == "param") {
      std::string inner = a[0].substr(1, a[0].size() - 2);
      auto it = F->paramIdx.find(inner);
      uint64_t v = val(a[1]);
      if (it != F->paramIdx.end()) B->params[it->second] = v;
      t->pc++; return;
    }
    uint64_t addr = val(a[0]);
    uint64_t v = (ty == "f32") ? f32Bits((float)fval(a[1]))
                 : (ty == "f64") ? f64Bits(fval(a[1])) : val(a[1]);
    writeVal(addr, typeBytes(ty), v);
    if (getenv("EMU_TRACE")) fprintf(stderr, "store %s addr=%llu bits=%llx\n", ty.c_str(), (unsigned long long)addr, (unsigned long long)v);
    t->pc++; return;
  }
  if (base == "add" || base == "sub" || base == "mul" || base == "div" || base == "rem" ||
      base == "min" || base == "max" || base == "and" || base == "or" || base == "xor" ||
      base == "shl" || base == "shr") {
    std::string ty = parts.back();
    std::string dst = a[0];
    if (typeFloat(ty)) {
      double x = fval(a[1]), y = a.size() > 2 ? fval(a[2]) : 0;
      double r;
      if (base == "add") r = x + y;
      else if (base == "sub") r = x - y;
      else if (base == "mul") r = x * y;
      else if (base == "div") r = x / y;
      else if (base == "min") r = std::fmin(x, y);
      else if (base == "max") r = std::fmax(x, y);
      else throw std::runtime_error("bad float op " + op);
      if (ty == "f32") set(dst, f32Bits((float)r)); else set(dst, f64Bits(r));
    } else {
      int sz = typeBytes(ty);
      bool sg = typeSigned(ty);
      uint64_t x = val(a[1]), y = a.size() > 2 ? val(a[2]) : 0;
      uint64_t mask = sz == 8 ? ~0ull : ((1ull << (sz * 8)) - 1);
      int64_t sx = (int64_t)(sg ? (sz == 8 ? x : (int64_t)(x << (64 - sz * 8)) >> (64 - sz * 8)) : x);
      int64_t sy = (int64_t)(sg ? (sz == 8 ? y : (int64_t)(y << (64 - sz * 8)) >> (64 - sz * 8)) : y);
      uint64_t r = 0;
      if (base == "add") r = (uint64_t)(sx + sy);
      else if (base == "sub") r = (uint64_t)(sx - sy);
      else if (base == "mul") r = (uint64_t)(sx * sy);
      else if (base == "div") r = sg ? (uint64_t)(sy ? sx / sy : 0) : (y ? x / y : 0);
      else if (base == "rem") r = sg ? (uint64_t)(sy ? sx % sy : 0) : (y ? x % y : 0);
      else if (base == "min") r = sg ? (uint64_t)std::min(sx, sy) : std::min(x, y);
      else if (base == "max") r = sg ? (uint64_t)std::max(sx, sy) : std::max(x, y);
      else if (base == "and") r = x & y;
      else if (base == "or") r = x | y;
      else if (base == "xor") r = x ^ y;
      else if (base == "shl") r = x << (y & (sz * 8 - 1));
      else if (base == "shr") r = sg ? (uint64_t)(sx >> (y & (sz * 8 - 1))) : (x >> (y & (sz * 8 - 1)));
      set(dst, r & mask);
    }
    t->pc++; return;
  }
  if (base == "not") {
    std::string ty = parts.back();
    set(a[0], ~val(a[1]));
    t->pc++; return;
  }
  if (base == "neg" || base == "abs") {
    std::string ty = parts.back();
    if (typeFloat(ty)) {
      double x = fval(a[1]);
      double r = base == "neg" ? -x : std::fabs(x);
      if (ty == "f32") set(a[0], f32Bits((float)r)); else set(a[0], f64Bits(r));
    } else {
      int64_t x = (int64_t)val(a[1]);
      set(a[0], base == "neg" ? (uint64_t)(-x) : (uint64_t)std::llabs(x));
    }
    t->pc++; return;
  }
  if (base == "fma" || base == "mad") {
    std::string ty = parts.back();
    double x = fval(a[1]), y = fval(a[2]), z = fval(a[3]);
    double r = x * y + z;
    if (ty == "f32") set(a[0], f32Bits((float)r)); else set(a[0], f64Bits(r));
    t->pc++; return;
  }
  if (base == "setp") {
    std::string cmp = parts[1];
    std::string ty = parts[2];
    if (typeFloat(ty)) {
      double x = fval(a[1]), y = fval(a[2]);
      bool r = false;
      if (cmp == "eq") r = x == y; else if (cmp == "ne" || cmp == "neu") r = x != y;
      else if (cmp == "lt") r = x < y; else if (cmp == "le") r = x <= y;
      else if (cmp == "gt") r = x > y; else if (cmp == "ge") r = x >= y;
      set(a[0], r);
    } else {
      int sz = typeBytes(ty);
      bool sg = typeSigned(ty);
      int64_t x, y;
      if (sg) {
        x = (int64_t)(sz == 8 ? val(a[1]) : (int64_t)(val(a[1]) << (64 - sz*8)) >> (64 - sz*8));
        y = (int64_t)(sz == 8 ? val(a[2]) : (int64_t)(val(a[2]) << (64 - sz*8)) >> (64 - sz*8));
      } else { x = (int64_t)val(a[1]); y = (int64_t)val(a[2]); }
      bool r = false;
      if (cmp == "eq") r = x == y; else if (cmp == "ne") r = x != y;
      else if (cmp == "lt") r = x < y; else if (cmp == "le") r = x <= y;
      else if (cmp == "gt") r = x > y; else if (cmp == "ge") r = x >= y;
      else if (cmp == "lo") r = (uint64_t)x < (uint64_t)y;
      else if (cmp == "ls") r = (uint64_t)x <= (uint64_t)y;
      else if (cmp == "hi") r = (uint64_t)x > (uint64_t)y;
      else if (cmp == "hs") r = (uint64_t)x >= (uint64_t)y;
      set(a[0], r);
    }
    t->pc++; return;
  }
  if (base == "selp") {
    std::string ty = parts.size() > 1 ? parts[1] : "b32";
    bool c = val(a[3]) != 0;
    set(a[0], c ? val(a[1]) : val(a[2]));
    (void)ty;
    t->pc++; return;
  }
  if (base == "cvt") {
    std::string rnd = "rn", dt = "b32", st = "b32";
    if (parts.size() >= 4) { rnd = parts[1]; dt = parts[2]; st = parts[3]; }
    else if (parts.size() == 3) { dt = parts[1]; st = parts[2]; }
    if (typeFloat(dt) && typeFloat(st)) {
      double x = fval(a[1]);
      if (dt == "f32") set(a[0], f32Bits((float)x));
      else if (dt == "f64") set(a[0], f64Bits(x));
      else if (dt == "f16") set(a[0], floatToHalf((float)x));
    } else if (typeFloat(dt) && !typeFloat(st)) {
      int sz = typeBytes(st);
      uint64_t raw = val(a[1]);
      double x = typeSigned(st) ? (double)(int64_t)(sz == 8 ? raw : (int64_t)(raw << (64-sz*8)) >> (64-sz*8))
                                : (double)raw;
      if (dt == "f32") set(a[0], f32Bits((float)x)); else set(a[0], f64Bits(x));
    } else if (!typeFloat(dt) && typeFloat(st)) {
      double x = fval(a[1]);
      int64_t v;
      if (rnd == "rzi") v = (int64_t)std::trunc(x);
      else if (rnd == "rmi") v = (int64_t)std::floor(x);
      else if (rnd == "rpi") v = (int64_t)std::ceil(x);
      else v = (int64_t)std::llround(x);
      set(a[0], (uint64_t)v);
    } else {
      uint64_t x = val(a[1]);
      int ssz = typeBytes(st), dsz = typeBytes(dt);
      int64_t sx = typeSigned(st) ? (int64_t)(ssz == 8 ? x : (int64_t)(x << (64-ssz*8)) >> (64-ssz*8)) : (int64_t)x;
      uint64_t r = typeSigned(dt) ? (uint64_t)sx : x;
      if (dsz < 8) r &= (1ull << (dsz*8)) - 1;
      set(a[0], r);
    }
    t->pc++; return;
  }
  if (base == "bra") {
    auto it = F->labels.find(a[0]);
    if (it == F->labels.end()) throw std::runtime_error("bad label " + a[0]);
    if (getenv("EMU_TRACE")) fprintf(stderr, "bra %s (cond %s=%d)\n", a[0].c_str(), curPred.c_str(), (int)pred());
    t->pc = it->second;
    return;
  }
  if (base == "bar") {
    if (parts.size() > 1 && parts[1] == "warp") { t->pc++; return; }
    if (parts.size() > 1 && parts[1] == "red") {
      t->kind = C_BARRED;
      t->status = COLLECT;
      t->cdst = a[0];
      std::string r = parts[2];
      t->bop = r;
      t->cpred = (uint8_t)val(a[2]);
      return;
    }
    t->status = BARRIER;
    return;
  }
  if (base == "membar") { t->pc++; return; }
  if (base == "atom") {
    std::string space = parts[1];
    std::string opn = parts[2];
    std::string ty = parts[3];
    uint64_t addr = val(a[1]);
    int sz = typeBytes(ty);
    uint64_t old;
    bool sign = typeSigned(ty);
    readVal(addr, sz, sign, old);
    if (opn == "cas") {
      uint64_t cmp = val(a[2]), nv = val(a[3]);
      if (old == cmp) writeVal(addr, sz, nv);
    } else {
      uint64_t v = val(a[2]);
      uint64_t nv = old;
      if (ty == "f32") {
        float o = bitsF32(old), x = bitsF32(v);
        if (opn == "add") nv = f32Bits(o + x);
        else if (opn == "min") nv = f32Bits(std::fmin(o, x));
        else if (opn == "max") nv = f32Bits(std::fmax(o, x));
      } else if (ty == "f64") {
        double o = bitsF64(old), x = bitsF64(v);
        if (opn == "add") nv = f64Bits(o + x);
      } else if (opn == "add") nv = old + v;
      else if (opn == "exch") nv = v;
      else if (opn == "min") nv = sign ? (uint64_t)std::min((int64_t)old, (int64_t)v) : std::min(old, v);
      else if (opn == "max") nv = sign ? (uint64_t)std::max((int64_t)old, (int64_t)v) : std::max(old, v);
      else if (opn == "and") nv = old & v;
      else if (opn == "or") nv = old | v;
      else if (opn == "xor") nv = old ^ v;
      writeVal(addr, sz, nv);
    }
    set(a[0], old);
    t->pc++; return;
  }
  if (base == "shfl") {
    t->kind = C_SHFL;
    t->status = COLLECT;
    t->cdst = a[0];
    t->cval = (uint32_t)val(a[1]);
    t->cdelta = (int)val(a[2]);
    t->cclamp = (int)val(a[3]);
    t->cmask = (uint32_t)val(a[4]);
    t->ckind = parts[2];
    return;
  }
  if (base == "vote") {
    t->kind = C_VOTE;
    t->status = COLLECT;
    t->cdst = a[0];
    t->cpred = (uint8_t)val(a[1]);
    t->cmask = (uint32_t)val(a[2]);
    t->ckind = parts[2];
    return;
  }
  if (base == "activemask") { set(a[0], 0xffffffffu); t->pc++; return; }
  if (base == "popc" || base == "clz" || base == "brev" || base == "bfind") {
    std::string ty = parts.back();
    int sz = typeBytes(ty);
    uint64_t x = val(a[1]);
    uint64_t r = 0;
    if (base == "popc") r = __builtin_popcountll(sz == 8 ? x : (uint32_t)x);
    else if (base == "clz") r = sz == 8 ? (x ? __builtin_clzll(x) : 64) : (x ? __builtin_clz((uint32_t)x) : 32);
    else if (base == "brev") {
      uint32_t v = (uint32_t)x, o = 0;
      for (int i = 0; i < 32; i++) if (v & (1u << i)) o |= 1u << (31 - i);
      r = o;
    } else {
      int idx = -1;
      for (int i = sz * 8 - 1; i >= 0; i--) if (x & (1ull << i)) { idx = i; break; }
      r = idx < 0 ? 0xffffffffull : (uint64_t)idx;
    }
    set(a[0], r);
    t->pc++; return;
  }
  if (base == "ex2" || base == "lg2" || base == "sqrt" || base == "rsqrt" || base == "tanh" ||
      base == "sin" || base == "cos" || base == "tan") {
    std::string ty = parts.back();
    double x = fval(a[1]);
    double r;
    if (base == "ex2") r = std::exp2(x);
    else if (base == "lg2") r = std::log2(x);
    else if (base == "sqrt") r = std::sqrt(x);
    else if (base == "rsqrt") r = 1.0 / std::sqrt(x);
    else if (base == "tanh") r = std::tanh(x);
    else if (base == "sin") r = std::sin(x);
    else if (base == "cos") r = std::cos(x);
    else r = std::tan(x);
    if (ty == "f32") set(a[0], f32Bits((float)r)); else set(a[0], f64Bits(r));
    t->pc++; return;
  }
  if (base == "cvta") {
    // address-space conversion: identity in the emulator's tagged model
    set(a[0], val(a[1]));
    t->pc++; return;
  }
  if (base == "nanosleep") { t->pc++; return; }
  if (base == "trap" || base == "brkpt") { t->status = DONE; return; }
  if (base == "ret") { t->status = DONE; return; }
  if (base == "call") throw std::runtime_error("device function calls are not supported by the emulator");
  throw std::runtime_error("unsupported instruction " + op);
}

}  // namespace

// ------------------------------ public API -------------------------------
ArchInfo archInfo(int sm) {
  switch (sm) {
    case 70: return {70, 96 * 1024, 96 * 1024, 65536, 1024, 32, "sm_70 (Volta)"};
    case 75: return {75, 64 * 1024, 64 * 1024, 65536, 1024, 32, "sm_75 (Turing)"};
    case 80: return {80, 164 * 1024, 163 * 1024, 65536, 1024, 32, "sm_80 (Ampere)"};
    case 86: return {86, 100 * 1024, 99 * 1024, 65536, 1024, 16, "sm_86 (Ampere)"};
    case 89: return {89, 100 * 1024, 99 * 1024, 65536, 1024, 24, "sm_89 (Ada)"};
    case 90: return {90, 228 * 1024, 227 * 1024, 65536, 1024, 32, "sm_90 (Hopper)"};
    default: return {89, 100 * 1024, 99 * 1024, 65536, 1024, 24, "sm_89 (Ada)"};
  }
}

Emulator::Emulator(int arch, size_t globalBytes, size_t constBytes)
    : impl(new Impl()), arch_(arch), globalBytes_(globalBytes), constBytes_(constBytes) {
  impl->arch = arch;
  impl->gmem.assign(globalBytes, 0);
  impl->cmem.assign(constBytes, 0);
}

Emulator::~Emulator() { delete impl; }

void Emulator::loadPTX(const std::string& text) {
  Parser p;
  p.text = text;
  p.parse();
  impl->mod = p.m;
  // assign global/const addresses
  impl->gbump = 256;
  impl->cbump = 0;
  for (auto& kv : impl->mod.globalSyms) {
    GlobSym& gs = kv.second;
    impl->gbump = (impl->gbump + gs.align - 1) / gs.align * gs.align;
    gs.addr = impl->gbump;
    impl->gbump += gs.size;
  }
  for (auto& kv : impl->mod.constSyms) {
    GlobSym& gs = kv.second;
    impl->cbump = (impl->cbump + gs.align - 1) / gs.align * gs.align;
    gs.addr = impl->cbump;
    impl->cbump += gs.size;
  }
  for (auto& pd : impl->mod.pending) {
    bool isC = pd.first.rfind("C:", 0) == 0;
    std::string name = pd.first.substr(2);
    auto& table = isC ? impl->mod.constSyms : impl->mod.globalSyms;
    auto it = table.find(name);
    if (it == table.end()) continue;
    uint8_t* dst = isC ? impl->cmem.data() + it->second.addr : impl->gmem.data() + it->second.addr;
    memcpy(dst, pd.second.data(), std::min((size_t)it->second.size, pd.second.size()));
  }
  bump_ = (impl->gbump + 255) / 256 * 256;
  err.clear();
}

void Emulator::loadPTXFile(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) { err = "cannot open " + path; return; }
  std::stringstream ss; ss << f.rdbuf();
  loadPTX(ss.str());
}

uint64_t Emulator::alloc(size_t bytes, size_t align) {
  bump_ = (bump_ + align - 1) / align * align;
  uint64_t a = bump_;
  bump_ += bytes;
  if (bump_ > globalBytes_) { err = "global memory exhausted"; }
  return a;
}
void Emulator::write(uint64_t addr, const void* src, size_t n) {
  if (addr + n > globalBytes_) { err = "write out of range"; return; }
  if (n) memcpy(impl->gmem.data() + addr, src, n);
}
void Emulator::read(uint64_t addr, void* dst, size_t n) {
  if (addr + n > globalBytes_) { err = "read out of range"; return; }
  if (n) memcpy(dst, impl->gmem.data() + addr, n);
}

RunStats Emulator::run(const std::string& kernel, int gx, int gy, int gz,
                       int bx, int by, int bz, int dynamicShared,
                       const std::vector<Arg>& args) {
  RunStats st;
  st.arch = arch_;
  st.archName = archInfo(arch_).name;
  auto it = impl->mod.funcs.find(kernel);
  if (it == impl->mod.funcs.end()) { err = "kernel not found: " + kernel; return st; }
  Func& F = it->second;
  if (bx <= 0 || by <= 0 || bz <= 0 || bx * by * bz > 1024) { err = "invalid block dims"; return st; }
  int sharedBytes = F.sharedSize + dynamicShared;
  ArchInfo ai = archInfo(arch_);
  if (sharedBytes > ai.sharedPerBlock) { err = "shared memory exceeds architecture limit"; return st; }
  uint64_t totalThreads = (uint64_t)gx * gy * gz * bx * by * bz;
  if (totalThreads > 200000) { err = "emulator thread cap (200000) exceeded"; return st; }
  if (args.size() > F.params.size()) { err = "too many kernel arguments"; return st; }

  st.blocks = (uint64_t)gx * gy * gz;
  st.threads = totalThreads;
  st.sharedBytes = sharedBytes;
  st.localBytesPerThread = F.localSize;
  st.warps = (bx * by * bz + 31) / 32;
  int warpsPerSM = 64;
  int byWarps = std::max(1, warpsPerSM / std::max(1, st.warps));
  int byShared = sharedBytes ? std::max(1, ai.sharedPerSM / sharedBytes) : ai.maxBlocksPerSM;
  int byThreads = std::max(1, 2048 / (bx * by * bz));
  st.blocksPerSM = std::min({byWarps, byShared, byThreads, ai.maxBlocksPerSM});

  // Param slots
  std::vector<uint64_t> params(F.params.size(), 0);
  for (size_t i = 0; i < args.size(); i++) {
    if (F.entry && i >= F.params.size()) break;
    size_t slot = (F.entry ? i : i + (F.retSlot >= 0 ? 1 : 0));
    if (slot >= params.size()) break;
    const Arg& a = args[i];
    switch (a.kind) {
      case Arg::I32: params[slot] = (uint64_t)(int64_t)(int32_t)a.i; break;
      case Arg::U32: params[slot] = (uint32_t)a.u; break;
      case Arg::I64: params[slot] = (uint64_t)a.i; break;
      case Arg::PTR: params[slot] = a.u; break;
      case Arg::U64: params[slot] = a.u; break;
      case Arg::F32: { float f = (float)a.f; uint32_t u; memcpy(&u, &f, 4); params[slot] = u; break; }
      case Arg::F64: { double d = a.f; uint64_t u; memcpy(&u, &d, 8); params[slot] = u; break; }
    }
  }

  if (getenv("EMU_TRACE")) {
    fprintf(stderr, "params:");
    for (size_t i = 0; i < params.size(); i++) fprintf(stderr, " %llu", (unsigned long long)params[i]);
    fprintf(stderr, "\n");
  }
  uint64_t executed = 0;
  g_local.clear();
  for (int z = 0; z < gz; z++)
  for (int y = 0; y < gy; y++)
  for (int x = 0; x < gx; x++) {
    Block B;
    B.fn = &F;
    B.gx = gx; B.gy = gy; B.gz = gz; B.bx = bx; B.by = by; B.bz = bz;
    B.bidx = x; B.bidy = y; B.bidz = z;
    B.shared.assign(std::max(1, sharedBytes), 0);
    B.params = params;
    int nThreads = bx * by * bz;
    B.localStride = std::max(1, F.localSize);
    B.threads.resize(nThreads);
    for (int i = 0; i < nThreads; i++) {
      Thread& t = B.threads[i];
      t.blk = &B;
      t.tid = i;
      t.lane = i % 32;
      t.warp = i / 32;
      t.localBase = (uint64_t)i * B.localStride;
      t.pc = 0;
      t.status = RUN;
      g_local[&t].data.assign(B.localStride + 1, 0);
    }
    // run block
    uint64_t steps = 0;
    while (true) {
      bool allDone = true;
      for (auto& t : B.threads) if (t.status != DONE) { allDone = false; break; }
      if (allDone) break;
      bool progress = false;
      for (auto& t : B.threads) {
        if (t.status != RUN) continue;
        Exec ex{impl, &B, &F, &t, arch_};
        while (t.status == RUN) {
          ex.step();
          executed++;
          if (++steps > LIMIT_INSTR) { err = "instruction limit exceeded"; return st; }
          if (t.status == RUN) {}  // keep stepping
          else break;
          if (impl->instrCount > LIMIT_INSTR) { err = "instruction limit exceeded"; return st; }
        }
        progress = true;
      }
      // block barrier?
      bool allBarrier = true;
      int nLive = 0;
      for (auto& t : B.threads) {
        if (t.status == DONE) continue;
        nLive++;
        if (t.status != BARRIER) { allBarrier = false; }
      }
      if (nLive > 0 && allBarrier) {
        for (auto& t : B.threads) {
          if (t.status == BARRIER) { t.status = RUN; t.pc++; }
        }
        progress = true;
      }
      // bar.red collective: all COLLECT kind BARRED
      bool allBarred = true;
      for (auto& t : B.threads) {
        if (t.status == DONE) continue;
        if (!(t.status == COLLECT && t.kind == C_BARRED)) allBarred = false;
      }
      if (nLive > 0 && allBarred) {
        uint32_t popc = 0; bool all = true, any = false;
        std::string op;
        for (auto& t : B.threads) {
          if (t.status != COLLECT) continue;
          op = t.bop;
          if (t.cpred) { popc++; any = true; } else all = false;
        }
        for (auto& t : B.threads) {
          if (t.status != COLLECT) continue;
          uint64_t r = 0;
          if (op == "popc") r = popc;
          else if (op == "and") r = all;
          else if (op == "or") r = any;
          t.status = RUN;
          t.pc++;
          char cls; int idx; regClass(t.cdst, cls, idx);
          if (idx >= 0) { if (cls == 'p') t.regs.p[idx] = (uint8_t)(r != 0); else t.regs.r[idx] = r; }
          if (!t.cpdst.empty()) { char c2; int i2; regClass(t.cpdst, c2, i2); if (i2 >= 0 && c2 == 'p') t.regs.p[i2] = (r != 0); }
        }
        progress = true;
      }
      // warp collectives
      int nWarp = (bx * by * bz + 31) / 32;
      for (int w = 0; w < nWarp; w++) {
        std::vector<Thread*> lanes;
        for (auto& t : B.threads) if (t.warp == w) lanes.push_back(&t);
        bool allCollect = true;
        int pc0 = -1, kind0 = -1;
        for (auto* t : lanes) {
          if (t->status == DONE) continue;
          if (t->status != COLLECT) { allCollect = false; break; }
          if (pc0 < 0) { pc0 = t->pc; kind0 = t->kind; }
          if (t->pc != pc0 || t->kind != kind0) { allCollect = false; break; }
        }
        if (!allCollect || pc0 < 0) continue;
        if (kind0 == C_SHFL) {
          std::map<int, uint32_t> vals;
          std::map<int, Thread*> byLane;
          for (auto* t : lanes) if (t->status == COLLECT) { vals[t->lane] = t->cval; byLane[t->lane] = t; }
          for (auto* t : lanes) {
            if (t->status != COLLECT) continue;
            int seg = t->lane & ~t->cclamp;
            int src = t->lane;
            if (t->ckind == "down") { src = t->lane + t->cdelta; if (src > seg + t->cclamp) src = t->lane; }
            else if (t->ckind == "up") { src = t->lane - t->cdelta; if (src < t->cclamp) src = t->lane; }
            else if (t->ckind == "bfly") src = t->lane ^ t->cdelta;
            else if (t->ckind == "idx") src = t->cdelta + seg;
            uint32_t v = vals.count(src) ? vals[src] : t->cval;
            t->status = RUN;
            t->pc++;
            char cls; int idx; regClass(t->cdst, cls, idx);
            if (idx >= 0) {
              if (cls == 'f') t->regs.f[idx] = v;
              else if (cls == 'r') t->regs.r[idx] = v;
              else t->regs.rd[idx] = v;
            }
          }
          progress = true;
        } else if (kind0 == C_VOTE) {
          uint32_t ballot = 0;
          bool allv = true, anyv = false;
          for (auto* t : lanes) if (t->status == COLLECT) {
            if (t->cpred && t->lane < 32) ballot |= 1u << t->lane;
            if (!t->cpred) allv = false; else anyv = true;
          }
          for (auto* t : lanes) {
            if (t->status != COLLECT) continue;
            uint64_t r = 0;
            if (t->ckind == "ballot") r = ballot;
            else if (t->ckind == "all") r = allv;
            else if (t->ckind == "any") r = anyv;
            t->status = RUN;
            t->pc++;
            char cls; int idx; regClass(t->cdst, cls, idx);
            if (idx >= 0) {
              if (cls == 'p') t->regs.p[idx] = (uint8_t)(r != 0);
              else t->regs.r[idx] = r;
            }
          }
          progress = true;
        }
      }
      if (!progress) {
        err = "deadlock (divergent barrier or warp collective)";
        st.instructions = executed;
        return st;
      }
    }
    g_local.clear();
  }
  st.instructions = executed;
  double warpsTotal = (double)st.warps * st.blocks;
  st.estCycles = warpsTotal > 0 ? executed / warpsTotal * 4.0 : 0;
  return st;
}

}  // namespace vpemu
