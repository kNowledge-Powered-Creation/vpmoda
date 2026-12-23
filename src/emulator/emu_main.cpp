// vpmoda-emu: command line GPU emulator for VP MODA PTX.
#include "emu.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>
#include <algorithm>

struct CliBuffer {
  std::string name;
  std::string type;
  size_t count = 0;
  uint64_t addr = 0;
};

int main(int argc, char** argv) {
  std::string ptx, kernel, outPrefix;
  int gx = 1, gy = 1, gz = 1, bx = 1, by = 1, bz = 1;
  int arch = 75;
  int shared = 0;
  bool stats = false;
  std::vector<CliBuffer> bufs;
  std::vector<std::string> argSpecs;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto need = [&](const char* name) -> std::string {
      if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", name); exit(2); }
      return argv[++i];
    };
    if (a == "--ptx") ptx = need("--ptx");
    else if (a == "--kernel") kernel = need("--kernel");
    else if (a == "--arch") { std::string v = need("--arch"); if (v.rfind("sm_", 0) == 0) v = v.substr(3); arch = atoi(v.c_str()); }
    else if (a == "--grid") { if (sscanf(need("--grid").c_str(), "%d,%d,%d", &gx, &gy, &gz) < 1) return 2; }
    else if (a == "--block") { if (sscanf(need("--block").c_str(), "%d,%d,%d", &bx, &by, &bz) < 1) return 2; }
    else if (a == "--shared") shared = atoi(need("--shared").c_str());
    else if (a == "--stats") stats = true;
    else if (a == "--buf") {
      // name:type:count[:file]
      std::string spec = need("--buf");
      std::vector<std::string> p;
      size_t s = 0;
      while (true) {
        size_t c = spec.find(':', s);
        p.push_back(spec.substr(s, c == std::string::npos ? std::string::npos : c - s));
        if (c == std::string::npos) break;
        s = c + 1;
      }
      if (p.size() < 3) return 2;
      CliBuffer b;
      b.name = p[0]; b.type = p[1]; b.count = (size_t)strtoull(p[2].c_str(), nullptr, 0);
      b.addr = 0;
      bufs.push_back(b);
      if (p.size() >= 4 && !p[3].empty()) {
        // loaded later
      }
    } else if (a == "--arg") argSpecs.push_back(need("--arg"));
    else if (a == "--out") { std::string spec = need("--out"); (void)spec; }
    else if (a == "--help") {
      printf("vpmoda-emu --ptx file.ptx --kernel name --arch sm_75 --grid Gx,Gy,Gz --block Bx,By,Bz\n"
             "  --buf name:type:count[:file]  (type f32,i32,u32,f64; file optional init)\n"
             "  --arg i32:N | f32:X | u64:N | buf:name\n"
             "  --out name:file --shared N --stats\n");
      return 0;
    }
  }
  if (ptx.empty() || kernel.empty()) { fprintf(stderr, "need --ptx and --kernel\n"); return 2; }
  try {
    vpemu::Emulator emu(arch);
    emu.loadPTXFile(ptx);
    if (!emu.ok()) { fprintf(stderr, "load error: %s\n", emu.lastError().c_str()); return 1; }
    // allocate buffers
    std::map<std::string, size_t> nameIdx;
    for (size_t i = 0; i < bufs.size(); i++) nameIdx[bufs[i].name] = i;
    for (auto& b : bufs) {
      size_t esz = 4;
      if (b.type == "f64" || b.type == "i64" || b.type == "u64") esz = 8;
      if (b.type == "f16" || b.type == "i16" || b.type == "u16") esz = 2;
      if (b.type == "i8" || b.type == "u8") esz = 1;
      b.addr = emu.alloc(b.count * esz);
      if (getenv("EMU_TRACE")) fprintf(stderr, "buf %s addr=%llu\n", b.name.c_str(), (unsigned long long)b.addr);
    }
    // (re)read --buf file args from argv by scanning again for files
    {
      int ai = 1;
      int bi = 0;
      for (; ai < argc; ai++) {
        if (std::string(argv[ai]) == "--buf" && ai + 1 < argc) {
          std::string spec = argv[ai + 1];
          std::vector<std::string> p;
          size_t s = 0;
          while (true) {
            size_t c = spec.find(':', s);
            p.push_back(spec.substr(s, c == std::string::npos ? std::string::npos : c - s));
            if (c == std::string::npos) break;
            s = c + 1;
          }
          if (p.size() >= 4 && !p[3].empty() && bi < (int)bufs.size()) {
            std::ifstream f(p[3], std::ios::binary);
            if (!f) { fprintf(stderr, "cannot open %s\n", p[3].c_str()); return 2; }
            std::vector<uint8_t> data;
            f.seekg(0, std::ios::end); size_t n = f.tellg(); f.seekg(0);
            data.resize(n); f.read((char*)data.data(), n);
            size_t esz = 4;
            if (bufs[bi].type == "f64" || bufs[bi].type == "i64" || bufs[bi].type == "u64") esz = 8;
            if (bufs[bi].type == "f16" || bufs[bi].type == "i16" || bufs[bi].type == "u16") esz = 2;
            if (bufs[bi].type == "i8" || bufs[bi].type == "u8") esz = 1;
            if (n > bufs[bi].count * esz) n = bufs[bi].count * esz;
            emu.write(bufs[bi].addr, data.data(), n);
          }
          bi++;
          ai++;
        }
      }
    }
    std::vector<vpemu::Arg> args;
    for (auto& s : argSpecs) {
      size_t c = s.find(':');
      if (c == std::string::npos) return 2;
      std::string kind = s.substr(0, c), v = s.substr(c + 1);
      vpemu::Arg a;
      if (kind == "i32") { a.kind = vpemu::Arg::I32; a.i = strtoll(v.c_str(), nullptr, 0); }
      else if (kind == "u32") { a.kind = vpemu::Arg::U32; a.u = strtoull(v.c_str(), nullptr, 0); }
      else if (kind == "i64") { a.kind = vpemu::Arg::I64; a.i = strtoll(v.c_str(), nullptr, 0); }
      else if (kind == "u64") { a.kind = vpemu::Arg::U64; a.u = strtoull(v.c_str(), nullptr, 0); }
      else if (kind == "f32") { a.kind = vpemu::Arg::F32; a.f = strtod(v.c_str(), nullptr); }
      else if (kind == "f64") { a.kind = vpemu::Arg::F64; a.f = strtod(v.c_str(), nullptr); }
      else if (kind == "buf") {
        auto it = nameIdx.find(v);
        if (it == nameIdx.end()) { fprintf(stderr, "unknown buffer %s\n", v.c_str()); return 2; }
        a.kind = vpemu::Arg::PTR; a.u = bufs[it->second].addr;
      } else return 2;
      args.push_back(a);
    }
    auto st = emu.run(kernel, gx, gy, gz, bx, by, bz, shared, args);
    if (!emu.ok()) { fprintf(stderr, "emu error: %s\n", emu.lastError().c_str()); return 1; }
    // outputs
    {
      int ai = 1, bi = 0;
      for (; ai < argc; ai++) {
        if (std::string(argv[ai]) == "--buf") { bi++; ai++; }
        else if (std::string(argv[ai]) == "--out" && ai + 1 < argc) {
          std::string spec = argv[ai + 1];
          size_t c = spec.find(':');
          std::string n = spec.substr(0, c), f = spec.substr(c + 1);
          auto it = nameIdx.find(n);
          if (it == nameIdx.end()) { fprintf(stderr, "unknown out buffer %s\n", n.c_str()); return 2; }
          size_t esz = 4;
          if (bufs[it->second].type == "f64" || bufs[it->second].type == "i64" || bufs[it->second].type == "u64") esz = 8;
          if (bufs[it->second].type == "i8" || bufs[it->second].type == "u8") esz = 1;
          if (bufs[it->second].type == "f16" || bufs[it->second].type == "i16" || bufs[it->second].type == "u16") esz = 2;
          std::vector<uint8_t> data(bufs[it->second].count * esz);
          emu.read(bufs[it->second].addr, data.data(), data.size());
          std::ofstream of(f, std::ios::binary);
          of.write((char*)data.data(), data.size());
          ai += 1;
        }
      }
    }
    if (stats) {
      printf("{\"arch\":\"%s\",\"instructions\":%llu,\"blocks\":%llu,\"threads\":%llu,"
             "\"warps_per_block\":%d,\"blocks_per_sm\":%d,\"shared_bytes\":%d,"
             "\"local_bytes\":%d,\"est_cycles\":%.0f}\n",
             st.archName.c_str(), (unsigned long long)st.instructions, (unsigned long long)st.blocks,
             (unsigned long long)st.threads, st.warps, st.blocksPerSM, st.sharedBytes,
             st.localBytesPerThread, st.estCycles);
    }
    return 0;
  } catch (std::exception& e) {
    fprintf(stderr, "emu exception: %s\n", e.what());
    return 1;
  }
}
