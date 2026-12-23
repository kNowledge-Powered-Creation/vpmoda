// VP MODA compiler driver.
#include "parser.h"
#include "ptxgen.h"
#include <fstream>
#include <sstream>
#include <cstring>
#include <iostream>

static std::string baseName(const std::string& p) {
  size_t s = p.find_last_of("/\\");
  std::string b = s == std::string::npos ? p : p.substr(s + 1);
  size_t d = b.find_last_of('.');
  if (d != std::string::npos) b = b.substr(0, d);
  return b;
}

static void usage() {
  std::cout <<
"VP MODA - CUDA-compatible compiler\n"
"Usage: vpmoda [options] <source.cu>\n"
"  -o <file>              output PTX file (default: <source>.ptx)\n"
"  --arch=sm_XX           target architecture: sm_70 sm_75 sm_80 sm_86 sm_89 (default sm_89)\n"
"  --emit-meta=<file>     write kernel metadata JSON\n"
"  --include=<dir>        add include search directory (repeatable)\n"
"  -D<NAME>[=VAL]         predefine macro\n"
"  --verbose              print compilation statistics\n"
"  -v, --version          print version\n"
"  -h, --help             show this help\n";
}

int main(int argc, char** argv) {
  std::string input, output, metaPath;
  int arch = 89;
  bool verbose = false;
  std::vector<std::string> incDirs, defines;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "-h" || a == "--help") { usage(); return 0; }
    if (a == "-v" || a == "--version") {
      std::cout << "VP MODA 1.0.0 (CUDA-compatible compiler, PTX backend)\n";
      return 0;
    }
    if (a == "-o" && i + 1 < argc) { output = argv[++i]; continue; }
    if (a.rfind("--emit-meta=", 0) == 0) { metaPath = a.substr(12); continue; }
    if (a.rfind("--arch=", 0) == 0) {
      std::string v = a.substr(7);
      if (v.rfind("sm_", 0) == 0) v = v.substr(3);
      arch = atoi(v.c_str());
      continue;
    }
    if (a == "-arch" && i + 1 < argc) {
      std::string v = argv[++i];
      if (v.rfind("sm_", 0) == 0) v = v.substr(3);
      arch = atoi(v.c_str());
      continue;
    }
    if (a.rfind("--include=", 0) == 0) { incDirs.push_back(a.substr(10)); continue; }
    if (a == "-I" && i + 1 < argc) { incDirs.push_back(argv[++i]); continue; }
    if (a.rfind("-D", 0) == 0) {
      std::string d = a.substr(2);
      if (d.empty() && i + 1 < argc) d = argv[++i];
      defines.push_back(d);
      continue;
    }
    if (a == "--verbose") { verbose = true; continue; }
    if (a[0] == '-') { std::cerr << "vpmoda: unknown option " << a << "\n"; return 1; }
    if (!input.empty()) { std::cerr << "vpmoda: multiple input files\n"; return 1; }
    input = a;
  }
  if (input.empty()) { usage(); return 1; }
  if (output.empty()) output = baseName(input) + ".ptx";
  if (arch < 70 || arch > 90) {
    std::cerr << "vpmoda: unsupported architecture sm_" << arch << "\n";
    return 1;
  }
  try {
    std::string src = preprocessFile(input, arch, incDirs, defines);
    std::vector<Token> toks = lexSource(src, input);
    Parser parser(std::move(toks), input);
    Program prog = parser.parse();
    CGOptions opt;
    opt.arch = arch;
    opt.file = input;
    CodeGen cg(prog, opt);
    cg.generate();
    std::string ptx = cg.ptxText();
    std::ofstream f(output, std::ios::binary);
    if (!f) { std::cerr << "vpmoda: cannot write " << output << "\n"; return 1; }
    f << ptx;
    f.close();
    if (!metaPath.empty()) {
      std::ofstream m(metaPath, std::ios::binary);
      if (!m) { std::cerr << "vpmoda: cannot write " << metaPath << "\n"; return 1; }
      m << "{\n";
      m << "  \"compiler\": \"VP MODA 1.0.0\",\n";
      m << "  \"source\": \"" << input << "\",\n";
      m << "  \"arch\": \"sm_" << arch << "\",\n";
      m << "  \"ptxVersion\": \"8.0\",\n";
      int lines = 0, insts = 0;
      {
        std::stringstream ss(ptx);
        std::string ln;
        while (std::getline(ss, ln)) { lines++; }
      }
      m << "  \"ptxLines\": " << lines << ",\n";
      m << "  \"kernels\": [\n";
      auto& ks = cg.kernelMetas();
      for (size_t i = 0; i < ks.size(); i++) {
        m << "    {\"name\": \"" << ks[i].name << "\", \"staticShared\": " << ks[i].staticShared
          << ", \"dynamicShared\": " << ks[i].dynamicShared << ", \"params\": [";
        for (size_t j = 0; j < ks[i].params.size(); j++) {
          auto& p = ks[i].params[j];
          if (j) m << ", ";
          m << "{\"name\": \"" << p.name << "\", \"type\": \"" << p.type << "\", \"size\": "
            << p.size << ", \"isPtr\": " << (p.isPtr ? "true" : "false") << "}";
        }
        m << "]}";
        if (i + 1 < ks.size()) m << ",";
        m << "\n";
      }
      m << "  ]\n}\n";
    }
    if (verbose) {
      std::cerr << "vpmoda: " << input << " -> " << output << " (sm_" << arch << ")\n";
      std::cerr << "vpmoda: " << cg.kernelMetas().size() << " kernel(s)\n";
    }
    return 0;
  } catch (CompileError& e) {
    std::cerr << input << (e.line ? ":" + std::to_string(e.line) : std::string()) << ": error: " << e.msg << "\n";
    return 1;
  }
}
