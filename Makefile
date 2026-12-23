# VP MODA build
CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wno-unused-variable -Wno-unused-parameter
LDFLAGS ?=

SRC := src/compiler/lexer.cpp src/compiler/types.cpp src/compiler/parser.cpp \
       src/compiler/parser_expr.cpp src/compiler/parser_stmt.cpp src/compiler/parser_decl.cpp \
       src/compiler/ptxgen.cpp src/compiler/main.cpp
OBJ := $(SRC:.cpp=.o)

ARCH ?= 89

all: vpmoda vpmoda_llm

vpmoda: $(OBJ)
	$(CXX) $(CXXFLAGS) -o $@ $(OBJ) $(LDFLAGS)

src/compiler/%.o: src/compiler/%.cpp
	$(CXX) $(CXXFLAGS) -Isrc/compiler -c $< -o $@

llm_kernels.ptx: src/kernels/llm_kernels.cu vpmoda
	./vpmoda --arch=sm_$(ARCH) -o $@ src/kernels/llm_kernels.cu

llm_kernels.cubin: src/kernels/llm_kernels.cu
	nvcc -cubin -arch=sm_$(ARCH) -o $@ src/kernels/llm_kernels.cu

build/llm_embed.cpp: llm_kernels.ptx llm_kernels.cubin tools/embed_kernels.py
	@mkdir -p build
	python3 tools/embed_kernels.py llm_kernels.ptx llm_kernels.cubin $@

vpmoda-emu: src/emulator/emu.cpp src/emulator/emu_main.cpp src/emulator/emu.h
	g++ -O2 -std=c++17 -Isrc/emulator -o $@ src/emulator/emu.cpp src/emulator/emu_main.cpp

vpmoda_llm: src/llm/vpmoda_llm.cpp build/llm_embed.cpp src/runtime/vpm.h
	g++ -O2 -std=c++17 -Isrc/compiler -Isrc/runtime -I/usr/local/cuda/include -o $@ src/llm/vpmoda_llm.cpp build/llm_embed.cpp -L/usr/lib/x86_64-linux-gnu -lcuda

clean:
	rm -f $(OBJ) vpmoda vpmoda_llm vpmoda-emu llm_kernels.ptx llm_kernels.cubin build/llm_embed.cpp

.PHONY: all clean
