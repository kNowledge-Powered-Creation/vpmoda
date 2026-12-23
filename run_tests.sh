#!/usr/bin/env bash
# Reproduce functional + performance evidence. Requires CUDA toolkit (nvcc) and the model.
set -e
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here"
make -j"$(nproc)" all vpmoda-emu 2>/dev/null || make -j"$(nproc)" all
./vpmoda -o /tmp/suite.ptx tests/kernels/suite.cu
nvcc -cubin -arch=sm_89 -o /tmp/suite_nv.cubin tests/kernels/suite.cu
./vpmoda -o /tmp/llm.ptx src/kernels/llm_kernels.cu
nvcc -cubin -arch=sm_89 -o /tmp/llm_nv.cubin src/kernels/llm_kernels.cu
g++ -O2 -std=c++17 -I/usr/local/cuda/include -Isrc/emulator -o /tmp/test_suite tests/test_suite.cpp src/emulator/emu.cpp -L/usr/lib/x86_64-linux-gnu -lcuda
g++ -O2 -std=c++17 -I/usr/local/cuda/include -o /tmp/test_llm tests/test_llm_kernels.cu.cpp -L/usr/lib/x86_64-linux-gnu -lcuda
g++ -O2 -std=c++17 -Isrc/emulator -o /tmp/test_emu tests/test_emu_suite.cpp src/emulator/emu.cpp
g++ -O2 -std=c++17 -I/usr/local/cuda/include -o /tmp/bench_kernels tests/bench_kernels.cpp -L/usr/lib/x86_64-linux-gnu -lcuda
/tmp/test_suite /tmp/suite.ptx /tmp/suite_nv.cubin
/tmp/test_llm /tmp/llm.ptx /tmp/llm_nv.cubin
/tmp/test_emu /tmp/suite.ptx
/tmp/bench_kernels /tmp/suite.ptx /tmp/suite_nv.cubin /tmp/llm.ptx /tmp/llm_nv.cubin
python3 tools/bench_llm.py 128
