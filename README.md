# VP MODA

**一个从零实现的 CUDA 兼容编译器，以及由它编译的 LLM 推理运行时。**

VP MODA 不依赖 Clang / LLVM / NVRTC：自己实现预处理器、词法分析、递归下降解析、类型系统、
语义检查与 PTX 代码生成，输出标准 PTX，由 NVIDIA 驱动 JIT 为 SASS 并在真实 GPU 上执行。
同一份 `.cu` 源码可以不作任何修改地分别交给 **VP MODA** 与 **nvcc** 编译，然后逐元素比对。

---

## 1. 交付内容

```
vpmoda/
├── bin/
│   ├── vpmoda          # 编译器：CUDA C++ -> PTX（Linux x86_64）
│   ├── vpmoda_llm      # LLM 推理引擎（PTX 已内嵌，单文件可执行）
│   └── vpmoda-emu      # 无 GPU 模拟器（PTX 解释执行 + 各代架构资源模型）
├── src/
│   ├── compiler/       # 编译器全部源码（lexer/preprocessor/parser/PTX codegen）
│   ├── emulator/       # 模拟器
│   ├── runtime/        # CUDA Driver API 封装
│   ├── llm/            # 推理引擎
│   ├── kernels/        # 供 VP MODA / nvcc 共同编译的 LLM kernels (.cu)
│   └── demo/           # Web 演示服务 + 界面 + 纯 Python tokenizer
├── demo/               # 可直接运行的演示（server.py / index.html / tokenizer.py）
├── kernels/            # 预生成的 llm_kernels.ptx / .cubin
├── models/
│   ├── qwen/           # config.json / tokenizer.json（已附带）
│   └── fetch_model.sh  # 下载并转换成 qwen_vpm.bin（约 1.9 GB）
├── reports/            # 功能 / 性能测试报告（Markdown + JSON + 原始日志）
├── screenshots/        # 演示界面截图
├── tests/              # 差分测试、微基准、模拟器一致性测试
├── tools/              # 模型转换、报告生成、基准脚本
├── Makefile
├── start_demo.sh       # 启动 Web 演示
└── run_tests.sh        # 一条命令复现全部验证
```

## 2. 快速体验

### 2.1 命令行

从其他系统复制到 Linux 后先赋予执行权限：

```bash
chmod +x bin/* start_demo.sh run_tests.sh models/fetch_model.sh
```

```bash
./bin/vpmoda --help
./bin/vpmoda --arch=sm_89 -o llm_kernels.ptx src/kernels/llm_kernels.cu
./bin/vpmoda-emu --help
./bin/vpmoda_llm --model models/qwen_vpm.bin --ids 9707,11 --max 32
```

LLM 权重未随包分发（第三方模型，约 1.9 GB）。首次运行：

```bash
cd models && ./fetch_model.sh     # 下载 Qwen2.5-0.5B-Instruct 并转换为 vpm 格式
```

## 3. 实测结果（RTX 4070 Ti，12 GB，sm_89）

| 项目 | 结果 |
|---|---|
| LLM 解码吞吐（VP MODA） | **81.6 tok/s** |
| LLM 解码吞吐（nvcc，同源码） | 83.6 tok/s |
| 相对 nvcc | **97.6%** |
| Prefill 吞吐 | 116 tok/s（nvcc 122） |
| 17 个 kernel 与 nvcc 逐元素比对 | **17/17 通过** |
| 151,936 维 logits vs HuggingFace fp32 | max abs Δ = 4.77e-5，cosine = 0.99999994，top-5 一致 |
| 贪心续写 vs HuggingFace | 24/24 token 完全一致 |
| 模拟器 sm_70/75/80/86/89 | 每个架构 **45/45** 通过 |
| PTX 目标 sm_70/75/80/86/89 的 JIT 执行 | 套件 18/18、LLM 套件全部通过 |

逐 kernel 性能、误差明细见 `reports/性能测试报告.md`、`reports/功能测试报告.md`。

## 4. 架构

```
 CUDA C++ (.cu)
      │
      ▼
 ┌────────────────────────────── VP MODA frontend ──────────────────────────────┐
 │ 预处理器 → 词法分析 → 递归下降解析器 → 类型/作用域检查 → PTX 代码生成         │
 │ 自有实现：地址空间跟踪、虚拟寄存器、结构体/数组布局、warp/atomic 内建函数     │
 └──────────────────────────────────┬───────────────────────────────────────────┘
                                    ▼
                         PTX 8.0 (.target sm_XX)
                          │                    │
                          ▼                    ▼
                  CUDA Driver JIT       VP MODA emulator
                  （真实 GPU 执行）      （PTX 解释器 + 各代资源模型）
```

* **前端**：C++17，约 4.5k 行；支持指针/数组/结构体、半精度/双精度、共享内存、warp shuffle/ballot、
  原子操作、`__ldg`、数学函数、设备函数、模板外的常用 CUDA 语法。
* **后端**：直接生成 PTX。PTX 是 CUDA 的公开 ISA 接口；`ptxas`/驱动 JIT 是 NVIDIA 运行时的一部分，
  不是开源编译器。VP MODA 不使用 Clang、LLVM、NVRTC。
* **模拟器**：解释执行同一份 PTX，带 `sm_70/75/80/86/89` 的共享内存、寄存器、block 上限模型，
  可在无 GPU 环境完成功能验证。
* **LLM**：Qwen2 架构 fp32 推理；GEMV（warp-per-row）、RMSNorm、RoPE、单 token KV-cache attention、
  SwiGLU 等 kernel 全部由 VP MODA 编译；与 nvcc 版本共用同一 C++ 引擎与同一份 kernel 源码。

## 5. 多代 GPU 支持说明（如实陈述）

VP MODA 可生成 `sm_70 / sm_75 / sm_80 / sm_86 / sm_89` 的 PTX。当前环境只提供了一张
Ada 架构的 RTX 4070 Ti（sm_89），没有物理上的 Volta/Turing/Ampere 设备，因此：

* **真实硬件实测**：sm_89（全部 17 个 kernel、LLM 端到端、模拟器）；
* **GPU 上真实执行**：把 sm_70/75/80/86/89 的 PTX 模块交给驱动 JIT，在 sm_89 上运行并逐项通过；
* **各代架构语义验证**：模拟器按每代资源模型执行 45 项测试。

报告不会把后两者伪称为“在对应物理显卡上运行”。如果提供对应硬件，`bin/vpmoda --arch=sm_75` 生成的
模块可直接在该设备上加载执行。

## 6. 限制

* 后端输出 PTX，最终指令选择/调度由 NVIDIA 驱动完成（与 nvcc 相同的最后一公里）。
* 不支持：`printf`、内联 PTX/asm、`switch`/`goto`、纹理/表面、动态并行、递归、C++ 模板与异常、
  完整的 `__half2` 向量运算、opt-in 动态共享内存声明。
* 双精度超越函数在内部以单精度近似实现（文档中标注）。
* 编译器优化以正确性优先：没有激进的循环展开/寄存器化，因此个别 kernel（attention、局部数组）
  比 nvcc 慢；LLM 热路径 GEMV 已手工展开，整体达到 nvcc 的 97.6%。

## 7. 复现

校验交付完整性（可选）：

```bash
cd vpmoda && sha256sum -c SHA256SUMS
```

```bash
cd vpmoda
make -j$(nproc)              # 编译 vpmoda + vpmoda_llm（需要 nvcc 生成对比用 cubin）
make vpmoda-emu
./run_tests.sh               # 差分测试 + 模拟器 + 微基准 + LLM 基准
```

详细步骤见 `构建说明.md`，命令行参考见 `用户手册.md`，竞品与设计取舍见 `对标分析.md`。
