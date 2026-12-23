# 第三方组件与许可

| 组件 | 用途 | 许可/说明 |
|---|---|---|
| Qwen2.5-0.5B-Instruct | 演示模型权重与 tokenizer | Apache-2.0（Alibaba） |
| NVIDIA CUDA Driver / ptxas | 在真实 GPU 上加载 PTX 并 JIT | NVIDIA 专有运行时，未修改、未重分发 |
| HuggingFace Transformers / PyTorch | 仅用于生成参考 logits 的测试脚本 | Apache-2.0 / BSD |
| numpy | 仅模型转换脚本 | BSD |

VP MODA 编译器、模拟器、推理引擎、Web 界面与 tokenizer 均为本项目的自研代码，
不使用 Clang、LLVM、NVRTC 或其他开源编译器框架。
