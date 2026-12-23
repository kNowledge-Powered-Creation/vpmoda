# 模型文件

`qwen/` 中附带 Qwen2.5-0.5B-Instruct 的 `config.json`、`tokenizer.json` 与
`tokenizer_config.json`（用于演示的纯 Python tokenizer）。

权重 `qwen_vpm.bin` 未随包分发（约 1.9 GB）。运行：

```bash
cd delivery/models
./fetch_model.sh
```

该脚本下载 Qwen/Qwen2.5-0.5B-Instruct 的 safetensors，并按 `tools/convert_model.py`
转换为 VP MODA 的 fp32 格式。模型由阿里巴巴发布，许可证为 Apache-2.0。
