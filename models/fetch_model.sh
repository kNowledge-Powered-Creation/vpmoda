#!/usr/bin/env bash
# Download Qwen2.5-0.5B-Instruct and convert to VP MODA's fp32 format.
set -e
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here"
mkdir -p qwen
base="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/resolve/main"
for f in config.json tokenizer.json tokenizer_config.json model.safetensors; do
  [ -f "qwen/$f" ] || curl -L --fail -o "qwen/$f" "$base/$f"
done
python3 ../tools/convert_model.py qwen qwen_vpm.bin 2048
echo "model ready: $here/qwen_vpm.bin"
