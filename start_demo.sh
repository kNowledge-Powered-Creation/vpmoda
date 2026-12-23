#!/usr/bin/env bash
# Start the VP MODA web demo (OpenAI-style chat + compiler telemetry).
set -e
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here"
PORT="${PORT:-8000}"
exec python3 demo/server.py --host 0.0.0.0 --port "$PORT" \
  --engine bin/vpmoda_llm --model models/qwen_vpm.bin \
  --tokenizer models/qwen/tokenizer.json
