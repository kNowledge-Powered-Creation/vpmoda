#!/usr/bin/env python3
import json, subprocess, sys, statistics, os
sys.path.insert(0, 'src/demo')
from tokenizer import QwenTokenizer

tok = QwenTokenizer('models/qwen/tokenizer.json')
prompt = tok.encode(tok.apply_chat_template([{"role":"user","content":"Explain in three sentences why memory bandwidth limits LLM decoding."}]))
idstr = ','.join(map(str, prompt))
max_new = int(sys.argv[1]) if len(sys.argv) > 1 else 128
out = {"prompt_tokens": len(prompt), "max_new": max_new, "runs": {}, "llm": {}}
for backend in ["vpmoda", "nvcc"]:
    runs = []
    for rep in range(4):
        r = subprocess.run(["./vpmoda_llm", "--model", "models/qwen_vpm.bin", "--backend", backend,
                            "--ids", idstr, "--max", str(max_new)], capture_output=True, text=True)
        stats = None
        for line in r.stdout.splitlines():
            if line.startswith("STATS "):
                stats = json.loads(line[6:])
        if not stats:
            print("failed", backend, r.stderr[-500:]); sys.exit(1)
        dec = stats["tokens"] * 1000.0 / max(1e-6, stats["ms"] - stats["prefill_ms"])
        pre = stats["prefill_tokens"] * 1000.0 / max(1e-6, stats["prefill_ms"])
        runs.append({"tokens": stats["tokens"], "ms": stats["ms"], "prefill_ms": stats["prefill_ms"],
                     "prefill_tokens": stats["prefill_tokens"], "decode_tps": dec, "prefill_tps": pre,
                     "kernels": stats["kernels_launched"]})
    runs.sort(key=lambda x: x["decode_tps"], reverse=True)
    best = runs[0]
    out["runs"][backend] = runs
    out["llm"][backend] = {"decode_tps": round(best["decode_tps"], 3),
                           "prefill_tps": round(best["prefill_tps"], 3),
                           "prefill_ms": round(best["prefill_ms"], 3),
                           "total_ms": round(best["ms"], 3), "tokens": best["tokens"]}
vp, nv = out["llm"]["vpmoda"], out["llm"]["nvcc"]
out["speedup_vs_nvcc"] = round(vp["decode_tps"] / nv["decode_tps"], 4) if nv["decode_tps"] else 0
json.dump(out, open("/tmp/llm_bench.json", "w"), indent=1)
print(json.dumps(out["llm"], indent=1), "ratio", out["speedup_vs_nvcc"])
