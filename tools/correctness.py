#!/usr/bin/env python3
import json, os, subprocess, sys
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
sys.path.insert(0, 'src/demo')
from tokenizer import QwenTokenizer

out = {}
tok = QwenTokenizer('models/qwen/tokenizer.json')
ref = AutoTokenizer.from_pretrained('models/qwen')
texts = ["Hello, world!", "你好，世界！这是一个测试。", "def f(x):\n    return x**2  # code",
         "2 + 2 = 4", "I'm testing Qwen2.5 tokenizer.", "  spaces   and\ttabs\n\nnewlines",
         "emoji 😀🚀 and accents café", "Mitochondria is the powerhouse of the cell."]
tok_ok = 0
for t in texts:
    a = tok.encode(t); b = ref.encode(t)
    if a == b: tok_ok += 1
    else: print('tokenizer mismatch', repr(t), a, b)
msg = [{"role": "user", "content": "Hello, who are you?"}]
prompt = tok.apply_chat_template(msg)
ids = tok.encode(prompt)
ref_ids = ref.apply_chat_template(msg, add_generation_prompt=True, tokenize=True)
if hasattr(ref_ids, 'keys'): ref_ids = ref_ids['input_ids']
out['tokenizer'] = {"tests": len(texts), "matched": tok_ok, "prompt_match": ids == ref_ids,
                    "prompt_tokens": len(ids)}
print('tokenizer', out['tokenizer'])

model = AutoModelForCausalLM.from_pretrained('models/qwen', torch_dtype=torch.float32,
                                             low_cpu_mem_usage=True, attn_implementation="eager")
model.eval()
with torch.no_grad():
    logits = model(input_ids=torch.tensor([ids])).logits[0, -1].float().numpy()
subprocess.run(['./vpmoda_llm', '--model', 'models/qwen_vpm.bin', '--ids', ','.join(map(str, ids)),
                '--logits', '/tmp/ours_logits.bin'], check=True)
ours = np.fromfile('/tmp/ours_logits.bin', dtype=np.float32)
diff = np.abs(ours - logits)
out['logits_vs_hf'] = {"max_abs": float(diff.max()), "mean_abs": float(diff.mean()),
                       "cosine": float(np.dot(ours, logits) / (np.linalg.norm(ours) * np.linalg.norm(logits))),
                       "argmax_match": int(ours.argmax()) == int(logits.argmax()),
                       "top5_match": bool(np.array_equal(np.argsort(-ours)[:5], np.argsort(-logits)[:5])),
                       "vocab": int(ours.shape[0])}
print(out['logits_vs_hf'])

r = subprocess.run(['./vpmoda_llm', '--model', 'models/qwen_vpm.bin', '--ids', ','.join(map(str, ids)),
                    '--max', '24'], capture_output=True, text=True)
our_tokens = [int(l.split()[1]) for l in r.stdout.splitlines() if l.startswith('TOKEN')]
with torch.no_grad():
    gen = model.generate(input_ids=torch.tensor([ids]), max_new_tokens=24, do_sample=False,
                         pad_token_id=ref.eos_token_id)
hf_tokens = gen[0, len(ids):].tolist()
match = 0
for a, b in zip(our_tokens, hf_tokens):
    if a != b: break
    match += 1
out['greedy'] = {"vpmoda": our_tokens, "hf": hf_tokens, "prefix_match": match,
                 "full_match": our_tokens[:match] == hf_tokens[:match] and len(our_tokens) == len(hf_tokens)}
print('greedy prefix', match, 'lens', len(our_tokens), len(hf_tokens))
json.dump(out, open('reports/correctness.json', 'w'), indent=1)
