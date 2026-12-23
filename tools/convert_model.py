#!/usr/bin/env python3
"""Convert a HuggingFace Qwen2 safetensors checkpoint to VP MODA's fp32 format.

Format (little endian):
  magic "VPMMODA1"
  u32 version, vocab, hidden, layers, heads, kv_heads, head_dim, inter
  u32 max_seq, n_tensors
  f32 rms_eps, rope_theta
  repeated: u32 name_len, name, u32 ndim, dims..., u64 offset, u64 bytes
  u64 data_bytes
  data (256-byte aligned fp32 tensors)
"""
import json, os, struct, sys
import numpy as np


def load_safetensors(path):
    f = open(path, 'rb')
    n = struct.unpack('<Q', f.read(8))[0]
    header = json.loads(f.read(n))
    base = 8 + n
    return f, base, {k: v for k, v in header.items() if k != '__metadata__'}


def tensor(f, base, info):
    s, e = info['data_offsets']
    f.seek(base + s)
    raw = f.read(e - s)
    dt = info['dtype']
    shape = tuple(info['shape'])
    if dt == 'BF16':
        u = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32) << 16
        return u.view(np.float32).reshape(shape)
    if dt == 'F16':
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
    if dt == 'F32':
        return np.frombuffer(raw, dtype=np.float32).reshape(shape)
    raise ValueError('unsupported dtype ' + dt)


def main():
    if len(sys.argv) < 3:
        print('usage: convert_model.py <hf_dir> <out.bin> [max_seq]')
        return 2
    src, dst = sys.argv[1], sys.argv[2]
    max_seq = int(sys.argv[3]) if len(sys.argv) > 3 else 2048
    cfg = json.load(open(os.path.join(src, 'config.json')))
    f, base, st = load_safetensors(os.path.join(src, 'model.safetensors'))

    names = ['model.embed_tokens.weight']
    for i in range(cfg['num_hidden_layers']):
        p = f'model.layers.{i}.'
        names += [p + n for n in [
            'input_layernorm.weight', 'self_attn.q_proj.weight', 'self_attn.q_proj.bias',
            'self_attn.k_proj.weight', 'self_attn.k_proj.bias', 'self_attn.v_proj.weight',
            'self_attn.v_proj.bias', 'self_attn.o_proj.weight', 'post_attention_layernorm.weight',
            'mlp.gate_proj.weight', 'mlp.up_proj.weight', 'mlp.down_proj.weight']]
    names.append('model.norm.weight')
    if 'lm_head.weight' in st:
        names.append('lm_head.weight')

    arrays = [np.ascontiguousarray(tensor(f, base, st[n]), dtype=np.float32) for n in names]
    f.close()

    entries, off = [], 0
    for n, a in zip(names, arrays):
        entries.append((n, a.shape, off, a.nbytes))
        off = (off + a.nbytes + 255) // 256 * 256

    with open(dst, 'wb') as out:
        out.write(b'VPMMODA1')
        out.write(struct.pack('<IIIIIIII', 1, cfg['vocab_size'], cfg['hidden_size'],
                              cfg['num_hidden_layers'], cfg['num_attention_heads'],
                              cfg['num_key_value_heads'],
                              cfg.get('head_dim', cfg['hidden_size'] // cfg['num_attention_heads']),
                              cfg['intermediate_size']))
        out.write(struct.pack('<II', max_seq, len(entries)))
        out.write(struct.pack('<ff', float(cfg['rms_norm_eps']), float(cfg['rope_theta'])))
        for name, shape, o, nb in entries:
            nb_name = name.encode()
            out.write(struct.pack('<I', len(nb_name)) + nb_name)
            out.write(struct.pack('<I', len(shape)))
            for d in shape:
                out.write(struct.pack('<I', int(d)))
            out.write(struct.pack('<QQ', o, nb))
        out.write(struct.pack('<Q', off))
        written = 0
        for (name, shape, o, nb), a in zip(entries, arrays):
            if o < written:
                raise RuntimeError('layout error')
            out.write(b'\0' * (o - written))
            out.write(a.tobytes())
            written = o + nb
    print('wrote %s (%d tensors, %.1f MB)' % (dst, len(entries), os.path.getsize(dst) / 1e6))
    return 0


if __name__ == '__main__':
    sys.exit(main())
