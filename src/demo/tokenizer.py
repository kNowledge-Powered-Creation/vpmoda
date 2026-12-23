"""Dependency-free Qwen2 byte-level BPE tokenizer (stdlib only)."""
import json, re, unicodedata

def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + \
         list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}

class QwenTokenizer:
    def __init__(self, tokenizer_json_path):
        with open(tokenizer_json_path, 'r', encoding='utf-8') as f:
            self.cfg = json.load(f)
        self.byte_enc = _bytes_to_unicode()
        self.byte_dec = {v: k for k, v in self.byte_enc.items()}
        self.vocab = self.cfg['model']['vocab']
        self.inv_vocab = {v: k for k, v in self.vocab.items()}
        for a in self.cfg.get('added_tokens', []):
            self.inv_vocab.setdefault(a['id'], a['content'])
        self.ranks = {}
        for i, m in enumerate(self.cfg['model']['merges']):
            a, b = m.split(' ') if isinstance(m, str) else m
            self.ranks[(a, b)] = i
        self.special = {}
        self.special_pat = None
        for a in self.cfg.get('added_tokens', []):
            self.special[a['content']] = a['id']
        pats = sorted(self.special.keys(), key=len, reverse=True)
        if pats:
            self.special_pat = re.compile('(' + '|'.join(re.escape(p) for p in pats) + ')')
        pat = self.cfg['pre_tokenizer']['pretokenizers'][0]['pattern']['Regex']
        pat = pat.replace(r'[^\r\n\p{L}\p{N}]', r'[^\r\n\w]')
        pat = pat.replace(r'[^\s\p{L}\p{N}]', r'[^\s\w]')
        pat = pat.replace(r'\p{L}+', r'[^\W\d_]+')
        pat = pat.replace(r'\p{N}', r'\d')
        self.split_re = re.compile(pat)

    def _bpe(self, token):
        word = list(token)
        if len(word) < 2:
            return word
        pairs = {}
        for i in range(len(word) - 1):
            pairs[(word[i], word[i + 1])] = 0
        while True:
            best = None
            bestrank = None
            for p in pairs:
                r = self.ranks.get(p)
                if r is not None and (bestrank is None or r < bestrank):
                    bestrank = r
                    best = p
            if best is None:
                break
            a, b = best
            new = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new.append(a + b)
                    i += 2
                else:
                    new.append(word[i])
                    i += 1
            word = new
            pairs = {}
            for i in range(len(word) - 1):
                pairs[(word[i], word[i + 1])] = 0
        return word

    def _encode_plain(self, text):
        ids = []
        for piece in self.split_re.findall(text):
            if not piece:
                continue
            # byte-level mapping
            bs = piece.encode('utf-8')
            chars = ''.join(self.byte_enc[b] for b in bs)
            for tok in self._bpe(chars):
                ids.append(self.vocab[tok])
        return ids

    def encode(self, text):
        text = unicodedata.normalize('NFC', text)
        ids = []
        if self.special_pat is None:
            return self._encode_plain(text)
        pos = 0
        for m in self.special_pat.finditer(text):
            if m.start() > pos:
                ids.extend(self._encode_plain(text[pos:m.start()]))
            ids.append(self.special[m.group(0)])
            pos = m.end()
        if pos < len(text):
            ids.extend(self._encode_plain(text[pos:]))
        return ids

    def decode(self, ids):
        out = []
        buf = bytearray()
        for i in ids:
            if i in self.inv_vocab:
                tok = self.inv_vocab[i]
                if tok in self.special:
                    if buf:
                        out.append(buf.decode('utf-8', errors='replace'))
                        buf = bytearray()
                    out.append(tok)
                else:
                    for ch in tok:
                        buf.append(self.byte_dec.get(ch, ord('?')))
            elif i in self.inv_vocab:
                pass
        if buf:
            out.append(buf.decode('utf-8', errors='replace'))
        return ''.join(out)

    def apply_chat_template(self, messages, add_generation_prompt=True):
        out = []
        if messages and messages[0].get('role') == 'system':
            out.append('<|im_start|>system\n' + messages[0]['content'] + '<|im_end|>\n')
            rest = messages[1:]
        else:
            out.append('<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n')
            rest = messages
        for m in rest:
            out.append('<|im_start|>' + m['role'] + '\n' + m['content'] + '<|im_end|>\n')
        if add_generation_prompt:
            out.append('<|im_start|>assistant\n')
        return ''.join(out)

class Detokenizer:
    """Incremental byte-level detokenizer for streaming output."""
    def __init__(self, tok):
        self.tok = tok
        self.buf = bytearray()

    def feed(self, id):
        tok = self.tok.inv_vocab.get(id)
        if tok is None:
            return ''
        if tok in self.tok.special:
            s = tok
            if self.buf:
                s = self.buf.decode('utf-8', errors='replace') + s
                self.buf = bytearray()
            return s
        for ch in tok:
            self.buf.append(self.tok.byte_dec[ch])
        return self.flush(False)

    def flush(self, final=True):
        if not self.buf:
            return ''
        try:
            s = self.buf.decode('utf-8')
            self.buf = bytearray()
            return s
        except UnicodeDecodeError as e:
            if final or e.start < len(self.buf) - 3:
                s = self.buf.decode('utf-8', errors='replace')
                self.buf = bytearray()
                return s
            s = self.buf[:e.start].decode('utf-8', errors='replace')
            self.buf = self.buf[e.start:]
            return s
