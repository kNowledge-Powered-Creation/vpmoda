#!/usr/bin/env python3
"""VP MODA demo service: streaming chat over the VP MODA-compiled LLM engine."""
import argparse, json, os, queue, re, subprocess, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tokenizer import QwenTokenizer, Detokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if not (os.path.isdir(os.path.join(ROOT, 'models')) or os.path.isdir(os.path.join(ROOT, 'bin'))):
    ROOT = os.path.dirname(ROOT)
UI_PATH = os.path.join(HERE, 'index.html')

def pick(*paths):
    for p in paths:
        if p and os.path.exists(p):
            return p
    return paths[0]

class Engine:
    def __init__(self, exe, model, backend):
        self.exe = exe
        self.model = model
        self.backend = backend
        self.proc = None
        self.lock = threading.Lock()
        self.status = {}
        self.start()

    def start(self):
        cmd = [self.exe, '--model', self.model, '--backend', self.backend]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.DEVNULL, text=True, bufsize=1)
        line = self.proc.stdout.readline()
        if not line.startswith('READY'):
            raise RuntimeError('engine failed to start: ' + line)
        self.status = json.loads(line[len('READY '):])

    def request(self, ids, max_tokens, temperature, top_k, top_p, seed):
        with self.lock:
            cmd = 'GEN %s %d %.4f %d %.4f %d\n' % (','.join(map(str, ids)), max_tokens,
                                                  temperature, top_k, top_p, seed)
            self.proc.stdin.write(cmd)
            self.proc.stdin.flush()
            t0 = time.time()
            first = None
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    break
                line = line.rstrip('\n')
                if line.startswith('TOKEN '):
                    if first is None:
                        first = time.time()
                    yield ('token', int(line.split()[1]), (first - t0) * 1000)
                elif line.startswith('STATS '):
                    stats = json.loads(line[6:])
                    stats['ttft_ms'] = (first - t0) * 1000 if first else 0
                    stats['wall_ms'] = (time.time() - t0) * 1000
                    yield ('stats', stats, 0)
                elif line.startswith('DONE'):
                    break
                elif line.startswith('ERROR'):
                    yield ('error', line[6:], 0)
                    break

    def profile(self, ids):
        with self.lock:
            self.proc.stdin.write('PROFILE %s\n' % ','.join(map(str, ids)))
            self.proc.stdin.flush()
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    return None
                if line.startswith('PROFILE '):
                    return json.loads(line[8:])

class App:
    def __init__(self, args):
        self.args = args
        self.tok = QwenTokenizer(args.tokenizer)
        self.engine = Engine(args.engine, args.model, args.backend)
        self.profile_cache = {}
        self.lock = threading.Lock()
        src_lines = 0
        try:
            with open(os.path.join(ROOT, 'src/kernels/llm_kernels.cu'), 'r', encoding='utf-8') as f:
                src_lines = sum(1 for _ in f)
        except Exception:
            pass
        self.status = {
            'engine': self.engine.status,
            'compiler': {'name': 'VP MODA', 'version': '1.0.0', 'backend': 'PTX (own frontend + codegen)',
                         'source_lines': src_lines},
            'model': {'name': 'Qwen2.5-0.5B-Instruct', 'params': '0.49B', 'precision': 'fp32',
                      'context': 2048},
            'started': time.time(),
        }
        self.refresh_profile()

    def refresh_profile(self):
        try:
            st = self.engine.profile([9707, 11, 879, 525, 498, 30])
            if st:
                self.profile_cache = st
        except Exception as e:
            print('profile failed', e, file=sys.stderr)

app = None
def get_app():
    return app

def report(name):
    p = os.path.join(ROOT, 'reports', name)
    try:
        with open(p, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        return None

class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.1'
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, ctype, body):
        if isinstance(body, str):
            body = body.encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split('?')[0]
        if path == '/' or path == '/index.html':
            try:
                with open(UI_PATH, 'rb') as f:
                    self._send(200, 'text/html; charset=utf-8', f.read())
            except Exception:
                self._send(500, 'text/plain', 'UI missing')
            return
        if path == '/api/status':
            s = dict(app.status)
            s['uptime'] = time.time() - app.status['started']
            s['profile'] = app.profile_cache
            s['reports'] = {
                'performance': report('performance.json'),
                'conformance': report('conformance.json'),
                'arch': report('arch_matrix.json'),
                'emulator': report('emulator.json'),
            }
            self._send(200, 'application/json', json.dumps(s))
            return
        if path == '/api/profile':
            app.refresh_profile()
            self._send(200, 'application/json', json.dumps(app.profile_cache))
            return
        if path == '/api/ptx':
            try:
                ptxpath = pick(os.path.join(ROOT, 'kernels/llm_kernels.ptx'), os.path.join(ROOT, 'llm_kernels.ptx'))
                with open(ptxpath, 'r', encoding='utf-8') as f:
                    lines = f.readlines()
                q = self.path.split('?')
                n = 80
                if len(q) > 1 and 'n=' in q[1]:
                    n = int(q[1].split('n=')[1].split('&')[0])
                self._send(200, 'text/plain; charset=utf-8', ''.join(lines[:n]))
            except Exception as e:
                self._send(404, 'text/plain', str(e))
            return
        if path == '/api/health':
            self._send(200, 'application/json', '{"ok":true}')
            return
        if path == '/api/demo':
            try:
                q = '用三句话解释为什么 GPU 显存带宽对 LLM 推理速度如此重要。'
                prompt = app.tok.apply_chat_template([{'role': 'user', 'content': q}])
                ids = app.tok.encode(prompt)
                detok = Detokenizer(app.tok)
                text = ''
                stats = None
                for kind, val, ttft in app.engine.request(ids, 160, 0.4, 40, 0.9, 7):
                    if kind == 'token':
                        if val in (151645, 151643):
                            continue
                        text += detok.feed(val)
                    elif kind == 'stats':
                        stats = val
                text += detok.flush(True)
                self._send(200, 'application/json', json.dumps({'question': q, 'text': text, 'stats': stats}, ensure_ascii=False))
            except Exception as e:
                self._send(500, 'application/json', json.dumps({'error': str(e)}, ensure_ascii=False))
            return
        self._send(404, 'text/plain', 'not found')

    def do_POST(self):
        if self.path.split('?')[0] != '/api/chat':
            self._send(404, 'text/plain', 'not found')
            return
        try:
            n = int(self.headers.get('Content-Length', '0'))
            req = json.loads(self.rfile.read(n) or b'{}')
        except Exception as e:
            self._send(400, 'application/json', json.dumps({'error': str(e)}))
            return
        messages = req.get('messages', [])
        if not messages:
            messages = [{'role': 'user', 'content': 'Hello'}]
        max_tokens = min(int(req.get('max_tokens', 512)), 1024)
        temperature = float(req.get('temperature', 0.7))
        top_k = int(req.get('top_k', 40))
        top_p = float(req.get('top_p', 0.9))
        seed = int(req.get('seed', 1))
        prompt = app.tok.apply_chat_template(messages)
        ids = app.tok.encode(prompt)
        if len(ids) > 1600:
            ids = ids[-1600:]
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
        self.send_header('Cache-Control', 'no-cache, no-transform')
        self.send_header('Connection', 'close')
        self.send_header('X-Accel-Buffering', 'no')
        self.end_headers()
        self.close_connection = True
        def send(obj):
            try:
                self.wfile.write(('data: ' + json.dumps(obj, ensure_ascii=False) + '\n\n').encode('utf-8'))
                self.wfile.flush()
            except Exception:
                pass
        send({'type': 'meta', 'prompt_tokens': len(ids), 'prompt': prompt, 'max_tokens': max_tokens})
        detok = Detokenizer(app.tok)
        produced = []
        stats = None
        t0 = time.time()
        try:
            for kind, val, ttft in app.engine.request(ids, max_tokens, temperature, top_k, top_p, seed):
                if kind == 'token':
                    produced.append(val)
                    if val in (151645, 151643, 151644):
                        continue
                    txt = detok.feed(val)
                    send({'type': 'token', 'id': val, 'text': txt, 'n': len(produced),
                          'elapsed_ms': (time.time() - t0) * 1000})
                elif kind == 'stats':
                    stats = val
                    e = dict(val)
                    dec_t = e.get('ms', 0) - e.get('prefill_ms', 0)
                    e['decode_tps'] = (e.get('tokens', 0) * 1000.0 / dec_t) if dec_t > 1 else 0
                    e['prefill_tps'] = (e.get('prefill_tokens', 0) * 1000.0 / e['prefill_ms']) if e.get('prefill_ms', 0) > 0 else 0
                    e['profile'] = app.profile_cache.get('profile', {})
                    send({'type': 'stats', 'stats': e})
                elif kind == 'error':
                    send({'type': 'error', 'message': val})
            tail = detok.flush(True)
            if tail:
                send({'type': 'token', 'id': -1, 'text': tail, 'n': len(produced), 'elapsed_ms': (time.time()-t0)*1000})
            send({'type': 'done', 'tokens': len(produced), 'ms': (time.time() - t0) * 1000,
                  'stats': stats})
        except Exception as e:
            send({'type': 'error', 'message': str(e)})

def main():
    global app
    ap = argparse.ArgumentParser()
    ap.add_argument('--host', default='0.0.0.0')
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--engine', default=pick(os.path.join(ROOT, 'bin/vpmoda_llm'), os.path.join(ROOT, 'vpmoda_llm')))
    ap.add_argument('--model', default=pick(os.path.join(ROOT, 'models/qwen_vpm.bin'), os.path.join(ROOT, 'models/qwen/model.bin')))
    ap.add_argument('--tokenizer', default=pick(os.path.join(ROOT, 'models/qwen/tokenizer.json')))
    ap.add_argument('--backend', default='vpmoda')
    args = ap.parse_args()
    app = App(args)
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    srv.daemon_threads = True
    print('VP MODA demo on http://%s:%d' % (args.host, args.port), flush=True)
    srv.serve_forever()

if __name__ == '__main__':
    main()
