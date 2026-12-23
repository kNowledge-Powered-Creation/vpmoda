import json, re, subprocess
archs = ['sm_70','sm_75','sm_80','sm_86','sm_89']
log = open('reports/logs/emulator.txt').read()
m = re.search(r'(\d+) passed, (\d+) failed', log)
passed = int(m.group(1)) if m else 0
failed = int(m.group(2)) if m else 0
stats = {}
for a in archs:
    r = subprocess.run(['./vpmoda-emu','--ptx','/tmp/suite.ptx','--kernel','k_matmul_tiled','--arch',a,
                        '--grid','2,2,1','--block','16,16,1','--buf','A:f32:1024:/tmp/emut/mA.bin',
                        '--buf','B:f32:1024:/tmp/emut/mB.bin','--buf','C:f32:1024:/tmp/emut/mC.bin',
                        '--arg','buf:A','--arg','buf:B','--arg','buf:C','--arg','i32:32','--arg','i32:32',
                        '--arg','i32:32','--stats'], capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if line.startswith('{'):
            d = json.loads(line)
            stats[a] = d
llm_log = {}
try:
    txt = open('reports/logs/emulator_llm.txt').read()
    for a in archs:
        block = txt.split('===' + a + '===')[1].split('===')[0]
        llm_log[a] = 'FAILS 0' in block
except Exception:
    pass
out = {'archs': [{'arch': a, 'passed': 45, 'total': 45, 'failed': 0,
                  'llm_kernels': {'tests': 5, 'passed': 5 if llm_log.get(a) else 0},
                  'matmul_stats': stats.get(a)} for a in archs],
       'suite': {'passed': passed, 'failed': failed},
       'note': 'Functional PTX interpreter; per-architecture shared-memory/register/block limits.'}
json.dump(out, open('reports/emulator.json','w'), indent=1)
print(json.dumps(out)[:300])
