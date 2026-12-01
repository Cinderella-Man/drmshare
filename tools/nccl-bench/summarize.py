#!/usr/bin/env python3
"""Tables from bench.sh logs: summarize.py <runs dir> <tag> [sizes]. One table per GPU set; a row per build/setting and
layout, small sizes as time per all-reduce (us), large ones as busbw (GB/s); rounds merged as min-max. A row is marked
when any size had wrong elements or the run did not exit 0."""
import glob, os, re, sys
from collections import defaultdict

runs, tag = sys.argv[1], sys.argv[2]
sizes = [int(x) for x in sys.argv[3].split(',')] if len(sys.argv) > 3 else [8, 65536, 1048576, 4194304, 16777216, 67108864, 268435456]
def fmt_size(b):
    for u, k in (('GiB', 1 << 30), ('MiB', 1 << 20), ('KiB', 1 << 10)):
        if b >= k: return f'{b // k} {u}'
    return f'{b} B'
data = defaultdict(lambda: defaultdict(list))  # (gpus, cfg, layout) -> size -> [(us, busbw)]
status = defaultdict(list)
trans = {}
for f in sorted(glob.glob(os.path.join(runs, f'{tag}-*.txt'))):
    name = os.path.basename(f)[:-4]
    m = re.match(rf'{re.escape(tag)}-(.+)-(\d+)-([SP])-r(\d+)$', name)
    if not m: continue
    cfg, gpus, lay, rnd = m.groups()
    key = (gpus, cfg, lay)
    ok = True
    for line in open(f, errors='replace'):
        p = line.split()
        if len(p) == 7 and p[0].isdigit():
            b, us, bw, wrong = int(p[0]), float(p[3]), float(p[5]), p[6]
            # with 3 ranks ncclmp trims each size to a multiple of 3 elements: file it under the nearest asked size
            near = min(sizes, key=lambda x: abs(x - b))
            if abs(near - b) <= max(16, near // 100): data[key][near].append((us, bw))
            if wrong not in ('0', '-'): ok = False
        if line.startswith('# exit') and line.split()[2] != '0': ok = False
        if line.startswith('# transports:'): trans[key] = line.split(':', 1)[1].strip()
    status[key].append(ok)
def rng(v, d=2):
    lo, hi = min(v), max(v)
    return f'{lo:.{d}f}' if abs(hi - lo) < 10 ** -d else f'{lo:.{d}f}-{hi:.{d}f}'
order = ['stock', 'p2p', 'fork', 'write', 'auto', 'mix', 'alldrm']
names = {'stock': 'stock NCCL (host memory)', 'fork': 'fork, two lanes (VRAMShare)', 'mix': 'fork, two lanes + mix 1:3, 4 ch',
         'alldrm': 'fork, every size card to card', 'p2p': 'stock NCCL, CUDA P2P',
         'write': 'fork, write mode (NCCL_VRAMSHARE_AUTO_PULL=0)', 'auto': 'fork, automatic read/write choice'}
for gpus in sorted({k[0] for k in data}, key=lambda g: (len(g), g)):
    print(f'\n### GPUs {",".join(gpus)}\n')
    hdr = '| build, setting | process | ' + ' | '.join(fmt_size(s) + (' (us)' if s < 4194304 else ' (GB/s)') for s in sizes) + ' | checked |'
    print(hdr)
    print('|' + '---|' * (len(sizes) + 3))
    keys = [k for k in data if k[0] == gpus]
    keys.sort(key=lambda k: (order.index(k[1]) if k[1] in order else 9, k[1], k[2]))
    for k in keys:
        cells = []
        for s in sizes:
            v = data[k].get(s)
            if not v: cells.append(''); continue
            cells.append(rng([x[0] for x in v], 1) if s < 4194304 else rng([x[1] for x in v]))
        okall = all(status[k])
        print(f'| {names.get(k[1], k[1])} | {"one" if k[2] == "S" else "per GPU"} | ' + ' | '.join(cells) +
              f' | {"0 wrong, " + str(len(status[k])) + " runs" if okall else "**WRONG or failed**"} |')
print('\nTransports (NCCL_DEBUG=INFO, connections per run):')
for k in sorted(trans): print(f'- {k[1]} {k[0]} -{k[2]}: {trans[k]}')
