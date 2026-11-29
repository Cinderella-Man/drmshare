#!/usr/bin/env python3
"""Tables from train.sh runs: tsum.py <runs dir> <tag>. Files <tag>-t<model>-<setup>-<gpus>-r<n>.txt (setup: stock,
write, auto, or any other name) and <tag>-det-<setup>-<gpus>.txt. Prints training tokens per second per model and GPU
set (range over rounds), the fork's automatic choice against stock NCCL, and the deterministic runs' weights."""
import glob, os, re, sys

runs, tag = sys.argv[1], sys.argv[2]
train = {}
for f in glob.glob(os.path.join(runs, f'{tag}-t*-r*.txt')):
    m = re.match(rf'{re.escape(tag)}-t(\d+m)-([a-z0-9]+)-(\d+)-r\d+\.txt$', os.path.basename(f))
    t = m and re.search(r'^# [0-9.]+ ms per step, ([0-9,]+) training tokens/s', open(f).read(), re.M)
    if t:
        train.setdefault((m.group(3), m.group(1)), {}).setdefault(m.group(2), []).append(int(t.group(1).replace(',', '')))


def rng(v):
    return '' if not v else f'{min(v):,}' if min(v) == max(v) else f'{min(v):,}-{max(v):,}'


print('\ntraining tokens per second (all GPUs together)')
seen = {s for d in train.values() for s in d}
setups = [s for s in ('stock', 'write', 'auto') if s in seen] + sorted(seen - {'stock', 'write', 'auto'})
print('\n| GPUs, model | ' + ' | '.join(setups) + ' | auto against stock |')
print('|---' * (len(setups) + 2) + '|')
for (gpus, model), d in sorted(train.items()):
    st, a = d.get('stock'), d.get('auto')
    gain = f'{(sum(a) / len(a)) / (sum(st) / len(st)) * 100 - 100:+.1f} %' if st and a else ''
    print(f'| {",".join(gpus)}, {model} | ' + ' | '.join(rng(d.get(s, [])) for s in setups) + f' | {gain} |')
print()
for f in sorted(glob.glob(os.path.join(runs, f'{tag}-det-*.txt'))):
    h = re.search(r'sha256 ([0-9a-f]+); ranks agree: (\w+)', open(f).read())
    print(f'{os.path.basename(f)[:-4]}: weights {h.group(1)[:16] if h else "?"}, ranks agree: {h.group(2) if h else "?"}')
