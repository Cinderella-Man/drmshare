#!/usr/bin/env python3
"""Tables from vllm_ab.py --suite runs: vsum.py <runs dir> <tag>. Files <tag>-<lib>-<gpus>-r<n>.txt (lib: pip, stock,
fork, bistock, bifork); one RESULT line per workload. Prints, per GPU set, each workload's rate by NCCL (range over
rounds), the fork against stock, and whether the batch-invariant answers of stock and the fork are identical."""
import glob, json, os, re, sys

runs, tag = sys.argv[1], sys.argv[2]
data = {}  # gpus -> lib -> workload -> [result]
for f in sorted(glob.glob(os.path.join(runs, f'{tag}-*-r*.txt'))):
    m = re.match(rf'{re.escape(tag)}-([a-z]+)-([0-9]+)-r[0-9]+\.txt$', os.path.basename(f))
    if not m:
        continue
    lib, gpus = m.groups()
    for line in open(f):
        if line.startswith('RESULT '):
            r = json.loads(line[7:])
            data.setdefault(gpus, {}).setdefault(lib, {}).setdefault(r['workload'], []).append(r)
metric = {'prefill': ('prompt_tokens_per_s', 'prefill, prompt tokens/s'),
          'decode32': ('generated_tokens_per_s', 'decode at batch 32, tokens/s'),
          'decode1': ('generated_tokens_per_s', 'decode, one stream, tokens/s'),
          'mixed': ('tokens_per_s', 'mixed (48 long prompts, 64 out), tokens/s')}
def rng(v):
    lo, hi = min(v), max(v)
    return f'{lo:,.0f}' if abs(hi - lo) < 0.5 else f'{lo:,.0f}-{hi:,.0f}'
for gpus, libs in sorted(data.items()):
    print(f'\n### GPUs {",".join(gpus)}\n')
    print("| workload | vLLM's NCCL | stock 2.32.6 | fork | fork vs stock |")
    print('|---|---|---|---|---|')
    for w, (key, label) in metric.items():
        cells, mids = [], {}
        for lib in ('pip', 'stock', 'fork'):
            v = [r[key] for r in libs.get(lib, {}).get(w, [])]
            cells.append(rng(v) if v else '')
            if v:
                mids[lib] = sum(v) / len(v)
        gain = f'{(mids["fork"] / mids["stock"] - 1) * 100:+.1f} %' if 'fork' in mids and 'stock' in mids else ''
        print(f'| {label} | ' + ' | '.join(cells) + f' | {gain} |')
    if 'bistock' in libs and 'bifork' in libs:
        same = []
        for w in metric:
            a = [r['answers_sha256'] for r in libs['bistock'].get(w, [])]
            b = [r['answers_sha256'] for r in libs['bifork'].get(w, [])]
            same.append(f'{w} {"identical" if a and a == b else "DIFFERENT"} ({a[0] if a else "-"})')
        print('\nBatch-invariant answers, stock vs fork: ' + '; '.join(same))
