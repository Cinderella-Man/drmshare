#!/usr/bin/env python3
"""Writes inference.html and training.html: the same decision tree (which multi-GPU setup for which cards: CUDA P2P,
DRMShare with its NCCL fork, or plain NCCL through system RAM), with the results each reader cares about. Shared layout
in style.css; render both to PNG with `node render.mjs`. The numbers come from docs/nccl.md and the P2P guide."""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
CSS = open(os.path.join(HERE, 'style.css')).read()


def st(text, mine=False):
    return f'<span class="st{" mine" if mine else ""}">{"★ " if mine else ""}{text}</span>'


ARROW = '<span class="arrowr">→</span>'


def steps(*items):
    return '<div class="steps">' + ARROW.join(items) + '</div>'


def num(v, label, same=False):
    return f'<div class="num"><div class="v{" same" if same else ""}">{v}</div><div class="l">{label}</div></div>'


def row(q, small, kind, title, body, yes='YES', qstyle='', last=False):
    return f'''
    <div class="row{" last" if last else ""}">
      <div class="qcol"><div class="q"{qstyle}>{q}<small{' style="color:#3b5680"' if qstyle else ''}>{small}</small></div><div class="line"></div></div>
      <div class="yes">{yes}</div>
      <div class="res {kind}"><h3>{title}</h3>{body}</div>
    </div>'''


NO = '<div class="no"><span>NO</span></div><div class="gap"></div>'
ZONE = ('<div class="zone"><b>From here on, CUDA P2P is impossible for your cards:</b> they are from two different '
        'generations (other than RTX 20xx + 30xx), or a Volta (Tesla V100, Titan V), Pascal or Maxwell card sits next to a newer one '
        '(those need NVIDIA\'s closed driver, which the P2P patch cannot change). What is left: DRMShare, or plain NCCL '
        'through system RAM.</div><div class="link"></div>')

P2P_MIX = steps(st('unlock BAR1'), st('USB-C hack for the 20xx card', True), st('patched driver'),
                st('shim: CUDA pairs 20xx with 30xx', True), st('stock NCCL, through VRAM'))
P2P_ONE = ('<div class="plain"><b>RTX 20xx or newer</b> (GeForce):</div>' +
           steps(st('unlock BAR1'), st('USB-C hack (20xx only)', True), st('patched driver'), st('stock NCCL, through VRAM')) +
           '<div class="plain"><b>Pascal or Volta</b> (GTX 10, P106, Tesla V100): nothing to patch, NVIDIA\'s own driver 580 '
           'already does P2P (with the IOMMU in passthrough mode). Then stock NCCL, through VRAM.</div>')
RAM_CHIPSET = '<div class="what">Two cards behind one chipset cannot reach each other at all, with P2P or with DRMShare.</div>'
DRM_MAIN = steps(st('unlock BAR1'), st('DRMShare (one nvidia-drm option)', True), st('NCCL fork (drop-in libnccl.so.2)', True))
DRM_AUTO = ('<div class="what">At start the fork times both directions between each pair of cards and picks writing into '
            'the other card or reading from it, whichever is faster. Reading won by about 30 % between cards on CPU lanes '
            '(an X570\'s x8 + x8, a B550\'s x16 slot split four ways); it is never used through a chipset.</div>')

PAGES = {
    'inference': dict(
        title='Running one LLM on two or more NVIDIA GPUs: which setup?',
        sub='For llama.cpp, vLLM and other engines that split one model across cards (tensor parallelism) and pass data '
            'between them with NCCL. Answer the questions from the top: your first YES points to the fastest setup for '
            'your cards; three NOs lead to the box at the bottom. Start every path by unlocking BAR1 (the cards\' memory window) where the card allows it.',
        main_nums=(num('+17 to +29 %', 'reading the prompt<br>(vLLM: RTX 2060 + 3090; llama.cpp: V100 + 3090)') +
                   num('same speed', 'writing the answer<br>(its small messages still go through RAM)', same=True) +
                   num('identical', 'answers, token for token<br>(same as plain NCCL)')),
        main_note='vLLM cannot run on Volta cards such as the Tesla V100 (its CUDA 13 build dropped Volta); on an RTX 20xx + 30xx pair it needs '
                  '<b style="white-space:nowrap">--attention-backend TRITON_ATTN</b> and <b style="white-space:nowrap">--dtype float16</b>.',
        extra=('<div class="opt"><b>Optional on every path:</b> <span class="star">★</span> llama.cpp-drmshare '
               '(tensor-parallel speed-ups for cards linked through RAM or slow slots) or <span class="star">★</span> the '
               'Strata fork (an NCCL path for its split engine).</div>'),
        foot='Measured 2026-11-26 to 2026-11-29: vLLM 0.34 with Qwen2.5-1.5B, llama.cpp with Qwen3.8-27B; AMD B550 and '
             'X570 boards (PCIe 3.0 / 4.0 x4-x8 links), NVIDIA drivers 580 and 615. Where full P2P is possible (three RTX '
             '3090s on an X570), DRMShare read the prompt at 107 % of P2P\'s speed and wrote the answer at 95-98 % between two '
             'cards on CPU lanes (where the fork reads from the other card), and at 98 % and 87-91 % with one card behind the '
             'chipset; answers token for token the same. P2P stays the pick there: the answer comes out faster.',
    ),
    'training': dict(
        title='Training on two or more NVIDIA GPUs: which setup?',
        sub='For PyTorch (DDP, torchrun) and anything else that sums gradients across cards with NCCL. Answer the '
            'questions from the top: your first YES points to the fastest setup for your cards; three NOs lead to the box '
            'at the bottom. Start every path by unlocking BAR1 (the cards\' memory window) where the card allows it.',
        main_nums=(num('+20 to +26 %', 'training tokens per second<br>(GPT models 125M-760M; RTX 2060 + V100, V100 + RTX 3090)') +
                   num('+30 to +57 %', 'gradient sums, GB/s<br>(e.g. 2.69 against 1.86 through RAM)') +
                   num('bit-identical', 'final weights<br>(same as plain NCCL)')),
        main_note='With a Volta card (tested on the Tesla V100), set <b>CUDA_DEVICE_MAX_CONNECTIONS=1</b>. Every comparison here gave plain NCCL the '
                  'same setting: it never slowed it, and on one pair sped it up by 6 %.',
        extra='',
        foot='Measured 2026-11-28 to 2026-11-29: PyTorch 2.14-2.15 DDP, a GPT-2-style model (125M-760M parameters, float16 '
             'mixed precision, AdamW), AMD B550 and X570 boards (PCIe 3.0 / 4.0 x4-x8 links), NVIDIA drivers 580 and 615. '
             'Where full P2P is possible (three RTX 3090s on an X570), DRMShare trained at 103-104 % of P2P\'s speed between two '
             'cards on CPU lanes (where the fork reads from the other card) and at 97-98 % with one card behind the chipset, '
             'final weights bit-identical to P2P\'s. '
             'With gradient accumulation (several micro-batches per step) the gain shrinks: 11 % at 4 micro-batches.',
    ),
}

LEGEND = '''<div class="legend">
    <span><span class="sw p2p"></span>full CUDA P2P: NCCL goes straight through VRAM (fastest)</span>
    <span><span class="sw drm"></span>DRMShare: card to card where P2P is impossible</span>
    <span><span class="sw ram"></span>plain NCCL through system RAM</span>
    <span><span class="star">★</span> = something I built</span>
  </div>'''

for name, p in PAGES.items():
    flow = (row('A mix of RTX 20xx and RTX 30xx cards, nothing else?', 'Turing + Ampere, e.g. an RTX 2060 with an RTX 3060',
                'p2p', 'Full CUDA P2P across two generations', P2P_MIX) + NO +
            row('All cards from one generation?', 'all RTX 30xx, all RTX 40xx, two Tesla V100s, ...', 'p2p', 'Full CUDA P2P',
                P2P_ONE) + NO +
            ZONE +
            row('Both cards behind the motherboard chipset?',
                'chipset slots are the ones the board wires through its chipset instead of the CPU, usually the lower '
                'ones: the board manual lists them', 'ram', 'Plain NCCL through system RAM', RAM_CHIPSET) + NO +
            '<div class="res drm final"><h3>DRMShare + the NCCL fork, card to card</h3>' + DRM_MAIN + DRM_AUTO +
            f'<div class="nums">{p["main_nums"]}</div><div class="what">{p["main_note"]}</div></div>')
    html = f'''<!doctype html><html><head><meta charset="utf-8"><title>Which multi-GPU setup: {name}</title><style>{CSS}</style></head><body><div id="card">
  <h1>{p["title"]}</h1>
  <div class="sub">{p["sub"]}</div>
  {LEGEND}
  <div class="flow">{flow}
  </div>
  <div class="banner"><b>Something wrong with DRMShare?</b> Open an issue at github.com/Cinderella-Man/drmshare and fall back to plain NCCL through system RAM: slower, never wrong.</div>
  {p["extra"]}
  <div class="foot">{p["foot"]}</div>
</div></body></html>
'''
    open(os.path.join(HERE, f'{name}.html'), 'w').write(html)
    print('wrote', name + '.html')
