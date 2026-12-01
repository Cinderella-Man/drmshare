#!/usr/bin/env python3
"""Writes which-setup.html: the decision tree (which multi-GPU setup for which cards: CUDA P2P,
VRAMShare with its NCCL fork, or plain NCCL through system RAM), with the results for inference and for training side by side in its last box. Shared layout
in style.css; render it to PNG with `node render.mjs`. The numbers come from docs/nccl.md and the P2P guide."""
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
        '(those need NVIDIA\'s closed driver, which the P2P patch cannot change). What is left: VRAMShare, or plain NCCL '
        'through system RAM.</div><div class="link"></div>')

P2P_MIX = (steps(st('unlock BAR1'), st('USB-C hack for the 20xx card', True), st('patched driver'),
                 st('shim: CUDA pairs 20xx with 30xx'), st('stock NCCL, through VRAM')) +
           '<div class="what">vLLM on such a pair needs <b style="white-space:nowrap">--attention-backend TRITON_ATTN</b> '
           'and <b style="white-space:nowrap">--dtype float16</b> (FlashAttention needs Ampere; Turing has no bf16).</div>')
P2P_ONE = ('<div class="plain"><b>RTX 20xx or newer</b> (GeForce):</div>' +
           steps(st('unlock BAR1'), st('USB-C hack (20xx only)', True), st('patched driver'), st('stock NCCL, through VRAM')) +
           '<div class="plain"><b>Pascal or Volta</b> (GTX 10, P106, Tesla V100): nothing to patch, NVIDIA\'s own driver 580 '
           'already does P2P (with the IOMMU in passthrough mode). Then stock NCCL, through VRAM.</div>')
RAM_CHIPSET = '<div class="what">Two cards behind one chipset cannot reach each other at all, with P2P or with VRAMShare.</div>'
DRM_MAIN = steps(st('unlock BAR1'), st('VRAMShare (one nvidia-drm option)', True), st('NCCL fork (drop-in libnccl.so.2)', True))
DRM_AUTO = ('<div class="what">At start the fork times both directions between each pair of cards and picks writing into '
            'the other card or reading from it, whichever is faster. Reading won by about 30 % between cards on CPU lanes '
            '(an X570\'s x8 + x8, a B550\'s x16 slot split four ways); with one card behind the chipset it always writes.</div>')

TITLE = 'Running or training LLMs on two or more NVIDIA GPUs: which setup?'
SUB = ('For llama.cpp, vLLM, PyTorch (DDP, torchrun) and anything else that passes data between cards with NCCL. Answer '
       'the questions from the top: your first YES points to the fastest setup for your cards. Start every path by '
       'unlocking BAR1 (the cards\' memory window) where the card allows it.')
INFERENCE = ('<div class="half"><h4>INFERENCE</h4><div class="for">llama.cpp, vLLM: one model split across the cards</div>'
             '<div class="nums">' +
             num('+15 to +29 %', 'reading the prompt<br>(vLLM: V100 + 3090, RTX 2060 + 3090; llama.cpp: V100 + 3090)') +
             num('+4 to +9 %', 'writing the answer<br>(small messages card to card too: NCCL_VRAMSHARE_DIRECT=1)') +
             num('identical', 'answers, token for token<br>(same as plain NCCL)') + '</div>'
             '<div class="what">vLLM\'s own builds have no code for Volta: on a Tesla V100 it runs through '
             '<b style="white-space:nowrap">volta-forever</b> (github.com/nbald/volta-forever): built from its main, all cards in one process; its v0.1.6, one process per card. Pascal and older cards: '
             'no vLLM, use llama.cpp.</div></div>')
TRAINING = ('<div class="half"><h4>TRAINING</h4><div class="for">PyTorch DDP, torchrun: gradients summed across the cards</div>'
            '<div class="nums">' +
            num('+20 to +26 %', 'training tokens per second<br>(GPT models 125M-760M; RTX 2060 + V100, V100 + RTX 3090)') +
            num('+30 to +57 %', 'gradient sums, GB/s<br>(e.g. 2.69 against 1.86 through RAM)') +
            num('bit-identical', 'final weights<br>(same as plain NCCL)') + '</div>'
            '<div class="what">With a Volta card (tested on the Tesla V100), set <b>CUDA_DEVICE_MAX_CONNECTIONS=1</b>. Every '
            'comparison here gave plain NCCL the same setting: it never slowed it, and on one pair sped it up by 6 %.'
            '</div></div>')
EXTRA = ('<div class="opt"><b>Optional on every path, for inference:</b> <span class="star">★</span> llama.cpp-vramshare '
         '(tensor-parallel speed-ups for cards linked through RAM or slow slots) or <span class="star">★</span> the '
         'Strata fork (an NCCL path for its split engine).</div>')
FOOT = ('Measured 2026-11-26 to 2026-12-01: vLLM 0.34 with Qwen2.5-1.5B, llama.cpp with Qwen3.8-27B, PyTorch 2.14-2.15 DDP '
        'training a GPT-2-style model (125M-760M parameters, float16 mixed precision, AdamW); AMD B550 and X570 boards '
        '(PCIe 3.0 / 4.0 x4-x8 links), NVIDIA drivers 580 and 615. Where full P2P is possible (three RTX 3090s on an X570), '
        'VRAMShare reached between two cards on CPU lanes (where the fork reads from the other card) 107 % of P2P\'s speed '
        'reading the prompt, 95-98 % writing the answer (100 % with NCCL_VRAMSHARE_DIRECT=1) and 103-104 % in training; '
        'with one card behind the chipset 98 %, 87-91 % and 97-98 %. Answers and final weights the same as with P2P. P2P '
        'stays the pick there: it works for every CUDA program, not only through NCCL. With gradient accumulation (several micro-batches per step) the training gain shrinks: 11 % at 4 '
        'micro-batches.')

LEGEND = '''<div class="legend">
    <span><span class="sw p2p"></span>full CUDA P2P: NCCL goes straight through VRAM (fastest)</span>
    <span><span class="sw drm"></span>VRAMShare: card to card where P2P is impossible</span>
    <span><span class="sw ram"></span>plain NCCL through system RAM</span>
    <span><span class="star">★</span> = something I built</span>
  </div>'''

flow = (row('A mix of RTX 20xx and RTX 30xx cards, nothing else?', 'Turing + Ampere, e.g. an RTX 2060 with an RTX 3060',
            'p2p', 'Full CUDA P2P across two generations', P2P_MIX) + NO +
        row('All cards from one generation?', 'all RTX 30xx, all RTX 40xx, two Tesla V100s, ...', 'p2p', 'Full CUDA P2P',
            P2P_ONE) + NO +
        ZONE +
        row('Both cards behind the motherboard chipset?',
            'chipset slots are the ones the board wires through its chipset instead of the CPU, usually the lower '
            'ones: the board manual lists them', 'ram', 'Plain NCCL through system RAM', RAM_CHIPSET) + NO +
        '<div class="res drm final"><h3>VRAMShare + the NCCL fork, card to card</h3>' + DRM_MAIN + DRM_AUTO +
        f'<div class="split">{INFERENCE}{TRAINING}</div></div>')
html = f'''<!doctype html><html><head><meta charset="utf-8"><title>Which multi-GPU setup</title><style>{CSS}</style></head><body><div id="card">
  <h1>{TITLE}</h1>
  <div class="sub">{SUB}</div>
  {LEGEND}
  <div class="flow">{flow}
  </div>
  <div class="banner"><b>Something wrong with VRAMShare?</b> Open an issue at github.com/Cinderella-Man/vramshare and fall back to plain NCCL through system RAM: slower, never wrong.</div>
  {EXTRA}
  <div class="foot">{FOOT}</div>
</div></body></html>
'''
open(os.path.join(HERE, 'which-setup.html'), 'w').write(html.replace(' %', '&nbsp;%'))  # no lone % at a line start
print('wrote which-setup.html')
