#!/usr/bin/env python3
"""GPT training under torchrun (PyTorch DDP), for timing NCCL builds on real LLM training.

A GPT-2-style decoder in plain PyTorch (no downloads): token + position embeddings, pre-norm blocks of causal
self-attention (scaled_dot_product_attention) and a 4x MLP, tied output head. Mixed precision in float16 with a
GradScaler (Tesla V100 and RTX 20xx have no bf16), fp32 master weights, AdamW. Each rank trains on its own fixed
synthetic token stream (seeded per rank). DDP all-reduces the fp32 gradients every optimizer step (25 MiB buckets).

Prints per step loss, then: ms per optimizer step, training tokens per second (all ranks), peak memory per rank, the
final weights' sha256 and whether every rank holds the same weights.

  torchrun --nproc_per_node=2 train_gpt.py [--model 350m|760m|125m] [--micro 4] [--seq 1024] [--accum 1]
          [--steps 30] [--warmup 5] [--deterministic]
  TRAIN_GPUS=1,2 picks the GPUs (PCI bus order with CUDA_DEVICE_ORDER=PCI_BUS_ID).

--accum N: N micro-batches per optimizer step, gradients synced only on the last (DDP no_sync), as real training
does to amortise communication. --deterministic: exact (math) attention and deterministic kernels, for comparing
weights between NCCL builds bit for bit; slower, use for correctness, not speed.
"""
import argparse
import hashlib
import math
import os
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

SIZES = {  # layers, width, heads: parameters with a 32k vocabulary
    '125m': (12, 768, 12),
    '350m': (24, 1024, 16),
    '760m': (24, 1536, 16),
}


class Block(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h = h
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc = nn.Linear(d, 4 * d)
        self.out = nn.Linear(4 * d, d)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=2)
        q, k, v = (z.view(b, t, self.h, d // self.h).transpose(1, 2) for z in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(b, t, d))
        return x + self.out(F.gelu(self.fc(self.ln2(x))))


class GPT(nn.Module):
    def __init__(self, layers, d, h, vocab, seq):
        super().__init__()
        self.tok = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(seq, d)
        self.blocks = nn.ModuleList(Block(d, h) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.tok.weight  # tied
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, idx):
        t = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(t, device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='350m', choices=sorted(SIZES))
    ap.add_argument('--vocab', type=int, default=32000)
    ap.add_argument('--seq', type=int, default=1024)
    ap.add_argument('--micro', type=int, default=4, help='sequences per micro-batch per rank')
    ap.add_argument('--accum', type=int, default=1)
    ap.add_argument('--steps', type=int, default=30)
    ap.add_argument('--warmup', type=int, default=5)
    ap.add_argument('--deterministic', action='store_true')
    a = ap.parse_args()

    rank, world, local = int(os.environ['RANK']), int(os.environ['WORLD_SIZE']), int(os.environ['LOCAL_RANK'])
    gpus = [int(x) for x in os.environ.get('TRAIN_GPUS', ','.join(map(str, range(world)))).split(',')]
    dev = torch.device('cuda', gpus[local])
    torch.cuda.set_device(dev)
    if a.deterministic:
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group('nccl', device_id=dev)

    torch.manual_seed(1234)
    layers, d, h = SIZES[a.model]
    model = GPT(layers, d, h, a.vocab, a.seq).to(dev)
    nparams = sum(p.numel() for p in model.parameters())
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[dev.index], gradient_as_bucket_view=True)
    opt = torch.optim.AdamW(ddp.parameters(), lr=3e-4, betas=(0.9, 0.95), weight_decay=0.1, fused=False, foreach=True)
    scaler = torch.amp.GradScaler('cuda')
    g = torch.Generator(device=dev)
    g.manual_seed(1000 + rank)
    if rank == 0:
        cap = torch.cuda.get_device_capability(dev)
        print(f'# GPT {a.model}: {layers} layers x {d}, {h} heads, vocab {a.vocab}, {nparams / 1e6:.0f} M parameters '
              f'({nparams * 4 / 2**20:.0f} MiB of fp32 gradients per step); {world} ranks on GPUs {gpus[:world]}; '
              f'micro {a.micro} x {a.seq} tokens, accum {a.accum}: {a.micro * a.seq * a.accum * world} tokens per step; '
              f'float16 autocast; deterministic {a.deterministic}; rank 0 sm_{cap[0]}{cap[1]}', flush=True)

    tokens_per_step = a.micro * a.seq * a.accum * world
    t0 = None
    for step in range(a.warmup + a.steps):
        if step == a.warmup:
            torch.cuda.synchronize()
            dist.barrier()
            t0 = time.time()
        opt.zero_grad(set_to_none=True)
        for m in range(a.accum):
            x = torch.randint(0, a.vocab, (a.micro, a.seq + 1), device=dev, generator=g)
            ctx = ddp.no_sync() if m < a.accum - 1 else nullcontext()
            with ctx:
                with torch.autocast('cuda', dtype=torch.float16):
                    logits = ddp(x[:, :-1])
                    loss = F.cross_entropy(logits.float().view(-1, a.vocab), x[:, 1:].reshape(-1)) / a.accum
                scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(ddp.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        if step % 5 == 0 or step == a.warmup + a.steps - 1:
            lv = loss.detach() * a.accum
            dist.all_reduce(lv)
            if rank == 0:
                print(f'step {step:3d} loss {lv.item() / world:.6f}', flush=True)
    torch.cuda.synchronize()
    dt = time.time() - t0
    ms = dt * 1000 / a.steps
    tps = tokens_per_step * a.steps / dt
    peak = torch.tensor([torch.cuda.max_memory_allocated(dev) / 2**30], device=dev)
    peaks = [torch.zeros_like(peak) for _ in range(world)]
    dist.all_gather(peaks, peak)
    hsh = hashlib.sha256()
    for p in model.parameters():
        hsh.update(p.detach().float().cpu().contiguous().numpy().tobytes())
    digest = hsh.hexdigest()[:16]
    dv = torch.tensor([int(digest, 16) & 0x7fffffffffffffff], device=dev, dtype=torch.int64)
    lo, hi = dv.clone(), dv.clone()
    dist.all_reduce(lo, op=dist.ReduceOp.MIN)
    dist.all_reduce(hi, op=dist.ReduceOp.MAX)
    if rank == 0:
        print(f'# {ms:.1f} ms per step, {tps:,.0f} training tokens/s (steps {a.warmup}-{a.warmup + a.steps - 1}); '
              f'peak GiB per rank {" ".join(f"{p.item():.1f}" for p in peaks)}; final weights sha256 {digest}; '
              f'ranks agree: {lo.item() == hi.item()}', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
