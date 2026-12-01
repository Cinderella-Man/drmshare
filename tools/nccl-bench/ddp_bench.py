#!/usr/bin/env python3
"""PyTorch checks for NCCL with one process per GPU (torchrun), for the nccl-vramshare fork's multi-process work.

  torchrun --nproc_per_node=N ddp_bench.py allreduce [--dtype f32|bf16] [--min 8] [--max 268435456] [--group]
      dist.all_reduce over a size sweep, timed with CUDA events, every element of the last result of each size checked
      against the exact integer answer. --group runs it on torch.distributed.new_group (with eager init PyTorch makes
      that communicator with ncclCommSplit).
  torchrun --nproc_per_node=N ddp_bench.py train [--steps 200] [--width 4096] [--layers 6]
      DistributedDataParallel training of an MLP on synthetic data, fixed seeds, deterministic algorithms; prints the
      loss every 20 steps, the time per step and a hash of the final weights, for comparing NCCL builds bit for bit.

Which NCCL: PyTorch loads libnccl.so.2 from its nvidia-nccl wheel; LD_PRELOAD=<fork>/libnccl.so.2 swaps it (the
script prints the version NCCL reports). Exit 0 = every element right, 1 = wrong results.
"""
import argparse, hashlib, os, sys, time
import torch
import torch.distributed as dist


def pat(it, rank, n, mod, device):
    i = torch.arange(n, device=device, dtype=torch.int64)
    return ((it * 131 + i * 7 + rank * 1009) % mod).to(torch.float32)


def allreduce(args, rank, world, device):
    dt = torch.bfloat16 if args.dtype == 'bf16' else torch.float32
    mod = 64 if args.dtype == 'bf16' else 2048
    group = dist.new_group(list(range(world))) if args.group else None
    esz = 2 if args.dtype == 'bf16' else 4
    wrong_total = 0
    if rank == 0:
        print(f'#{"size(B)":>12} {"count":>12} {"type":>5} {"time(us)":>10} {"algbw":>8} {"busbw":>8} {"#wrong":>7}', flush=True)
    size = args.min
    it = 1
    while size <= args.max:
        n = max(1, size // esz)
        x = pat(it, rank, n, mod, device).to(dt)
        iters = 200 if size <= (1 << 20) else 50 if size <= (16 << 20) else 20
        for _ in range(5):
            dist.all_reduce(x, group=group)
        torch.cuda.synchronize()
        dist.all_reduce(x, group=group)
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            dist.all_reduce(x, group=group)
        e1.record()
        torch.cuda.synchronize()
        us = e0.elapsed_time(e1) * 1000 / iters
        it += 1
        x = pat(it, rank, n, mod, device).to(dt)
        dist.all_reduce(x, group=group)
        want = sum(pat(it, r, n, mod, device) for r in range(world))
        wrong = int((x.to(torch.float32) != want).sum().item())
        wl = torch.tensor([wrong], device=device, dtype=torch.int64)
        dist.all_reduce(wl)  # the total over ranks (each rank also exits 1 on its own count)
        wrong_total += wrong
        algbw = n * esz / us / 1e3
        if rank == 0:
            print(f' {n * esz:12d} {n:12d} {args.dtype:>5} {us:10.2f} {algbw:8.2f} {algbw * 2 * (world - 1) / world:8.2f} {int(wl.item()):7d}', flush=True)
        it += 1
        size *= 2
    return wrong_total


def train(args, rank, world, device):
    torch.manual_seed(1234)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    layers = []
    for _ in range(args.layers):
        layers += [torch.nn.Linear(args.width, args.width), torch.nn.GELU()]
    layers.append(torch.nn.Linear(args.width, 16))
    model = torch.nn.Sequential(*layers).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    ddp = torch.nn.parallel.DistributedDataParallel(model, device_ids=[device.index])
    opt = torch.optim.SGD(ddp.parameters(), lr=0.01, momentum=0.9)
    g = torch.Generator(device=device)
    g.manual_seed(1000 + rank)
    if rank == 0:
        print(f'# MLP {args.layers} x {args.width}, {nparams / 1e6:.1f} M parameters ({nparams * 4 / 2**20:.0f} MiB of gradients per step), '
              f'batch {args.batch} per rank, {args.steps} steps', flush=True)
    torch.cuda.synchronize()
    t0 = None
    losses = []
    for step in range(args.steps):
        if step == 10:
            torch.cuda.synchronize()
            t0 = time.time()
        x = torch.randn(args.batch, args.width, device=device, generator=g)
        y = torch.randint(0, 16, (args.batch,), device=device, generator=g)
        loss = torch.nn.functional.cross_entropy(ddp(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 20 == 0 or step == args.steps - 1:
            lv = loss.detach().clone()
            dist.all_reduce(lv)
            losses.append(lv.item() / world)
            if rank == 0:
                print(f'step {step:4d} loss {losses[-1]:.8f}', flush=True)
    torch.cuda.synchronize()
    ms = (time.time() - t0) * 1000 / (args.steps - 10)
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().contiguous().numpy().tobytes())
    digest = h.hexdigest()[:16]
    # every rank must hold the same weights after DDP
    d = torch.tensor([int(digest, 16) & 0x7fffffffffffffff], device=device, dtype=torch.int64)
    dmin, dmax = d.clone(), d.clone()
    dist.all_reduce(dmin, op=dist.ReduceOp.MIN)
    dist.all_reduce(dmax, op=dist.ReduceOp.MAX)
    same = dmin.item() == dmax.item()
    if rank == 0:
        print(f'# {ms:.1f} ms per step (steps 10-{args.steps - 1}); final weights sha256 {digest}; ranks agree: {same}', flush=True)
    return 0 if same else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['allreduce', 'train'])
    ap.add_argument('--dtype', default='f32')
    ap.add_argument('--min', type=int, default=8)
    ap.add_argument('--max', type=int, default=268435456)
    ap.add_argument('--group', action='store_true')
    ap.add_argument('--steps', type=int, default=200)
    ap.add_argument('--width', type=int, default=4096)
    ap.add_argument('--layers', type=int, default=6)
    ap.add_argument('--batch', type=int, default=64)
    args = ap.parse_args()
    rank, world, local = int(os.environ['RANK']), int(os.environ['WORLD_SIZE']), int(os.environ['LOCAL_RANK'])
    gpus = [int(x) for x in os.environ.get('DDP_GPUS', ','.join(map(str, range(world)))).split(',')]
    device = torch.device('cuda', gpus[local])
    torch.cuda.set_device(device)
    dist.init_process_group('nccl', device_id=device)  # eager init: ncclCommInitRankConfig now, new_group splits
    if rank == 0:
        v = torch.cuda.nccl.version()
        print(f'# torch {torch.__version__}, NCCL {".".join(map(str, v)) if isinstance(v, tuple) else v} as compiled; '
              f'{world} processes on GPUs {gpus[:world]}; {args.mode}{" (new_group)" if args.group else ""}; '
              f'LD_PRELOAD={os.environ.get("LD_PRELOAD", "")}; '
              f'{" ".join(k + "=" + v for k, v in sorted(os.environ.items()) if k.startswith(("NCCL_VRAMSHARE", "NCCL_DRMSHARE")) or k in ("NCCL_PROTO", "NCCL_P2P_DISABLE", "NCCL_SHM_DISABLE"))}',
              flush=True)
    bad = allreduce(args, rank, world, device) if args.mode == 'allreduce' else train(args, rank, world, device)
    dist.barrier()
    print(f'rank {rank}: {bad} wrong', flush=True)
    dist.destroy_process_group()
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
