#!/usr/bin/env python3
"""DDP's communication pattern without the model, written to find why the fork kept less of its gain in DDP with a
Tesla V100 (the answer: CUDA_DEVICE_MAX_CONNECTIONS=1, see docs/nccl.md). Each step starts `--nbuckets` all-reduces of `--bucket-mib` MiB one after another (async, as DDP's reducer
does), optionally with GPU work between them on the compute stream, then waits for all of them. Prints ms per step
(steps after the warm-up) and checks the last step's sums exactly (integers in f32).

Knobs, to cut DDP down one piece at a time:
  --gap-us N     the CPU waits N µs before starting each bucket (gradients becoming ready one by one)
  --spin-us N    a one-block GPU spin of N µs before each bucket on the compute stream (the bucket's all-reduce
                 waits for it, as DDP's waits for the gradient): delay without load
  --matmul N     an N x N f32 matmul before each bucket (repeated --mm-reps times): real SM and memory load
  --concurrent   the matmuls keep running on a side stream while the all-reduces run (load during the copies)
  --sync-each    wait for each all-reduce before starting the next (no queueing of calls)
  --free-run     no barrier or sync between steps (as DDP's training loop): the time is the average over the steps
  --sync-every N with --free-run: torch.cuda.synchronize() every N steps (no barrier): how far the CPU runs ahead
  --no-fill      no fill kernels between steps (the sums grow; the check is skipped)
  --timing       TORCH_NCCL_ENABLE_TIMING=1: each rank prints its all-reduces' GPU time (kernel start to end) per bucket,
                 summed per step, against the step: inside the calls or between them
  --conn1-rank R CUDA_DEVICE_MAX_CONNECTIONS=1 in rank R's process only (set before CUDA starts)
  --buckets L    bucket sizes in MiB, comma separated, instead of --nbuckets x --bucket-mib (DDP on the 6 x 2048 MLP
                 sends 32,32,16.1,16 per step: NCCL_DEBUG_SUBSYS=COLL)

usage: torchrun --nproc_per_node=2 overlap_bench.py [knobs]   (OVERLAP_GPUS=0,2 picks the GPUs, PCI bus order)
"""
import argparse
import os
import time

import torch
import torch.distributed as dist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--bucket-mib', type=float, default=16)
    ap.add_argument('--nbuckets', type=int, default=6)
    ap.add_argument('--steps', type=int, default=60)
    ap.add_argument('--warmup', type=int, default=10)
    ap.add_argument('--gap-us', type=int, default=0)
    ap.add_argument('--spin-us', type=int, default=0)
    ap.add_argument('--matmul', type=int, default=0)
    ap.add_argument('--mm-reps', type=int, default=1)
    ap.add_argument('--concurrent', action='store_true')
    ap.add_argument('--sync-each', action='store_true')
    ap.add_argument('--buckets', default='')
    ap.add_argument('--free-run', action='store_true')
    ap.add_argument('--sync-every', type=int, default=0)
    ap.add_argument('--no-fill', action='store_true')
    ap.add_argument('--conn1-rank', type=int, default=-1)
    ap.add_argument('--timing', action='store_true')
    a = ap.parse_args()

    rank, world, local = int(os.environ['RANK']), int(os.environ['WORLD_SIZE']), int(os.environ['LOCAL_RANK'])
    if a.conn1_rank == rank:
        os.environ['CUDA_DEVICE_MAX_CONNECTIONS'] = '1'
    if a.timing:
        os.environ['TORCH_NCCL_ENABLE_TIMING'] = '1'
    gpus = [int(x) for x in os.environ.get('OVERLAP_GPUS', ','.join(map(str, range(world)))).split(',')]
    dev = torch.device('cuda', gpus[local])
    torch.cuda.set_device(dev)
    dist.init_process_group('nccl', device_id=dev)

    sizes = [float(x) for x in a.buckets.split(',')] if a.buckets else [a.bucket_mib] * a.nbuckets
    buckets = [torch.empty(int(m * 1048576) // 4, device=dev) for m in sizes]
    mm = torch.randn(a.matmul, a.matmul, device=dev) if a.matmul else None
    side = torch.cuda.Stream() if a.concurrent else None
    # spin cycles per µs from the clock the device reports
    cyc_per_us = torch.cuda.get_device_properties(dev).clock_rate / 1000 if hasattr(
        torch.cuda.get_device_properties(dev), 'clock_rate') else 1500

    def fill(step):
        for i, b in enumerate(buckets):
            b.fill_(float((rank + 1) * (i + 1) + step % 7))

    def work():
        if a.spin_us:
            torch.cuda._sleep(int(a.spin_us * cyc_per_us))
        if mm is not None:
            s = side if side is not None else torch.cuda.current_stream()
            with torch.cuda.stream(s):
                for _ in range(a.mm_reps):
                    torch.mm(mm, mm)

    times = []
    tf = None
    timed = []  # (step, bucket, work) after the warm-up
    for step in range(a.warmup + a.steps):
        if a.free_run and step == a.warmup:
            torch.cuda.synchronize()
            tf = time.perf_counter()
        if not a.no_fill or step == 0:
            fill(step)
        if a.free_run and a.sync_every and step % a.sync_every == 0:
            torch.cuda.synchronize()
        if not a.free_run:
            torch.cuda.synchronize()
            dist.barrier()
        t0 = time.perf_counter()
        works = []
        for b in buckets:
            if a.gap_us:
                time.sleep(a.gap_us / 1e6)
            work()
            w = dist.all_reduce(b, async_op=True)
            if a.sync_each:
                w.wait()
                torch.cuda.current_stream().synchronize()
            works.append(w)
            if a.timing and step >= a.warmup:
                timed.append((step, len(works) - 1, w))
        for w in works:
            w.wait()
        if a.free_run:
            continue
        torch.cuda.synchronize()
        if step >= a.warmup:
            times.append((time.perf_counter() - t0) * 1e3)
    if a.free_run:
        torch.cuda.synchronize()
        times = [(time.perf_counter() - tf) * 1e3 / a.steps]
    if a.timing:
        torch.cuda.synchronize()
        per = {}
        for st, bi, w in timed:
            per.setdefault(bi, []).append(w._get_duration())
        nb = len(per)
        means = [sum(v) / len(v) for _, v in sorted(per.items())]
        print(f'# timing rank {rank} GPU {gpus[local]}: all-reduce ms per bucket (mean) '
              f'{" ".join(f"{m:.2f}" for m in means)}; sum per step {sum(means):.2f}', flush=True)

    last = a.warmup + a.steps - 1
    wrong = 0
    for i, b in enumerate(buckets):
        if a.no_fill:
            break
        want = sum((r + 1) * (i + 1) + last % 7 for r in range(world))
        wrong += int((b != want).sum().item())
    times.sort()
    med = times[len(times) // 2]
    mib = sum(sizes)
    busbw = mib * 1048576 * 2 * (world - 1) / world / (med / 1e3) / 1e9
    tot = torch.tensor([wrong], device=dev)
    dist.all_reduce(tot)
    if rank == 0:
        print(f'# {med:.2f} ms per step (median of {a.steps}; min {times[0]:.2f}, max {times[-1]:.2f}); '
              f'buckets {",".join(f"{m:g}" for m in sizes)} = {mib:.0f} MiB, {busbw:.2f} GB/s busbw over the step; '
              f'knobs gap {a.gap_us} spin {a.spin_us} matmul {a.matmul}x{a.mm_reps} concurrent {a.concurrent} '
              f'sync_each {a.sync_each} free_run {a.free_run} sync_every {a.sync_every} no_fill {a.no_fill} conn1_rank {a.conn1_rank}; '
              f'wrong {"unchecked" if a.no_fill else int(tot.item())}', flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
