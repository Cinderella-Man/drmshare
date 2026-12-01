<a id="nccl-bench-the-tools-behind-the-nccl-forks-numbers"></a>
# nccl-bench: repeat the NCCL fork's numbers, or measure your own machine

- **What you get:** the command behind every published table of the [NCCL fork](../../docs/glossary.md#nccl-fork) for
  programs with [one process per card](../../docs/glossary.md#one-process-for-all-cards-or-one-process-per-card):
  PyTorch DDP, vLLM, `torchrun`, `mpirun`. The same command on your cards gives you that table for your machine:
  stock NCCL [through system RAM](../../docs/glossary.md#the-detour-through-system-ram) beside the fork, with the
  results checked.
- **Who it is for:** you have the fork working ([docs/nccl.md](../../docs/nccl.md)) and want to know what it gains on
  your cards, or to check one of our numbers. Running your own program through the fork needs nothing from this page.
- **What you need first:** VRAMShare loaded, your user in the `render` group, a CUDA toolkit to build two NCCLs, and
  PyTorch or vLLM for their benchmarks. [Setup](#setup) has each of them.

## Setup

The runs compare two NCCL builds side by side, under one directory (`NCCL_BUILDS`, default `~/nccl-builds`): `stock`,
NVIDIA's NCCL of the same version (2.32.7), and `fork`, this repository's `tools/nccl-vramshare`. Build both with
every collective, since PyTorch and vLLM call more than llama.cpp, and with your cards' compute capabilities in
`NVCC_GENCODE`, as in
[docs/nccl.md step 1](../../docs/nccl.md#1-get-the-nccl-fork-download-it-or-build-it):

```bash
export NCCL_BUILDS=~/nccl-builds
GEN="-gencode=arch=compute_70,code=sm_70 -gencode=arch=compute_86,code=sm_86"
git submodule update --init --depth 1 tools/nccl-vramshare
make -C tools/nccl-vramshare -j8 src.build BUILDDIR=$NCCL_BUILDS/fork NVCC_GENCODE="$GEN"
git clone --depth 1 --branch v2.32.7-1 https://github.com/NVIDIA/nccl.git ~/nccl-stock
make -C ~/nccl-stock -j8 src.build BUILDDIR=$NCCL_BUILDS/stock NVCC_GENCODE="$GEN"
nvcc -O2 -std=c++17 -arch=native -I$NCCL_BUILDS/fork/include tools/nccl-bench/ncclmp.cu -o tools/nccl-bench/ncclmp \
  -L$NCCL_BUILDS/fork/lib -lnccl
```

- `-arch=native` builds `ncclmp` for the cards in the machine; with two generations list both, `-gencode` as above.
- For the fork, a downloaded release does as well as a build (step 1 of docs/nccl.md):
  `ln -s <the unpacked archive> $NCCL_BUILDS/fork`, and `ncclmp` built against its `include` and `lib`.
- **PyTorch** for `ddp_bench.py` and `train_gpt.py`: any recent build in a virtual environment (2.14 and 2.15 were
  used; a Tesla V100 needs a CUDA 12 build). The wrappers call `torchrun` from `PATH`, or `TORCHRUN=<venv>/bin/torchrun`.
- **vLLM** for `vllm_ab.py`: its Python in `VLLM_PYTHON`, a model directory in `VLLM_MODEL`. The published numbers
  used vLLM 0.34 and Qwen2.5-1.5B-Instruct. A Tesla V100 runs vLLM only through volta-forever
  ([docs/nccl.md](../../docs/nccl.md#vllm-on-a-tesla-v100-through-volta-forever)): built from its `main`, the whole
  run goes under `vf`; with its v0.1.6 it is one process per card, `--external-launcher` under
  [tools/vllm-volta](../vllm-volta).
- **VRAMShare's `nvidia-drm`** loaded with `peer_vidmem_dmabuf=1` for the fork's runs; the user in the `render` group.
- Logs go to `RUNS` (default `./runs`).

A wrapper's `<build>` is `stock`, `fork`, any other name under `NCCL_BUILDS`, a path to a `lib` directory, or (for the
PyTorch and vLLM ones) `pip`, the program's own NCCL.

## The published tables, and the command behind each

To repeat a published table, run its command. To measure your own machine, run the same command with your cards'
numbers in place of `0,1 1,2`: each suite takes a name for the run, then one or more sets of cards. GPU numbers are
as `nvidia-smi` counts them (`CUDA_DEVICE_ORDER=PCI_BUS_ID`). The tables themselves are in
[docs/results/nccl.md](../../docs/results/nccl.md), the results page of [docs/nccl.md](../../docs/nccl.md).

| Table | Command |
|---|---|
| [all-reduce](../../docs/glossary.md#all-reduce) 256 MiB per pair: stock NCCL, the fork in write mode, the fork's automatic choice | `pairs.sh ar1 0,1 1,2` |
| the real-P2P column (the P2P guide's patched driver loaded instead of VRAMShare's module) | `pairs.sh p2p1 0,1 1,2`: its `stock` rows, NCCL says `via P2P` |
| vLLM [prefill / decode](../../docs/glossary.md#prompt-processing-and-generation) per pair, answers compared | `vsuite.sh vs1 0,1 1,2` (an RTX 20xx with a 30xx: add `-- --dtype float16 --attention-backend TRITON_ATTN`, and `--gpu-mem 0.9` on a 6 GB card) |
| GPT training per pair, weights compared | `train.sh tr1 1,2` (with a Tesla V100: `CUDA_DEVICE_MAX_CONNECTIONS=1 train.sh ...`, so stock NCCL gets it too) |
| PyTorch DDP on an MLP | `dbench.sh d1 fork "NCCL_VRAMSHARE_TRANSPORT=1 NCCL_VRAMSHARE_SPLIT_BYTES=4194304" 2 0,1 train` against the same with `stock` |
| a single all-reduce sweep, one setting | `bench.sh <label> fork "<settings>" -g 1,2 perf 1048576 268435456` |
| back to back, every size card to card, every element checked | `bench.sh <label> fork "NCCL_VRAMSHARE_TRANSPORT=1 NCCL_SHM_DISABLE=1 NCCL_NET_DISABLE_INTRA=1 NCCL_PROTO=Simple" -g 0,1 stale 65536 4194304 500` |

Check each run before you trust its number. Every run's log ends with what NCCL used
(`# transports: ... via VRAM ...`) and, for the fork, the pair lines: which pairs were checked and whether each reads
or writes across. A run that says `via SHM` where you expected `via VRAM` measured system RAM.

## The tools

Everything that produced those tables for programs with one process per GPU (PyTorch DDP, vLLM, `torchrun`,
`mpirun`): the benchmarks, the wrappers that log each run, the suites and the scripts that turn the logs into tables.
They work with any NCCL 2.x, so the same runs give the stock-NCCL and real-P2P columns too.

| Tool | What it does |
|---|---|
| [ncclmp.cu](ncclmp.cu) | NCCL speed and correctness on one machine without MPI: the same work in one process (`-S`) or one process per GPU (`-P`, the default) or any layout (`-L 0,1/2`); `perf` (speed sweep, the last result of each size checked) and `stale` (back to back, every element of every result checked on the GPU) for all-reduce, all-gather, reduce-scatter, broadcast and send/receive; split communicators, CUDA graphs, several communicators in turn, create/destroy cycles. The header lists every option |
| [ddp_bench.py](ddp_bench.py) | PyTorch under `torchrun`: `allreduce` (a size sweep, every element checked) and `train` (DDP on an MLP, fixed seeds, deterministic, a hash of the final weights) |
| [train_gpt.py](train_gpt.py) | GPT training under `torchrun` (DDP): a GPT-2-style decoder in plain PyTorch, no downloads (125M / 350M / 760M parameters), float16 mixed precision, AdamW, synthetic tokens; training tokens per second, peak memory, the final weights' hash; `--accum` for micro-batches, `--deterministic` for bit-for-bit comparisons |
| [vllm_ab.py](vllm_ab.py) | vLLM tensor parallelism with a chosen NCCL: tokens per second and a hash of every answer; `--suite` runs prefill, decode at batch 32 and at batch 1, and a mixed load in one start; `VLLM_BATCH_INVARIANT=1` for answer-by-answer comparisons; `--external-launcher` for one process per GPU, each with its own environment (the V100's through volta-forever: [tools/vllm-volta](../vllm-volta) starts them) |
| [overlap_bench.py](overlap_bench.py) | DDP's communication pattern without the model (all-reduces of DDP's bucket sizes started one after another, with knobs for what runs between them): the tool that found why a Tesla V100 needs `CUDA_DEVICE_MAX_CONNECTIONS=1` |
| [mp_dmabuf.cpp](mp_dmabuf.cpp) | the two-process prototype of the fork's path: Vulkan memory exported as a dma-buf, its file descriptor sent over a Unix socket, imported and written (push) or read (pull) by the other process's GPU, every word checked. Needs VRAMShare's `nvidia-drm` |
| [bench.sh](bench.sh), [dbench.sh](dbench.sh), [tbench.sh](tbench.sh), [vbench.sh](vbench.sh) | one logged run of `ncclmp`, `ddp_bench.py`, `train_gpt.py` or `vllm_ab.py` with a chosen NCCL build and settings: the output, the exit code, the NCCL version each process loaded, the transports NCCL used, and the fork's pair lines (what it checked, read or write mode) |
| [pairs.sh](pairs.sh), [train.sh](train.sh), [vsuite.sh](vsuite.sh) | the suites: all-reduce per GPU set, GPT training per GPU set, vLLM per GPU set; each compares stock NCCL with the fork |
| [summarize.py](summarize.py), [tsum.py](tsum.py), [vsum.py](vsum.py) | the tables from the logs of `bench.sh`, `train.sh` and `vsuite.sh` |
