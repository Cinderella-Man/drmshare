# NCCL with memory sharing: an NCCL fork for pairs CUDA cannot connect

> On a Tesla V100 (in a PCIe 3.0 x4 chipset slot) + RTX 3090 (PCIe 4.0 x16) this fork moves large
> all-reduces **44 % faster** than NCCL does through host RAM and makes plain llama.cpp **29 % faster** on prompts. Most
> of llama.cpp's gain on this pair comes from llama.cpp itself, on stock NCCL (the
> [P2P guide's llama.cpp section](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus#llamacpp-build-it-with-nccl)):
> on top of those changes the fork adds **5 %** (974 -> 1,017-1,028 tokens/s), all from the large all-reduces of prompt
> processing: small ones keep NCCL's own path. Since then also run on three RTX 3090s for four hours and in rings over
> three, four and five GPU generations ([three-generations.md](three-generations.md)), every answer identical to stock
> NCCL. Since 2026-11-27 the fork checks every pair of cards before using it (a pair that fails goes through host memory)
> and uses the safe `readback` ordering by default; the faster `release` of the tables below is an opt-in for machines
> where every card's link is fast ([safe by default](#safe-by-default-every-pair-checked-readback-everywhere)).
> **Since 2026-11-29 also with one process per GPU** (PyTorch DDP, vLLM, `torchrun`, `mpirun`): close to real CUDA P2P
> on large transfers where P2P is possible, and faster than stock NCCL through host RAM where it is not
> ([one process per GPU](#one-process-per-gpu-pytorch-vllm-torchrun-mpirun)). **And it chooses by itself whether the cards
> write into each other or read from each other**: between two RTX 3090s on CPU lanes, reading made it
> faster than real CUDA P2P on vLLM's prompts (107 %) and in GPT training (103-104 %), with answers 2-5 % slower
> ([read or write mode](#read-or-write-mode-chosen-by-the-fork)); with P2P on as well, the fork keeps P2P for small calls
> and answers at P2P's speed, though stock NCCL reading across over P2P (`NCCL_P2P_READ_ENABLE=1`) is as fast on such a
> pair ([with real CUDA P2P too](#with-real-cuda-p2p-too-p2p-for-small-calls-read-mode-for-large-ones)); GPT training
> ran 20-26 % faster than stock NCCL through host RAM on pairs CUDA cannot connect
> ([training](#training-a-gpt-model-pytorch-ddp)).

NVIDIA's NCCL moves data between GPUs for CUDA programs. Between two cards that CUDA refuses to pair, like a Tesla V100
and an RTX 3090 (two GPU generations: no peer access), NCCL has no direct route and goes through host RAM. This page
sets up **a fork of NCCL 2.32.7 with one more transport**: it moves NCCL's data card to card through DRMShare's shared
memory, with the cards' copy engines (through Vulkan), while CUDA still sees no peer access. Programs need no change:
the fork is a drop-in `libnccl.so.2`, ready-built for download since 2026-11-29 ([step 1](#1-get-the-nccl-fork-download-it-or-build-it)).

## Results

Tesla V100 (PCIe 3.0 x4, a slot wired through the board's chipset) + RTX 3090 (PCIe 4.0 x16), NVIDIA's closed driver
580.178.04 with DRMShare's `nvidia-drm`, NCCL 2.32.6, 2026-11-26. Every NCCL result checked; every llama.cpp
comparison with identical perplexity, chunk for chunk.

NCCL's `all_reduce_perf`, two cards:

| | 8 B | 2 MiB | 8 MiB | 128 MiB |
|---|---|---|---|---|
| NCCL (shared memory in host RAM) | 13.6 µs | 1.75 GB/s | 1.80 GB/s | 1.82 GB/s |
| this fork, `readback` with the V100 in `NCCL_DRMSHARE_NOREAD` (it fetches its data itself) | 13.0 µs | 1.52 GB/s | 1.94 GB/s | 1.94 GB/s |
| **this fork, `release`** (an opt-in since 2026-11-27: fast links only) | 13.0 µs | **2.18 GB/s** | **2.60 GB/s** | **2.63 GB/s** |

The ceiling is the V100's PCIe 3.0 x4 slot with both directions busy, about 2.8 GB/s: these numbers measure the slot as
much as the method. Two cards in faster slots move several times more (13.1 GB/s between two RTX 3090s on PCIe 4.0 x8
lanes, [dmabuf-615.md D5](dmabuf-615.md#d5-three-rtx-3090s)). Small all-reduces go through NCCL's own
shared memory either way (the fork's two lanes, below).

llama.cpp, Qwen3.8-27B Q8_0, `-sm tensor`, prompt 2048 tokens per second, 2 rounds each:

| llama.cpp | stock NCCL | **fork (`release`)** | fork, `readback` + `NOREAD` | generation, all |
|---|---|---|---|---|
| plain (upstream as of 2026-11-24) | 720 | **932-933 (+29 %)** | 836 (+16 %) | 33.1-33.3 |
| with its tensor-parallel speed-ups, `-ts 3/1 -ub 2048` (best prompts) | 974-975 | **1,017-1,028 (+5 %)** | 931-937 (-3 %, older build) | 33.7-33.8 |
| the same at `-ts 3/2` (best generation), `readback` | 921-927 | | 909-910 (-1.6 %) | 37.4 |
| the same at `-ts 3/2`, 8k / 32k-token prompts, `readback` | 821 / 552 | | 818 / 550 | 36.0 at 8k, 34.1-34.6 at 32k |

With llama.cpp's speed-ups, moving data overlaps with computing, and what counts is how little the transfer disturbs
the GPUs as well as its speed. With the V100 fetching its own data (`NOREAD`: its copy engine then works both
directions) `readback` cost more there than it saved; `release` (every card writes its own data, no read across) came
out ahead. Both links in this machine are fast, where `release` is safe. `readback` without `NOREAD`, the default now,
was not measured in this layout; on the same two cards with CPU lanes it was 0.5 % behind `release`
([safe by default](#safe-by-default-every-pair-checked-readback-everywhere)).

## What you need

- **A pair CUDA cannot connect.** If CUDA already offers peer access between all your cards (the P2P guide's patched
  driver, or its patched copy of `libcuda` for two generations), NCCL's own P2P transport takes them and stock NCCL is
  the simple route; on two cards on AMD CPU lanes, stock NCCL's `NCCL_P2P_READ_ENABLE=1` was about 6 % faster on prompts and
  in training there (not through a chipset: [with real CUDA P2P too](#with-real-cuda-p2p-too-p2p-for-small-calls-read-mode-for-large-ones)).
  The fork changes nothing on such a machine unless DRMShare's option is in the patched driver's `nvidia-drm` too: then
  it reads across on the large lane where that is faster and keeps P2P for the rest, level with that setting (same
  section). An outside report with P2P on, an RTX 3060 + RTX 2070
  ([P2P guide #6](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/issues/6)), got `via P2P/direct pointer` from the fork, as stock
  NCCL gives. Without `NCCL_DRMSHARE_TRANSPORT=1` (step 3) the fork is stock NCCL anyway.
- **DRMShare working on your pair**: its `nvidia-drm` loaded with `peer_vidmem_dmabuf=1`, and its copy test passing
  ([volta-dmabuf.md](volta-dmabuf.md) for a V100, Pascal or Maxwell card, [dmabuf-615.md](dmabuf-615.md) for Turing and newer),
  by hand or at every boot ([boot-install.md](boot-install.md)).
  Check: `cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf` prints `Y`.
- **The cards' render nodes, for every program that uses the fork** (`/dev/dri/renderD*`, group `render`, mode 0660):
  NVIDIA's Vulkan offers dma-bufs only to a process that can open them. Add the user to the group (`sudo usermod -aG
  render $USER`, then log in again); a systemd service gets `SupplementaryGroups=render` in its unit (a service user is
  in no such group, and a desktop login's own access to the cards does not reach it); a container needs the render
  nodes passed in. Without them every pair goes through host memory, with right results: the fork says why in a
  warning (shown with `NCCL_DEBUG` set) and, from `v2.32.7-drmshare.2`, once on standard error when `NCCL_DEBUG` is off.
  Seen on a three-card rig: a service ran through host memory with no word until it got the group.
- **Vulkan on both cards**: the Vulkan loader and NVIDIA's Vulkan driver (`vulkaninfo --summary` lists both GPUs). The
  fork's library needs the loader (`libvulkan1`) even with the transport off; building it needs the headers too:
  `sudo apt install libvulkan-dev`.
- **To build the fork or llama.cpp: a CUDA toolkit that builds for both cards.** A Tesla V100 (sm_70), a Pascal card or
  a Maxwell card (a GTX 750 Ti is sm_50) needs CUDA 12.x: CUDA 13 dropped Maxwell, Pascal and Volta. Ubuntu's
  `nvidia-cuda-toolkit` (12.4 on 26.04) works. The downloaded fork (step 1) needs none.
- **A program that uses NCCL**, with one process for all GPUs (llama.cpp) or one process per GPU (PyTorch DDP, vLLM,
  `torchrun`, `mpirun`: [one process per GPU](#one-process-per-gpu-pytorch-vllm-torchrun-mpirun) lists what that needs).

<a id="1-build-the-nccl-fork"></a>
## 1. Get the NCCL fork: download it, or build it

The fork is pinned here as `tools/nccl-drmshare` ([Cinderella-Man/nccl-drmshare](https://github.com/Cinderella-Man/nccl-drmshare),
branch `2.32.7-drmshare`: sixteen commits on NVIDIA's `v2.32.7-1` tag: the transport, its pair check and `readback` default, the channel mix, and since 2026-11-29 one process per GPU, 16 MiB buffers for the large lane, every collective's small calls on the small lane and the choice of read or write mode, one for all the cards of a job on a machine; where real CUDA P2P works too, P2P for the small lane and read mode for the large one; since 2026-11-30 the first pair without DRMShare also said on standard error when `NCCL_DEBUG` is off).

**Download it** (since 2026-11-29): the fork's [releases](https://github.com/Cinderella-Man/nccl-drmshare/releases) carry
the library built from that commit with every collective, in two builds:

| Archive | GPU code for | Driver |
|---|---|---|
| `nccl-drmshare-2.32.7-44bb010-cuda12.9-x86_64.tar.xz` | Maxwell to Ada: sm_50 (GTX 750 Ti, GTX 9xx), sm_60 and sm_61 (Pascal), sm_70 (Tesla V100), sm_75 (Turing), sm_80 and sm_86 (Ampere), sm_89 (Ada). Newer cards (Hopper, Blackwell) run its PTX, compiled the first time a program starts: 5.6 minutes on an RTX 5070 Laptop, then 1 s from CUDA's cache | one that runs CUDA 12 |
| `nccl-drmshare-2.32.7-44bb010-cuda13.5-x86_64.tar.xz` | Turing to Blackwell: sm_75, sm_80, sm_86, sm_89, sm_90 (Hopper), sm_100 and sm_120 (Blackwell: RTX 50xx) | 580 or newer |

With a Maxwell, Pascal or Volta card in the set, take the CUDA 12 build (CUDA 13 dropped them); with Turing or newer
cards only, either, and only the CUDA 13 one has Blackwell's code. Both run on x86_64 Linux with glibc 2.35 or newer
(Ubuntu 22.04 and newer, Debian 12 and newer); DRMShare's `nvidia-drm` needs driver 580, 595 or 615 anyway.
`v2.32.7-drmshare.2` (one commit more than `.1`: the line on standard error, [Check that it is used](#4-check-that-it-is-used))
was tested before release on both test machines: the Tesla V100 + RTX 3090 + RTX 2060 (closed 580, DRMShare's
`nvidia-drm`, both builds, the CUDA 12 one on the V100: 54 runs) and the three RTX 3090s of the tables below (the P2P
guide's patched 615 with DRMShare's option, DRMShare alone and beside real CUDA P2P: 43 runs): every result right, the
deterministic training weights and vLLM's batch-invariant answers the same as `.1`'s, the same speed. `.1` itself had
passed 69 runs on the three RTX 3090s.

```bash
R=https://github.com/Cinderella-Man/nccl-drmshare/releases/download/v2.32.7-drmshare.2
A=nccl-drmshare-2.32.7-44bb010-cuda12.9-x86_64       # or nccl-drmshare-2.32.7-44bb010-cuda13.5-x86_64
wget $R/$A.tar.xz $R/SHA256SUMS
sha256sum -c --ignore-missing SHA256SUMS
tar xf $A.tar.xz
export NCCL_DIR=$PWD/$A                              # lib/libnccl.so.2, include/nccl.h
```

The archive's README lists the cards and drivers again, BUILDINFO how it was built (NVIDIA's CUDA image on Ubuntu
22.04, [tools/nccl-release/build.sh](../tools/nccl-release/build.sh), which rebuilds it).

**Or build it**, for your cards only:

```bash
git submodule update --init --depth 1 tools/nccl-drmshare
make -C tools/nccl-drmshare -j8 src.build NVCC_GENCODE="-gencode=arch=compute_70,code=sm_70 -gencode=arch=compute_86,code=sm_86"
export NCCL_DIR=$PWD/tools/nccl-drmshare/build       # lib/libnccl.so.2, include/nccl.h
```

Put your cards' compute capabilities in `NVCC_GENCODE` (5.0 for a GTX 750 Ti, 7.0 for a V100, 7.5 Turing, 8.6 RTX 30,
8.9 RTX 40). With
Ubuntu's toolkit instead of NVIDIA's (`/usr/local/cuda`), add `CUDA_HOME=/usr CUDA_LIB=/usr/lib/x86_64-linux-gnu
CUDA_INC=/usr/include`, and `CUDARTLIB=cudart` if `/usr/lib/x86_64-linux-gnu/libcudart_static.a` is missing. To build
only what llama.cpp uses (much faster), add `ONLY_FUNCS="AllReduce Sum f32 * *|AllReduce Sum bf16 * *|SendRecv"`
(PyTorch and vLLM need more: [one process per GPU](#what-it-needs-beyond-the-one-process-setup)).
The library lands in `tools/nccl-drmshare/build/lib/libnccl.so.2.32.7`.

The steps below find the fork through `$NCCL_DIR`, downloaded or built.

## 2. Build llama.cpp with NCCL

Any llama.cpp with the CUDA backend's NCCL support builds against the fork as against NCCL itself (same ABI), for
example the copy pinned here as `tools/llama.cpp` ([llama.cpp-drmshare](https://github.com/Cinderella-Man/llama.cpp-drmshare),
which also carries the tensor-parallel changes of [step 3's faster run](#faster-llamacpp-drmshares-tensor-parallel-changes)):

```bash
cmake -S tools/llama.cpp -B tools/llama.cpp/build-cuda -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_CUDA_NCCL=ON \
  -DNCCL_ROOT=$NCCL_DIR -DCMAKE_CUDA_ARCHITECTURES="70;86"
cmake --build tools/llama.cpp/build-cuda -j8 --target llama-bench llama-perplexity llama-server
```

CMake's output must say `Found NCCL`: without it llama.cpp builds without NCCL, silently.

## 3. Run

```bash
export LD_LIBRARY_PATH=$NCCL_DIR/lib
export NCCL_DRMSHARE_TRANSPORT=1
export NCCL_DRMSHARE_SPLIT_BYTES=4194304    # 2097152 with NCCL_DRMSHARE_ORDER=release
tools/llama.cpp/build-cuda/bin/llama-bench -m model.gguf -ngl 99 -sm tensor -p 2048 -n 128
```

| Setting | What it does |
|---|---|
| `NCCL_DRMSHARE_TRANSPORT=1` | turns the transport on. With none of the `NCCL_DRMSHARE_` variables set, the fork behaves as NCCL 2.32.7 |
| `NCCL_DRMSHARE_SPLIT_BYTES=<bytes>` | **two lanes**: collectives below go through NCCL's shared memory (about 13 µs for a small all-reduce), larger ones card to card; since 2026-11-29 every collective (all-gather and reduce-scatter by their total size, broadcast, reduce, send/receive), until then all-reduces only. llama.cpp's generation makes about 128 small all-reduces per token; without the cut each pays the copy engine's 28-45 µs. Set it only together with `NCCL_DRMSHARE_TRANSPORT=1`: alone, it sends large transfers through NCCL's socket network |
| `NCCL_DRMSHARE_ORDER` | `readback` (the default since 2026-11-27): after each copy, 4 bytes are read back from the destination (a PCIe read cannot pass the writes before it); **0 wrong on every machine and link tested, slow ones included**; 0.5 % behind `release` in llama.cpp on a V100 + RTX 3090. `release` (the default until then): every card writes its own data into the other, each copy followed by Vulkan's release of that memory to the other device; reads nothing across. **`release` lets wrong data through whenever a link that carries peer writes is slow, in this program or another one on the same machine** (a USB x1 riser, a port running at 2.5 GT/s: [safe by default](#safe-by-default-every-pair-checked-readback-everywhere)), and it did on a GTX 750 Ti behind a chipset ([Maxwell](#maxwell-a-gtx-750-ti-with-an-rtx-3090)). Use it only where every card's link runs at 8 GT/s and x4 or wider, and after the stale-step test ([5](#5-check-that-the-results-are-right)) passed with it on your cards; the fork warns when it sees a slow link on a pair with `release` set. `none`: no ordering, for reproducing the first version's bug only |
| `NCCL_DRMSHARE_NOREAD=<bus id>` | `readback` only: a card whose memory must not be read by the other card fetches its data itself (slower: its copy engine then works both directions). For a **Tesla V100 in a chipset slot**, which can freeze when another card reads its memory in large bursts ([troubleshooting](troubleshooting.md#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory)): `readback` reads 4 bytes per step there, far from the 1 MiB bursts that stopped it (4 and 64 KiB bursts never did), but that layout was not tested with the read-backs: set it to be sure. `release` never reads across. The bus id from `nvidia-smi --query-gpu=name,pci.bus_id --format=csv`, any unique part of it (`04:00`). **Never name both cards of a pair where one is behind an AMD chipset**: both copy engines then read each other's memory through the chipset at once, and on a B550 board with an RTX 3090 behind the chipset and an RTX 2060 on CPU lanes that reset the machine ([troubleshooting](troubleshooting.md#the-machine-resets-data-fabric-sync-flood)). The value names every card whose bus id contains it, so a part all cards share (`0000:`) names them all. With a Tesla V100 on CPU lanes in the RTX 2060's place the pair ran, but at 0.9 GB/s against 2.7 for writes; between two cards on CPU ports of one split slot, both reading was faster than writing (2.74 against 2.10 GB/s). One run each, 2026-11-29. Since then the fork picks reading by itself where it is faster and both cards sit on CPU ports (`NCCL_DRMSHARE_AUTO_PULL`, next row); setting `NCCL_DRMSHARE_NOREAD` turns that choice off, and yours applies |
| `NCCL_DRMSHARE_AUTO_PULL=0` | turns off the choice of read or write mode ([read or write mode](#read-or-write-mode-chosen-by-the-fork), on by default since 2026-11-29); every card then writes into the other, as before. `=2`: each pair of cards chooses on its own (the rule until the evening of 2026-11-29: with three or more cards a card may then read on one pair and write on another, slower in a ring). Off as well with `NCCL_DRMSHARE_NOREAD` set, `NCCL_DRMSHARE_CHECK=0` or `NCCL_DRMSHARE_ORDER=release` |
| `NCCL_DRMSHARE_OVER_P2P` | only where CUDA P2P works too (the P2P guide's patched driver with DRMShare's option in its `nvidia-drm`): `auto` (the default since fork commit `3695c41`, release `v2.32.6-drmshare.3`): the large lane takes DRMShare before P2P where the fork chose read mode, the small lane P2P; `0`: P2P first everywhere, as before; `1`: DRMShare first on every pair its check passes (for measuring). Set it the same on every rank ([with real CUDA P2P too](#with-real-cuda-p2p-too-p2p-for-small-calls-read-mode-for-large-ones)) |
| `NCCL_DRMSHARE_CHANNEL_MIX=<d>:<s>` | `d` of every `d+s` channels of the large lane card to card, the other `s` through host memory. Where every card has its own CPU link, `1:3` with `NCCL_MIN_NCHANNELS=4 NCCL_MAX_NCHANNELS=4` made the fork faster than stock NCCL ([both routes at once](#faster-on-cpu-lanes-both-routes-at-once)); unset, every channel goes card to card |
| `NCCL_DRMSHARE_CHECK=0` | skips the pair check's writes (each card writing 4 MiB into the other before the first connection, [safe by default](#safe-by-default-every-pair-checked-readback-everywhere)); a pair that cannot reach the other then gives wrong results instead of going through host memory |
| `NCCL_DRMSHARE_BUFFSIZE=<bytes>` | the large lane's Simple buffer: 16 MiB by default since 2026-11-29 (2 MiB steps: 4-10 % faster at large sizes than NCCL's 4 MiB); `0` keeps NCCL's size. Used only when every rank asks for the same size and `NCCL_BUFFSIZE` is not set; the small lane keeps NCCL's |
| `NCCL_DRMSHARE_SPREAD=1` | each NCCL channel's copies on its own Vulkan queue (default: one queue): a few per cent at 4-16 MiB on three RTX 3090s, about 3 % on slow links |
| `NCCL_DRMSHARE_BATCH=<n>` | up to `n` steps per copy-engine submission with one read-back (default 1); no gain measured so far |
| `NCCL_DRMSHARE_PROFILE=1` | prints, for each connection when it closes, its steps, MiB, the CPU time to record and submit a step, the time from submission to completion and GB/s: for finding where time goes |
| `NCCL_DRMSHARE_TEST_REFUSE=<a>,<b>` | for testing the fallback: refuses the pair `a` and `b` as if its check had failed (CUDA devices in one process; ranks with one process per GPU) |

### Faster: llama.cpp-drmshare's tensor-parallel changes

The copy pinned as `tools/llama.cpp` carries four changes to llama.cpp's tensor parallelism for cards linked through
host memory or a slow slot; they change nothing unless their settings are on, and they help with stock NCCL too (the
P2P guide's [llama.cpp section](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus#more-speed-tensor-parallel-changes-in-a-llamacpp-copy-experimental) explains each). With the fork's
settings above, add:

```bash
export GGML_CUDA_ALLREDUCE=split   # small all-reduces by llama.cpp's own path, large ones by NCCL
export GGML_META_ASYNC_AR=1        # a layer's all-reduces overlap the next part of its work
tools/llama.cpp/build-cuda/bin/llama-bench -m model.gguf -ngl 99 -sm tensor -ts 3/1 -ub 2048 -p 2048 -n 128
```

This is the run behind the 1,017-1,028 tokens/s in [Results](#results) (974-975 with stock NCCL; Qwen3.8-27B Q8_0 on
the V100 + RTX 3090, 33.7 generating).

- `-ts 3/1` gives three quarters of each layer to CUDA device 0. CUDA numbers the fastest card first, here the RTX
  3090; llama.cpp lists the devices in that order when it starts. Split by your cards' speed: on this pair `-ts 3/1`
  is the best for prompts and `-ts 3/2` for generation (37.4 tokens/s, Results).
- On cards with different amounts of memory, split by memory first: without `-ts`, `-sm tensor` gives every card an
  equal share of each layer, so the smaller card runs out first, and llama.cpp's automatic fit (`--fit`) does not
  handle `-sm tensor`. llama.cpp-drmshare warns about it when it loads and prints a split by memory.
- The overlap needs batches of 1,024 tokens or more (`-ub 1024` or `-ub 2048`) and cuts each layer into two chunks of
  tokens, so far only for the Qwen3.5 / 3.8 family (`qwen35` in llama.cpp). Other models still get the two lanes.

For a server, the same settings with the split for chat (at `-ts 3/1` the RTX 3090 has no room left for a 32k context
with this model):

```bash
tools/llama.cpp/build-cuda/bin/llama-server -m model.gguf -ngl 99 -sm tensor -ts 3/2 -ub 2048 -b 2048 -c 32768
```

llama-server's speed was not measured: the numbers on this page are llama-bench's.

## 4. Check that it is used

```bash
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT tools/llama.cpp/build-cuda/bin/llama-bench -m model.gguf -ngl 99 -sm tensor -p 2048 -n 16 -r 1 2>&1 | grep -E 'DRMShare|via'
```

You should see one line per card (`DRMShare: CUDA device 0 = Vulkan NVIDIA GeForce RTX 3090, copy queues: ...`), one
per pair of cards (`DRMShare: CUDA devices 0 (0000:2C:00.0) and 1 (0000:2D:00.0): writes and read-backs across checked
both ways; slowest links 8.0 GT/s x4 ..., ordering readback`) and connection lines `via DRM`, made at the first large
all-reduce. For two cards that both sit on CPU root ports, the pair's line goes on with what it measured
(`both ways at once: writing across 16.20 GB/s, reading across 21.00 GB/s`); with a card behind a chipset it says
`write mode (read mode only between two GPUs directly on CPU root ports; ...)`; then one line says what the fork chose
for all the pairs (`read mode on every pair (...)`, or `write mode on every pair: 1 of 3 pairs ... read faster, ...`);
the small lane's lines say `via SHM/direct`. A pair that failed the check has a warning saying why, and
its large-lane connections say `via SHM/direct` too. No `via DRM` at all: check `NCCL_DRMSHARE_TRANSPORT` and that
DRMShare's module is loaded (the warnings say which).

**A program that must keep `NCCL_DEBUG` unset** (one whose standard output is its own protocol, where NCCL's lines would
land): from `v2.32.7-drmshare.2` the fork writes the first pair that does not get DRMShare to standard error, once,
`NCCL DRMShare: ... (the first pair without DRMShare in this process; NCCL_DEBUG=WARN shows each)`; no such line means
every pair it checked got DRMShare. While the program runs, the kernel lists DRMShare's buffers:

```bash
sudo awk 'NR > 3 && /^[0-9]/ {print $1, $5}' /sys/kernel/debug/dma_buf/bufinfo | sort | uniq -c
```

The fork's large-lane buffers are exported by `nvidia_drm`, 16 MiB each (`16777216`), one per pair and direction (six for
three cards); a desktop's own screen buffers are listed there too. (Mount debugfs first if the file is missing:
`sudo mount -t debugfs none /sys/kernel/debug`.)

## 5. Check that the results are right

The transport has to get PCIe's ordering right: a copy engine reports "done" when its writes have left, and on a link
with relaxed ordering the "data ready" mark could be seen before the data. The first version had exactly that bug
(one step read early). Check on your own cards:

- **NCCL's own test**, every result compared: build [nccl-tests](https://github.com/NVIDIA/nccl-tests) against the fork
  (`make MPI=0 NCCL_HOME=$NCCL_DIR`), then `./build/all_reduce_perf -g 2 -b 8K -e 256M -f 2 -n 50 -c 1`:
  the `#wrong` columns must be 0.
- **Back to back**: nccl-tests' check starts each checked all-reduce from idle and did not catch the first version's
  bug (0 wrong in 7000 checks). Thousands of all-reduces back to back did: the first version gave 79 424 wrong
  elements at 64-512 KiB, the `readback` and `release` orderings 0 in 42 000 all-reduces each (two runs, 64 KiB-4 MiB,
  3000 per size). [`tools/stale_test.cu`](../tools/stale_test.cu): `nvcc -O2 -arch=native stale_test.cu -o stale_test
  -I<nccl>/build/include -L<nccl>/build/lib -lnccl`, then `./stale_test 65536 4194304 3000` with the fork's settings
  (add `NCCL_SHM_DISABLE=1 NCCL_NET_DISABLE_INTRA=1 NCCL_PROTO=Simple` and leave out the split to send every size through the transport).
- **llama.cpp's perplexity** with and without the `NCCL_DRMSHARE_` variables: with two cards the sums come out the same
  in either order, so every chunk should be identical.

## One process per GPU: PyTorch, vLLM, torchrun, mpirun

Since 2026-11-29 the fork also works when each GPU is driven by its own process, as PyTorch's DDP (`torchrun`), vLLM's
tensor parallelism and `mpirun` run it. Nothing changes in the program; the settings above apply. The receiving card's
buffer is still Vulkan memory exported as a dma-buf; its file descriptor crosses to the sending process through NCCL's
own proxy socket, where the sending card's Vulkan imports it, and the "data ready" flags live in NCCL's shareable host
memory. Pairs inside one process keep the one-process path.

**Where CUDA P2P is possible, take it**: it needs no fork, and it is the fastest for decode. The fork comes close to
it in write mode, and between two cards on CPU lanes its read mode passes it on large transfers (next section). Three
RTX 3090s on an X570 board (one behind the chipset, PCIe 4.0 x4; two on CPU lanes, x8), Ubuntu's driver 615 with
DRMShare's `nvidia-drm` for the fork and for stock NCCL through host memory, the P2P guide's patched driver for real
CUDA P2P; the fork in write mode on every pair, as before its choice of read or write mode:

| | stock NCCL + CUDA P2P (patched driver) | **this fork, write mode** | stock NCCL through host memory |
|---|---|---|---|
| all-reduce 256 MiB, chipset card + CPU card | 6.25 GB/s | **6.17 GB/s** | 3.95 GB/s |
| all-reduce 256 MiB, two CPU-lane cards | 8.9 GB/s | **8.3 GB/s** | 7.0 GB/s |
| all-reduce 256 MiB, all three (P2P with `NCCL_P2P_LEVEL=SYS`) | 6.36 GB/s | **6.13 GB/s** | 3.9 GB/s |
| PyTorch DDP, 101 M-parameter MLP, ms per step, two / three cards | 73.6 / 94.5 | **74.8 / 95.2** | 111.1 / 144.7 |
| vLLM, Qwen2.5-1.5B, tensor parallel 2, chipset card + CPU card: prefill, tokens/s | 19,740 | **19,370** | 15,030 |
| the same, decode at batch 32 / one stream, tokens/s | 4,300 / 258 | **3,725 / 232** | 3,484 / 234 |
| the same on the two CPU-lane cards: prefill / decode at batch 32 / one stream | 23,630 / 5,137 / 263 | **22,730 / 4,738 / 254** | 21,180 / 4,710 / 255 |

In write mode, large transfers (all-reduce, training, vLLM's prefill) reach 94-99 % of real P2P. On the two CPU-lane
cards the fork now reads across instead, and passes P2P there: all-reduce 10.97 GB/s, prefill 25,325 tokens/s
([read or write mode](#read-or-write-mode-chosen-by-the-fork)). Decode is the weak part: its all-reduces are a few KiB to
100 KiB, below the cut between the two lanes, so they go through host memory, as with stock NCCL without P2P, while
NCCL over real P2P moves them with direct loads and stores (87-97 % of P2P, 95-98 % in read mode).

**Where CUDA P2P is not possible**, the fork against stock NCCL through host memory. A B550 board, NVIDIA's closed
driver 580 (the Tesla V100 runs only on it, and CUDA refuses peer access between generations): an RTX 3090 behind the
chipset and a Tesla V100 and an RTX 2060 on CPU lanes (a x16 slot split four ways), each PCIe 3.0 x4:

| | stock NCCL through host memory | **this fork** |
|---|---|---|
| all-reduce 256 MiB, V100 + RTX 3090 | 1.85 GB/s | **2.71 GB/s (+46 %)** |
| PyTorch DDP, 25 M-parameter MLP, V100 + RTX 3090, ms per step | 57.3 | **45.5 (1.26x); 40.3 (1.42x) with `CUDA_DEVICE_MAX_CONNECTIONS=1`** |
| all-reduce 256 MiB, RTX 2060 + RTX 3090 | 1.84 GB/s | **2.71 GB/s (+47 %)** |
| PyTorch DDP, the same MLP, RTX 2060 + RTX 3090, ms per step | 59.7 | **42.3 (1.41x)** |
| vLLM, Qwen2.5-1.5B, tensor parallel 2, RTX 2060 + RTX 3090: prefill / decode at batch 32 / one stream, tokens/s | 3,575 / 1,484 / 139 | **4,194 (+17 %) / 1,550 / 139** |
| the same, V100 + RTX 3090 on one split slot, the V100 through volta-forever ([below](#vllm-on-a-tesla-v100-through-volta-forever)) | 7,048 / 2,210 / 199 | **8,138 (+15.5 %) / 2,372 (+7.4 %) / 199** |
| all-reduce 256 MiB, V100 + RTX 2060 (both on the split slot) | 2.10 GB/s | 2.10 GB/s in write mode; **2.74 (+30 %) with both cards reading**, which the fork now chooses on such a pair |

Every result was checked: NCCL's element by element; DDP ended on weights bit-identical to stock NCCL with the same
buffer size; vLLM gave the same answers as stock NCCL (and as real P2P), in its deterministic mode
(`VLLM_BATCH_INVARIANT=1`) on the RTX 3090s and in matching runs on the RTX 2060 + RTX 3090. One process per GPU and one
process for all GPUs give the same speed. Two cards on CPU ports of one split slot gained nothing in write mode:
writes from one port to the other ran at host memory's speed there. Reading across did not have that limit, and since
the fork chooses it by itself it gains there too ([read or write mode](#read-or-write-mode-chosen-by-the-fork)).

### vLLM on a Tesla V100, through volta-forever

vLLM's own builds have no V100 code. [volta-forever](https://github.com/nbald/volta-forever) (a layer in front of
NVIDIA's `libcuda` that adapts CUDA 13 programs' GPU code for Volta when they load it) runs them on a V100. Tested
2026-11-29 on the V100 + RTX 3090 of the B550 above (both on CPU ports of the split slot), NVIDIA's closed 580.178.04,
volta-forever v0.1.6 (`3acad54`, built from source), vLLM 0.34 with its CUDA 13 PyTorch:

- **One process per card, volta-forever only in the V100's: [tools/vllm-volta](../tools/vllm-volta) starts them.**
  Version 0.1.6 breaks cuBLAS in any process that runs on a newer card (`CUBLAS_STATUS_INTERNAL_ERROR`, also with the
  RTX 3090 alone in the process: the machine code cuBLAS loads for the newer card is replaced by code for the V100;
  reported with a fix, [nbald/volta-forever#27](https://github.com/nbald/volta-forever/issues/27)), so vLLM's own
  start, one environment for all its workers, fails. The launcher starts a process per card, each seeing
  only its own card, the V100's through volta-forever, every one with the same NCCL:

  ```bash
  export NCCL_DRMSHARE_TRANSPORT=1 NCCL_DRMSHARE_SPLIT_BYTES=4194304
  # an OpenAI-compatible server on port 8000: rank 0 on the RTX 3090 (GPU 1), rank 1 on the V100 (GPU 2)
  tools/vllm-volta --gpus 1,2 --nccl $NCCL_DIR serve Qwen/Qwen2.5-1.5B-Instruct \
    --dtype float16 --attention-backend TRITON_ATTN
  # or your own program, with LLM(..., tensor_parallel_size=2, distributed_executor_backend="external_launcher")
  tools/vllm-volta --gpus 1,2 --nccl $NCCL_DIR run python offline.py
  ```

  - `--gpus`: the cards in rank order, by `nvidia-smi`'s numbers; rank 0 prints and serves. `--dry-run` prints each
    process's environment and command, and starts nothing.
  - `--nccl`: the NCCL of every process, with code for both cards: step 1's CUDA 12 build, downloaded or built (stock
    NCCL built the same way for the host-memory column). PyTorch and vLLM get it through `LD_PRELOAD` and `VLLM_NCCL_SO_PATH`, volta-forever through
    `VF_AUDIT_MAP=libnccl.so.2=...`, in place of its own CUDA 12 NCCL.
  - volta-forever's `vf` on the `PATH` (its `install.sh` puts it in `~/.local/bin`), or `--vf <path>`.
  - `serve` runs `vllm serve` once per card in vLLM's multi-node mode, a "node" per card on this one machine
    (`--nnodes 2 --node-rank 0` and `1`, `--headless` on the V100's); the other `vllm serve` arguments pass through.
    `run` sets `RANK`, `WORLD_SIZE`, `LOCAL_RANK`, `MASTER_ADDR` and `MASTER_PORT` as `torchrun` does, for vLLM's
    `external_launcher`; [tools/nccl-bench/vllm_ab.py](../tools/nccl-bench/vllm_ab.py) `--external-launcher` is the
    benchmark in that form.
  - With a V100 among the cards it sets `CUDA_DEVICE_MAX_CONNECTIONS=1` (below). The other ranks' output goes to
    `vllm-volta-logs/`; when one process fails the others are stopped, and Ctrl-C stops all.

  Each process sees only its own card; the fork's pair check and read mode work across them as they do otherwise.
- **Results** (Qwen2.5-1.5B-Instruct, float16, `--attention-backend TRITON_ATTN`, two runs each): the table above,
  stock NCCL through host memory against the fork in read mode: prefill +15.5 %, decode at batch 32 +7.4 %, one stream
  level; the answers of all four workloads identical. Started by `tools/vllm-volta run`, the same answers and speed as
  the processes started by hand (prefill 7,039-7,052 against 8,157-8,159 tokens/s, decode at batch 32 2,208 against
  2,366-2,371). `tools/vllm-volta serve`: ready in under a minute and a half, the same answers with both NCCLs, 32
  requests at once generated 2,179 tokens/s with stock NCCL and 2,347 with the fork (+7.7 %).
- **The layer costs nothing in training**: GPT 350M ([below](#training-a-gpt-model-pytorch-ddp)) with the V100's rank
  through volta-forever (PyTorch 2.14.0+cu130) ran within 0.2 % of both ranks native (PyTorch 2.14.1+cu126), with stock
  NCCL (10,541-10,567 against 10,550 tokens/s) and with the fork (12,837-12,839 against 12,833-12,846); a deterministic
  run gave the same weights in all four.
- Not usable: vLLM's batch-invariant mode (far too slow on the V100 through the layer). Not tried: volta-forever's
  `VF_TRITON_TC=1`, larger models, two V100s (volta-forever's own tests ran SGLang on two).

### What it needs, beyond the one-process setup

- **Every process's user can open its GPU's DRM render node** (`/dev/dri/renderD*`), as for one process
  ([What you need](#what-you-need)). Without it the fork warns "its Vulkan device offers no
  VK_EXT_external_memory_dma_buf ..." and that GPU's pairs go through host memory, with right results.
- **The same `NCCL_DRMSHARE_*` settings in every process**, as for NCCL's own settings (`torchrun`, vLLM and `mpirun`
  pass the environment on). If they differ, the fork keeps NCCL's buffer sizes and transports and says so.
- **The NCCL build**: PyTorch and vLLM call more collectives than llama.cpp; build without `ONLY_FUNCS`, or add at least
  `AllReduce Sum f16 * *|AllReduce Sum i64 * *|AllReduce MinMax i64 * *|AllGather * *|Broadcast * *` to step 1's list.
- **PyTorch and vLLM bring their own NCCL** (a pip wheel). Point them at the fork:

  ```bash
  export LD_PRELOAD=$NCCL_DIR/lib/libnccl.so.2
  export VLLM_NCCL_SO_PATH=$LD_PRELOAD          # vLLM only: its own NCCL wrapper
  export NCCL_DRMSHARE_TRANSPORT=1 NCCL_DRMSHARE_SPLIT_BYTES=4194304
  torchrun --nproc_per_node=2 train.py
  ```

  Check that it is used: `NCCL_DEBUG=INFO` prints `NCCL version 2.32.7` (not the wheel's) and `via DRM` lines.
- **With a Tesla V100, set `CUDA_DEVICE_MAX_CONNECTIONS=1`** (at least in the V100's process). With CUDA's default of
  several hardware queues, work waiting on another stream (DDP starts each bucket's all-reduce while the backward pass
  still runs and the next steps are already queued) slows the fork's copies on a V100 by 1-2 ms per all-reduce: DDP on
  the V100 + RTX 3090 above, 1.26x instead of 1.42x, and three GPUs fell behind stock NCCL. Newer cards do not show it;
  stock NCCL costs 0-1 % with the setting.
- **vLLM**: its custom all-reduce needs CUDA P2P and turns itself off without it (`--disable-custom-all-reduce` makes
  that explicit). vLLM's own builds have no code for a Tesla V100 (sm_70): 0.33 and newer come for CUDA 13 only, and
  its CUDA 12.9 builds left Volta out too. On a V100 it runs through volta-forever, one process per card, which
  [tools/vllm-volta](../tools/vllm-volta) starts ([vLLM on a V100](#vllm-on-a-tesla-v100-through-volta-forever)); Pascal and older cards run no vLLM. A Turing card beside an Ampere one (RTX 2060 + RTX 3090) needs `--dtype float16` (Turing has no bf16) and
  `--attention-backend TRITON_ATTN`: vLLM picks FlashAttention from the first card, the Turing card's worker fails
  ("FlashAttention only supports Ampere GPUs"), and the engine waits forever. A small card may need a higher
  `--gpu-memory-utilization` (0.9 on the 6 GB RTX 2060) to keep room for its KV cache.
- **Small cards**: the large lane's 16 MiB buffers take about 48 MiB more video memory per GPU than NCCL's 4 MiB;
  `NCCL_DRMSHARE_BUFFSIZE=0` keeps NCCL's size (a 2 GB GTX 750 Ti, say).
- **In a container**: NVIDIA's Vulkan driver and the render nodes come with the Container Toolkit's `graphics`
  capability (`NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics`, or `all`); the image needs the Vulkan loader and
  what NVIDIA's Vulkan driver loads: `apt install libvulkan1 libegl1 libglvnd0 libx11-6 libxext6` (without `libegl1`
  Vulkan finds no device, and the fork warns and goes through host memory). Give NCCL room in `/dev/shm`:
  `--shm-size 1g` or `--ipc host`.
  - One container for all ranks (`torchrun` or vLLM inside): the same speed as on bare metal. vLLM's own images carry
    what its Triton kernels build with at start; a minimal image needs `gcc libc6-dev python3-dev` too.
  - One container per GPU: `--network host` (NCCL passes file descriptors over abstract Unix sockets), `--uts host` (or
    the same `NCCL_HOSTID`), `--ipc host`, and **`NCCL_CUMEM_HOST_ENABLE=0`**: with NCCL's default cuMem host memory,
    stock NCCL itself fails in that layout ("invalid device ordinal").

### Limits with one process per GPU

- A process that dies keeps its peers waiting, as with any NCCL transport: the program's watchdog (PyTorch's NCCL
  timeout) aborts them. The dead process's receive buffers stay allocated in its GPU until the peers' communicators are
  destroyed (the imported dma-buf holds them).
- Processes start and end on a card while its peer is mid-transfer more often than with one process. A Tesla V100 behind
  an AMD chipset can halt when read in large bursts while a program starts or ends on it: keep `readback` (4 bytes per
  step) or name that card alone in `NCCL_DRMSHARE_NOREAD`.
- Tested on the two machines above with 2 and 3 processes, PyTorch 2.14 and 2.15, vLLM 0.34. Not tested: more than
  three GPUs, multi-node jobs (the pair check talks only to GPUs of the same host), Pascal and Maxwell cards across
  processes.

## Read or write mode, chosen by the fork

Since 2026-11-29 the fork decides whether each card **writes** its data into the other's memory (write mode, as
before) or **reads** the data it needs from the other's memory (read mode). Which direction is
faster depends on the board: between two cards on CPU lanes of an AMD X570 with a Ryzen 5000, and between two CPU ports
of one x16 slot split four ways on a B550 with a Ryzen 3000, reading across was 25-30 % faster than writing; on the
split slot, writes from one port to the other ran no faster than host memory.

- **How it chooses**: the pair check also times both directions, both cards at once as a ring moves data: each card
  writes 128 MiB into the other's memory, then each reads 128 MiB from the other's (a warm-up round, then the best of
  two). Reading at least 15 % faster: that pair reads faster. It adds about 0.3 s per such pair to the start.
- **One mode for all the cards** (since the evening of 2026-11-29): read mode only when every pair of the job's cards
  on the machine reads faster; otherwise every pair writes. A card that reads from one neighbour and writes to the
  other carries two hops of a ring with its copy engine while a neighbour's idles: with three RTX 3090s on the X570
  (one behind the chipset) the earlier per-pair choice ran 22 % behind write mode, on the B550's three cards 1-7 %.
  Two cards on CPU lanes alone still read. Every process of a job sees every pair's result and decides the same, so
  both ends of a connection always agree. `NCCL_DRMSHARE_AUTO_PULL=2` lets each pair choose on its own.
- **Only between two cards directly on CPU root ports.** With a chipset or a PCIe switch between a card and its root
  port, the fork does not even time reads: reads through an AMD chipset are slow, and two cards reading each other's
  memory through a B550's chipset reset the machine
  ([troubleshooting](troubleshooting.md#the-machine-resets-data-fabric-sync-flood)). Such pairs stay in write mode.
- **Off** with `NCCL_DRMSHARE_AUTO_PULL=0`, and whenever `NCCL_DRMSHARE_NOREAD` is set (your choice applies),
  `NCCL_DRMSHARE_CHECK=0` or `NCCL_DRMSHARE_ORDER=release`.
- **What it chose** is in the log (`NCCL_DEBUG=INFO`): per pair `both ways at once: writing across 16.20 GB/s, reading
  across 21.00 GB/s`, or `write mode (read mode only between two GPUs directly on CPU root ports; ...)`; then
  `read mode on every pair (all 1 pairs of this host's 2 GPUs read faster; ...)`, or `write mode on every pair: 1 of 3
  pairs of this host's 3 GPUs read faster, ranks 0 and 1 do not (...)`.

Results, one process per GPU, every result checked. All-reduce 256 MiB, GB/s (busbw):

| Machine, cards | stock NCCL through host memory | the fork, write mode | **the fork, its own choice** | stock NCCL + real CUDA P2P |
|---|---|---|---|---|
| X570, Ubuntu's 615: two RTX 3090s on CPU lanes (x8 + x8) | 7.01 | 8.32 | **10.94-10.99 (read mode)** | 8.87-8.88 |
| X570: an RTX 3090 behind the chipset (x4) + one on CPU lanes | 3.95-4.00 | 6.17 | 6.17 (write mode) | 6.24-6.27 |
| B550, NVIDIA's closed 580: an RTX 3090 and a Tesla V100 on one split CPU slot (x4 each) | 2.13-2.14 | 2.11 | **2.76 (read mode)** | not possible (V100) |
| B550: an RTX 2060 behind the chipset + the RTX 3090 | 1.86-1.89 | 2.70 | 2.70 (write mode) | not possible in this machine |
| B550: the RTX 2060 behind the chipset + the V100 | 1.89-1.92 | 2.69 | 2.69 (write mode) | not possible (V100) |
| X570: all three RTX 3090s | 3.92-3.94 | 6.14-6.15 | 6.16 (write mode; the per-pair choice before: 4.76) | 6.36 (`NCCL_P2P_LEVEL=SYS`) |
| B550: all three cards | 2.11 | 2.05 | 2.05 (write mode; the per-pair choice before: 2.03, at 16 MiB 1.88 against 2.01) | not possible (V100) |

vLLM 0.34, Qwen2.5-1.5B-Instruct, tensor parallel 2 on the X570's RTX 3090s, tokens/s, two rounds each (the real-P2P
runs with the P2P guide's patched driver, the same day):

| | real CUDA P2P | stock NCCL through host memory | the fork, write mode | **the fork, its own choice** | its own choice against P2P |
|---|---|---|---|---|---|
| two cards on CPU lanes (read mode): prefill | 23,615-23,642 | 21,150-21,203 | 22,732-22,990 | **25,320-25,330** | **107 %** |
| the same: decode at batch 32 / one stream | 5,136-5,140 / 262-263 | 4,704-4,717 / 254-256 | 4,738-4,745 / 254-255 | 4,858 / 257-258 | 95 % / 98 % |
| the same: mixed (48 long prompts, 64 tokens out) | 21,138-21,272 | 19,209-19,219 | 20,553-20,604 | **22,526-22,679** | **107 %** |
| one card behind the chipset (write mode): prefill | 19,730-19,756 | 15,028-15,038 | 19,364-19,374 | 19,405-19,440 | 98 % |
| the same: decode at batch 32 / one stream | 4,294-4,303 / 257-258 | 3,482-3,486 / 232-236 | 3,725-3,726 / 232-233 | 3,741-3,746 / 233-235 | 87 % / 91 % |

- **Answers identical**: in vLLM's batch-invariant mode the fork's answers, on both pairs, were the same as stock
  NCCL's and real P2P's, answer by answer.
- **Decode stays behind P2P**: its small all-reduces go through host memory either way; read mode changes only the
  large lane. With P2P on as well, the small lane takes P2P and decode runs at P2P's speed
  ([with real CUDA P2P too](#with-real-cuda-p2p-too-p2p-for-small-calls-read-mode-for-large-ones)).
- **Three cards**: with one card behind a chipset, every pair writes (one mode for all, above): GPT 350M training on
  the X570's three RTX 3090s 22,992-23,083 tokens/s against 20,485-20,682 with the earlier per-pair choice (+12 %) and
  17,558-17,560 with stock NCCL through host memory (+31 %); on the B550's three cards GPT 125M +2.3 % over the
  per-pair choice.
- Tested in 59 runs over both machines (one process and one per GPU, mixed layouts, two and three cards, every
  collective, training), 0 wrong, and in the vLLM and training runs below; the one mode for all in 169 more (both
  machines, the same layouts and settings), 0 wrong.

## With real CUDA P2P too: P2P for small calls, read mode for large ones

On a machine where the P2P guide's patched driver gives real CUDA P2P, the fork can use both: NCCL's P2P for the small
lane (the GPU's own stores beat a copy engine's start, so answers come out at P2P's speed) and DRMShare in read mode for
the large lane, where the fork chose read mode ([above](#read-or-write-mode-chosen-by-the-fork)). That is fork commit
`3695c41` (2026-11-29), in every prebuilt release since `v2.32.6-drmshare.3` ([step 1](#1-build-the-nccl-fork)).

With `NCCL_DRMSHARE_OVER_P2P=auto`, the default:

- **In read mode**: the large lane tries DRMShare before P2P; the small lane takes P2P. The log says
  `CUDA P2P works too; the large lane tries DRMShare first (NCCL_DRMSHARE_OVER_P2P=auto), the small lane takes P2P`,
  and the connection lines say `via DRM` and `via P2P/CUMEM`.
- **In write mode** (a card behind a chipset in the job): both lanes take P2P where NCCL offers it. DRMShare's write
  mode only matched P2P. (With three or more cards on an AMD CPU, NCCL offers P2P only with `NCCL_P2P_LEVEL`: `PHB`
  on one socket, `SYS` across sockets (`SYS` checked on the X570, `PHB` in an outside report on a single-socket EPYC
  7302 with three RTX 3090s, the same speed). Without it DRMShare still takes those connections, in write mode, as on a
  machine without P2P.)
- `NCCL_DRMSHARE_OVER_P2P=0`: P2P first everywhere (DRMShare only where CUDA refuses a pair, as before); `=1`:
  DRMShare first on every pair its check passes, read or write mode (for measuring). Set it the same on every rank; two
  ranks whose settings differ keep P2P between them, with a warning.

**It needs DRMShare's option in the patched driver's `nvidia-drm`.** The patched driver
([geforce-dynbar1-p2p](https://github.com/Cinderella-Man/geforce-dynbar1-p2p)) changes only `nvidia.ko`: its
`nvidia-drm` is NVIDIA's 615.71.09, the same that DRMShare's 615 change applies to (three files, `git apply --check`
clean on it). So build `nvidia-drm` alone in the patched driver's tree, with DRMShare's three files, against that
build's own modules:

```bash
P=~/geforce-dynbar1-p2p                     # the patched driver's tree, already built (the P2P guide's install)
cp -a $P/kernel-open ~/kernel-open-drmshare && cd ~/kernel-open-drmshare
cp ~/drmshare/tools/open-gpu-kernel-modules-615/kernel-open/nvidia-drm/{nvidia-drm-gem.c,nvidia-drm-gem-nvkms-memory.c,nvidia-drm-gem-nvkms-memory.h} nvidia-drm/
rm -f nvidia-drm.ko nvidia-drm/*.o
make -j"$(nproc)" SYSSRC=/lib/modules/$(uname -r)/build NV_KERNEL_MODULES=nvidia-drm \
  KBUILD_EXTRA_SYMBOLS=$P/kernel-open/Module.symvers modules
modinfo -F parm nvidia-drm.ko | grep peer_vidmem_dmabuf
```

The three files come from DRMShare's pinned 615 tree, as in [dmabuf-615.md D1](dmabuf-615.md); the patched tree's other
`nvidia-drm` files are NVIDIA's own, so the result is the same source as DRMShare's own 615 module (on the test machine
even the same `srcversion`), built against the patched modules (every symbol it takes from them carries their CRC).

Then, with the patched driver loaded and no program on the cards (the display manager stopped), swap its `nvidia-drm`
for this one: `sudo rmmod nvidia_drm && sudo insmod nvidia-drm.ko modeset=1 fbdev=1 peer_vidmem_dmabuf=1`. That lasts
until the next boot; for both at every boot, the patched driver built with DRMShare's change and installed by its own
boot install: [boot-install.md](boot-install.md#with-the-p2p-guides-patched-driver-one-build-one-install) (tested over a
reboot on these three cards, 2026-11-30).
`nvidia-smi topo -p2p r` must still say `OK` and `/sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf` `Y`; run
DRMShare's copy test ([dmabuf-615.md](dmabuf-615.md)) before NCCL. `nvidia.ko` and `nvidia-modeset.ko` stay the
patched build's.

Results: three RTX 3090s on an X570 (Ubuntu's kernel, the patched 615.71.09 with this `nvidia-drm`), one process per GPU,
the same driver load for every row; vLLM 0.34 with Qwen2.5-1.5B (tensor parallel 2, vLLM's custom all-reduce off) and
[train_gpt.py](../tools/nccl-bench/train_gpt.py) as in the sections above; two to four runs each, 2026-11-29:

| Two cards on CPU lanes (x8 + x8) | stock NCCL, P2P | **the fork: P2P + read mode** | against P2P | stock NCCL, P2P, `NCCL_P2P_READ_ENABLE=1` |
|---|---|---|---|---|
| vLLM prefill, prompt tokens/s | 23,555-23,641 | **25,200-25,248** | **107 %** | 25,124-25,162 |
| vLLM decode at batch 32 / one stream | 5,114-5,152 / 262.8-264.1 | **5,152-5,176 / 263.9-267.2** | **100-101 %** | 5,156-5,168 / 263.3-266.5 |
| vLLM mixed (48 long prompts, 64 tokens out) | 21,025-21,092 | **22,344-22,379** | **106 %** | 22,289-22,291 |
| GPT training 350M / 760M, tokens/s | 20,781-20,891 / 10,318-10,342 | **21,340-21,876 / 10,631-10,964** | **104-106 %** | 21,980-22,035 / 10,955-10,956 |
| all-reduce 1 MiB, µs | 140.7-142.1 | 140.6-141.2 | 100 % | 122.5-123.0 |
| all-reduce 64 / 256 MiB, GB/s (busbw) | 8.86-8.88 / 8.86-8.89 | **10.76-10.77 / 10.98-10.99** | **+21 / +24 %** | 10.49-10.52 / 10.54-10.55 |

| One card behind the chipset (x4) + one on CPU lanes (write mode: P2P in both lanes) | stock NCCL, P2P | the fork | against P2P |
|---|---|---|---|
| vLLM prefill / decode at batch 32 / one stream / mixed | 19,726-19,791 / 4,288-4,317 / 257.2-259.1 / 17,784-17,882 | 19,677-19,743 / 4,282-4,308 / 257.0-258.3 / 17,679-17,767 | 99.4-99.8 % |
| GPT training 350M / 760M | 17,812-17,903 / 8,708-8,793 | 17,728-17,810 / 8,709-8,731 | 99.5-99.9 % |

- **Answers identical** in vLLM's batch-invariant mode, and **weights bit-identical** in the deterministic 125M run
  (stock NCCL over P2P and the fork, both pairs). 104 runs, every result checked (`stale` back to back over both lanes,
  64 KiB-16 MiB; one process per GPU and one process; two and three cards; CUDA graphs; all-gather, reduce-scatter):
  0 wrong.
- **Stock NCCL can read across too**: with `NCCL_P2P_READ_ENABLE=1` (the receiving GPU loads from the sender's buffer;
  NCCL does that by itself only over NVLink) it was level with the fork on the two CPU-lane cards in every workload
  above (within 1 %): on this board the gain over P2P comes from reading instead of writing. But through the chipset
  that setting made large all-reduces 43 % slower (3.6 against 6.3 GB/s), and it applies to every pair of a job; the
  fork reads only where its check measured reading faster, and keeps P2P's writes elsewhere.
- Tested on this one machine (an X570 with a Ryzen 9 5900X, three RTX 3090s), for two hours; the tables are from the
  change on the per-pair choice, and commit `3695c41` itself (on the one mode for all) was run again before release:
  15 runs, the same transports, speeds and answers (vLLM prefill 25,155, training 350M 21,857 against P2P's 20,837),
  0 wrong. The prebuilt `v2.32.6-drmshare.3` (CUDA 13.5) on the same machine and driver: 17 runs, 0 wrong, all-reduce
  at 256 MiB 11.00 GB/s against P2P's 8.87, vLLM prefill 25,208 with the same batch-invariant answers, training 350M
  21,328 against P2P's 20,890, the same deterministic weights.

## Training a GPT model (PyTorch DDP)

Training moves the most data: every step all-reduces every gradient. [tools/nccl-bench/train_gpt.py](../tools/nccl-bench/train_gpt.py):
a GPT-2-style decoder in plain PyTorch (125M parameters: 12 layers of width 768; 350M: 24 x 1024; 760M: 24 x 1536),
1,024-token sequences, 4 per card, float16 mixed precision with a GradScaler (the V100 and the RTX 2060 have no bf16),
AdamW, DDP with 25 MiB buckets, synthetic tokens; training tokens per second over 30 steps after a warm-up, two runs
each. The command behind each table: [tools/nccl-bench](../tools/nccl-bench/README.md) (`train.sh`).

**Where CUDA P2P is not possible**: the B550, NVIDIA's closed 580, PyTorch 2.14, `CUDA_DEVICE_MAX_CONNECTIONS=1` for
every run, stock NCCL's included (it sped stock up by 6 % on the V100 + RTX 3090):

| Cards, model | stock NCCL through host memory | the fork, write mode | **the fork, read mode** | gain |
|---|---|---|---|---|
| Tesla V100 + RTX 3090 on one split CPU slot, 350M | 10,557-10,662 | 10,664-10,667 | **12,837-12,851** (its own choice: 12,849) | **+21 %** |
| the same, 760M | 4,945-4,946 | 4,990-4,994 | **6,100-6,101** | **+23 %** |
| the same, 350M, 4 micro-batches per step (gradients synced every fourth) | 23,341 | 23,478 | 25,809 | +11 % |
| RTX 2060 behind the chipset + V100, 125M (write mode: a chipset card) | 21,172-21,196 | **26,688-26,698** | | **+26 %** |

**Where CUDA P2P is possible**: the X570's RTX 3090s, Ubuntu's 615, PyTorch 2.15; real P2P with the P2P guide's
patched driver:

| Cards, model | real CUDA P2P | stock NCCL through host memory | the fork, write mode | **the fork, its own choice** | against P2P |
|---|---|---|---|---|---|
| two cards on CPU lanes (read mode), 350M | 20,839-20,873 | 19,003-19,050 | 19,314-20,058 | **21,190-21,912** | **103 %** |
| the same, 760M | 10,334-10,341 | 9,366-9,375 | 9,626-9,990 | **10,630-10,963** | **104 %** |
| one card behind the chipset (write mode), 350M | 17,831-17,880 | 13,940-14,101 | 17,331-17,469 | 17,335-17,418 | 97 % |
| the same, 760M | 8,737-8,750 | 6,739-6,743 | 8,562-8,568 | 8,543-8,581 | 98 % |

- **Weights bit-identical**: with `--deterministic` (exact attention, deterministic kernels), 125M, every rank and
  every route ended on the same weights: stock NCCL, the fork reading and the fork writing on the B550; stock NCCL,
  the fork reading and real P2P on the X570.
- **Gradient accumulation shrinks the gain**: syncing every fourth micro-batch, the gradients' share of each step falls,
  and so does what any faster transport can win (+11 % instead of +21 %).
- **With a Tesla V100, set `CUDA_DEVICE_MAX_CONNECTIONS=1`**: without it the fork in write mode was slower than stock
  NCCL on the V100 + RTX 3090 (9,049-9,073 against 9,946-9,954), with it ahead
  ([what it needs](#what-it-needs-beyond-the-one-process-setup)).

## Maxwell: a GTX 750 Ti with an RTX 3090

The fork on a GTX 750 Ti (GM107, Maxwell, 2 GB, 256 MB window) in a PCIe 3.0 x4 chipset slot and an RTX 3090 (PCIe 4.0
x16), NVIDIA's closed 580.178.04 with DRMShare's `nvidia-drm` ([volta-dmabuf.md](volta-dmabuf.md#gtx-750-ti--rtx-3090-maxwell--ampere-no-v100)),
2026-11-27. Built with Ubuntu's CUDA 12.4 for `compute_50` + `sm_86` (NCCL builds for sm_50; nccl-tests' all-to-all
test needs sm_60 and up, so build `all_reduce_perf` alone: `make -C src MPI=0 ... ../build/all_reduce_perf`).

- **The transport comes up on the Maxwell card** (`DRMShare: CUDA device 0 = Vulkan NVIDIA GeForce GTX 750 Ti`,
  connections `via DRM`). `all_reduce_perf`, every result checked, 0 wrong:

  | | 8 B | 2 MiB | 8 MiB | 128 MiB |
  |---|---|---|---|---|
  | NCCL (shared memory in host RAM) | 13.7 µs | 1.75 GB/s | 1.82 GB/s | 1.85 GB/s |
  | **this fork, two lanes** | 13.5 µs | **2.24 GB/s** | **2.62 GB/s** | **2.66 GB/s** |
  | this fork, every all-reduce card to card | 122.7 µs | 2.37 GB/s | 2.62 GB/s | 2.66 GB/s |

  The same as the V100 + RTX 3090 in that slot: the slot is the ceiling.
- **`release` (the default then) was not safe on this card.** The back-to-back test with every all-reduce card to card
  (`stale_test`, fresh process each run, 3000 per size): with `release`, **wrong values twice in about 50 runs**, 64
  and 1,152 elements, each time at 64 KiB, the first all-reduces of a fresh connection, in the 750 Ti's results; with
  **`readback`, 0 wrong in 48 runs** (over 480,000 all-reduces, 59 billion elements checked). The cause is not known
  (the 750 Ti's writes through its window seen out of order?); the V100 + RTX 3090 never showed it (above). This and
  the slow-link failures made `readback` the default ([safe by default](#safe-by-default-every-pair-checked-readback-everywhere)).
- **llama.cpp's CUDA backend runs across the pair** (llama.cpp-drmshare, `-sm tensor`): Qwen3-0.6B perplexity identical
  through the fork and through stock NCCL, chunk for chunk; Qwen3.8-27B UD-Q3_K_XL split 1:23 with MTP and DFlash2
  drafting, every answer identical through the fork and through stock NCCL. Use `-ub 512`: at 2048 the 750 Ti's 2 GB
  runs out. It is slow, though: the 750 Ti's compute holds every step back.

  | Qwen3.8-27B UD-Q3_K_XL, tokens/s | RTX 3090 alone | 750 Ti + 3090, NCCL | 750 Ti + 3090, this fork |
  |---|---|---|---|
  | llama-bench, prompt 512 / generation | 1,533 / 47.2 | 260 / 16.7 | 280 / 16.7 |
  | llama-server, MTP 3 | 79.3 | 19.0 | 19.0 |
  | llama-server, DFlash2 draft | 98.3 | 22.5 | 22.5 |

  A coverage result: a Maxwell card works with the fork, it does not make a 3090 faster.

## Three RTX 3090s on driver 615: a four-hour stress

The fork's first run beyond two cards, and its first on driver 615: three RTX 3090s (one in a PCIe 4.0 x4 chipset slot,
two on PCIe 4.0 x8 CPU lanes, 250 W caps) on Ubuntu's stock `nvidia.ko` 615.71.09 with DRMShare's 615 `nvidia-drm`
([dmabuf-615.md](dmabuf-615.md)), no CUDA P2P, 2026-11-27. NCCL builds a ring 0 -> 1 -> 2 -> 0 `via DRM`, the chipset
card included. llama.cpp-drmshare with Qwen3.8-27B Q8_0 and Qwen3.8-Flash-Next IQ3_S, `llama-server` sessions of six
requests (one of them an 8,000-token prompt), temperature 0, every answer compared byte for byte; 4 h 12 min:

| Setting | Sessions | Generation, tokens/s | Answers vs stock NCCL |
|---|---|---|---|
| 27B, MTP 3 (its own nextn layer), two lanes | 11 | 85.1-85.5 | **132 of 132 identical** |
| 27B, plain, two lanes | 11 | 49.8-50.0 | **132 of 132 identical** |
| 27B, DFlash2 draft (7 tokens), tensor split, two lanes | 10 | 89.4-89.6 | identical (control) |
| Flash-Next, plain, two lanes | 12 | 70.1-70.2 | **144 of 144 identical** |
| Flash-Next, DFlash2 draft (3), tensor split, two lanes | 12 | 114.0-114.2 | **144 of 144 identical** |
| every all-reduce card to card (both models) | 23 | 43.8-46.5 | differ (see below) |

- **No failure** in 95 sessions (the 96th was the DFlash2 attempt before the draft fix below), no hang, nothing in the
  kernel log (Xid, PCIe errors, `nvidia-drm` errors, GSP timeouts). Every session repeated its setting's first answers
  byte for byte (1,140 answers).
- **The back-to-back test** (`stale_test` for N cards, every element of every all-reduce checked on the GPU, card to card
  64 KiB-4 MiB and the two lanes 1-16 MiB, f32 and bf16): about 1.66 million all-reduces, 6.37 trillion elements,
  **0 wrong**. Perplexity over 16 chunks identical to stock NCCL chunk for chunk, both models.
- **Speed**: 27B prompts (`llama-bench -sm tensor -ub 2048`) **1,814 tokens/s against 1,492 with stock NCCL (+22 %)**,
  96 % of real CUDA P2P on the same cards (1,880-1,891); generation the same as stock (51.3: the shared-memory lane).
  Long prompts in the server +16-18 % on the 27B, +6-7 % on Flash-Next (a mixture of experts: less all-reduce per token
  of compute).
- **Every all-reduce card to card** (`NCCL_SHM_DISABLE=1 NCCL_NET_DISABLE_INTRA=1 NCCL_PROTO=Simple`) costs 37-46 % of
  generation (the copy engine's latency per small transfer), so keep the two lanes on three cards too. Its answers
  differ from stock NCCL's default, yet are identical to stock NCCL forced to the same Simple protocol (6 of 6 on each
  model): the protocol sums in another order; the data arrives intact.
- **DFlash2 with `-sm tensor`** needs a draft with its own token embeddings and output head. A draft without them
  borrows the target's, which tensor split cuts by vocabulary across the cards, and llama.cpp aborts
  (`ggml-backend-meta.cpp:578`). [`scripts/dflash_add_head.py`](../scripts/dflash_add_head.py) copies the two tensors
  from the target into the draft (pure Python, byte for byte); then run the draft on one card (`-devd CUDA1`) with
  `LLAMA_DFLASH_DEV=0` (the target's hidden states reach the draft by host copies).

## The V100 + RTX 3090 with the slots swapped

The numbers above for this pair are with the V100 in the PCIe 3.0 x4 chipset slot and the RTX 3090 in the x16 CPU
slot. A reader asked for the other way round: the RTX 3090 in the chipset slot, the V100 in the CPU slot (PCIe 3.0
x16). Same scripts, builds and settings, Qwen3.8-27B Q8_0, tokens/s, prompt 2048 / generation:

![Tesla V100 + RTX 3090, llama.cpp routes in both slot layouts (prompt 2048 / generation, tokens/s). V100 x4 and RTX 3090 x16 against RTX 3090 x4 and V100 x16: 1 Vulkan through host RAM 347 / 27.9 against 474 / 30.2; 2 Vulkan + DRMShare 412 / 28.9 against 388 / 30.3; 3 CUDA, llama.cpp's own all-reduce 647 / 34.7 against 787 / 36.2; 4 CUDA + NCCL 720 / 33.2 against 878 / 35.2; 5 CUDA + this fork 932 / 33.1 against 926 / 35.2; 6 llama.cpp-drmshare's changes with NCCL, -ts 3/1, 974-984 / 33.8 against 992-1,037 / 31.6; 7 the same with this fork 1,017-1,028 / 33.7 against 1,033-1,040 / 31.6; 8 the changes at -ts 3/2 925 / 37.3 against 1,035-1,040 / 36.2](assets/llama-routes-v100-3090-swapped.png)

- **Every route through host RAM gains** (+22-37 % on prompts): the V100, the slower card, now moves its data over
  x16. Routes that copy card to card still cross the RTX 3090's x4 link, so they gain nothing, and **this fork's lead
  over stock NCCL shrinks from +29 % to +5 % or less**.
- **Best in this layout: llama.cpp-drmshare's changes with stock NCCL at `-ts 3/2`, about 1,038 / 36.2**, one setting
  for prompts and chat. Perplexity: the fork identical to stock NCCL chunk for chunk, in both layouts.
- So with a V100 and a GeForce card: put the V100 in the x16 slot if you can, and use stock NCCL; the fork pays off
  when the slower card has to sit behind the narrow link.

## Three generations: a V100, a GTX 1650 SUPER and an RTX 3090

One machine, NVIDIA's closed 580.178.04 with DRMShare's `nvidia-drm`, 2026-11-27: a Tesla V100 (Volta) in the CPU slot
(PCIe 3.0 x16), an RTX 3090 (Ampere) in the chipset's x16-size slot (PCIe 3.0 x4), and a GTX 1650 SUPER (Turing, TU116,
4 GB) on a USB-cable x1 riser in a chipset x1 slot, held at 2.5 GT/s
([troubleshooting](troubleshooting.md#a-card-on-a-pcie-x1-riser-falls-off-the-bus-xid-79-when-the-driver-starts-it)),
so about 0.25 GB/s each way. Built with Ubuntu's CUDA 12.4 for `sm_70;75;86`.

**The fork cannot run all three here.** NCCL's ring on three cards uses every pair, and the RTX 3090 and the GTX 1650
SUPER, both behind the chipset, cannot reach each other at all
([troubleshooting](troubleshooting.md#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives)). With all
three cards, use stock NCCL (shared host memory), which never needs one card to reach another.

**On the V100 + GTX 1650 SUPER pair** (both reached through the CPU; `CUDA_VISIBLE_DEVICES` hiding the 3090):

- The transport comes up (`DRMShare: CUDA device 0 = Vulkan NVIDIA GeForce GTX 1650 SUPER`, connections `via DRM`).
- **`release` ordering let wrong values through on every run**: up to 6.5 % of the elements at 64-256 KiB, on both
  cards. **`readback`: 0 wrong** in every check below. A likely reason is the slow link, which widens the gap between
  the data landing and the "data ready" mark; the V100 + RTX 3090 at x4 never showed it.
- With `NCCL_DRMSHARE_ORDER=readback` and `NCCL_DRMSHARE_SPLIT_BYTES=4194304`: the back-to-back test card to card
  (64 KiB-4 MiB x 3,000) and through the two lanes (4-16 MiB x 300), f32 and bf16, **0 wrong**; `all_reduce_perf`
  with every result checked, 0 wrong (0.13 GB/s for stock NCCL, 0.18-0.19 GB/s for the fork: the riser's limit).
- llama.cpp-drmshare, Qwen3.8-27B UD-Q3_K_XL split 1:11 (the 1650 SUPER's 4 GB): perplexity **identical** to stock NCCL
  chunk for chunk; `llama-server` with MTP 3 and with a DFlash2 draft, **every answer identical** to stock NCCL (5 of 5
  each, with the same drafted and accepted counts).

  | Tokens/s, prompt 2048 / generation | V100 alone | V100 + 1650 SUPER, NCCL | V100 + 1650 SUPER, this fork |
  |---|---|---|---|
  | llama-bench | 715 / 33.9 | 80 / 21.5 | **105 / 21.5** |
  | llama-server, MTP 3 | | 19.9 | 19.9 |
  | llama-server, DFlash2 draft | | 23.5 | 23.4 |

  The fork is 32 % ahead of stock NCCL on prompts, but any split over a 0.25 GB/s riser is far slower than the V100
  alone: like the GTX 750 Ti, a coverage result.

**All three generations in one llama.cpp process** (stock NCCL through host memory for CUDA, host RAM for Vulkan; the
RTX 3090 at its stock 350 W), Qwen3.8-27B Q8_0, tokens/s, prompt 2048 / generation:

| Route | RTX 3090 + V100 | RTX 3090 + GTX 1650 SUPER + V100 |
|---|---|---|
| CUDA + NCCL, tensor split (`-ts 12/15`, `12/1/15`) | 844 / 33.1 | 75 / 19.1 |
| CUDA, layer split | 1,268 / 25.3 | 558 / 22.9 |
| Vulkan through host RAM, tensor split | 441 / 29.0 | 47 / 13.2 |
| Vulkan, layer split | | 468 / 9.0 |

It runs, and the answers hold: perplexity over 8 chunks 5.9998 on three cards against 5.9984 on two (CUDA; another
order of summing), 6.0008 on Vulkan; nothing in the kernel log. The third card only costs speed here, because every
all-reduce waits for its 0.25 GB/s riser; an outside report on an Intel board found three cards slower than two as well.

**The same three cards on CPU lanes: one ring across three generations** (with the other sets, GTX 1070 Ti or GTX 750
Ti + RTX 3090 + V100, and a ring over four generations, in [three-generations.md](three-generations.md)). The same day the board was rebuilt with a
bifurcation splitter in the CPU slot (x16 -> 4 x x4, Gen 3; the board's lane setting x4x4x4x4 and its speed Gen3): each
card on its own CPU port at PCIe 3.0 x4, nothing behind the chipset. Now every pair reaches every other
(memory sharing 3.30 GB/s each way, all six directions at once 196 GB checked, 0 wrong), and the fork builds one ring
over Turing, Ampere and Volta (`DRMShare: CUDA device 0 = Vulkan NVIDIA GeForce GTX 1650 SUPER`, `1 = ... RTX 3090`,
`2 = Tesla V100`, six connections `via DRM`):

- **Correct**: the back-to-back test card to card and through the two lanes, f32 and bf16, 0 wrong; `all_reduce_perf`
  over three cards, every result checked, 0 wrong; perplexity identical to stock NCCL chunk for chunk; `llama-server`
  with MTP 3 and with the DFlash2 draft, every answer identical (5 of 5 each). **`release` held here too** (0 wrong,
  3,000 all-reduces per size): on the slow riser it failed, at x4 it did not.
- **But not faster**: with every card on its own CPU link, NCCL's route through host memory is the better one.

  | Qwen3.8-27B Q8_0, tokens/s, prompt 2048 / generation | stock NCCL | this fork |
  |---|---|---|
  | `all_reduce_perf`, three cards, 8-128 MiB | 2.33-2.38 GB/s | 1.51-1.54 GB/s (`readback` or `release`) |
  | RTX 3090 + V100 | 838 / 32.2 | 857 / 32.1 |
  | all three | **460 / 30.8** | 405 / 30.8 |

  One pair alone copies at 3.30 GB/s, but in a ring every card sends and receives at once, and all the card-to-card
  traffic turns at the CPU (about 1.5 GB/s per card here), while each card's own x4 link to host memory carries the
  shared-memory route at 2.4. **The fork pays off where a card's path to host memory is the bottleneck** (a card in a
  chipset slot: +29 % on the V100 + RTX 3090), **not when every card has CPU lanes**: measure both on your machine.

## Safe by default: every pair checked, `readback` everywhere

Since 2026-11-27 the fork does two things on its own that earlier needed the user:

- **It checks every pair before using it.** Before the first connection between two cards, each card writes 4 MiB into
  the other's memory, reads the end of it back across, and the other card checks its own memory word for word. A pair
  that fails is named in a warning and **goes through host memory** instead: two cards behind one chipset (their writes
  to each other vanish without an error), or a card whose memory cannot be imported (DRMShare's module not loaded).
  This works on the two lanes' large lane (`NCCL_DRMSHARE_SPLIT_BYTES`); with every size card to card and
  `NCCL_SHM_DISABLE=1` there is no other route, and NCCL stops with an error instead of giving wrong results.
- **It uses `readback` for every pair.** `release` stays as an opt-in (`NCCL_DRMSHARE_ORDER=release`), for machines
  where every card's link is fast.

Tested on four cards in one machine, NVIDIA's closed 580.178.04: a GTX 1070 Ti (Pascal) behind the B550 chipset (PCIe
3.0 x4), and an RTX 2060 (Turing), an RTX 3090 (Ampere) and a Tesla V100 (Volta) on a bifurcation splitter's CPU ports
(PCIe 3.0 x4 each).

- **The check** ran on the four pairs NCCL's ring connects, writes and read-backs both ways, all passed; it adds about
  0.15 s per pair to the start.
- **The fallback**: one pair refused on purpose (`NCCL_DRMSHARE_TEST_REFUSE`, a test setting): that pair's two
  connections went `via SHM/direct`, the other six `via DRM`, 0 wrong. Every pair refused for real (DRMShare's option
  switched off, so no card can import another's memory): the warning names the cause, everything goes through host
  memory at stock NCCL's speed, 0 wrong. Before this change the first was a hard error at the first large all-reduce,
  and a pair behind one chipset gave wrong results without any error.
- **Why `readback` for every pair.** `release` goes wrong whenever any link that carries peer writes is slow, also on
  pairs whose own links are fast. With the RTX 2060's port held at 2.5 GT/s and every other link at 8 GT/s, all
  card to card, 64 KiB-4 MiB x 3,000, f32:

  | Orderings | Wrong elements |
  |---|---|
  | four cards, `readback` on the 2060's two pairs, `release` on the other two | 175,296 / 90,144 / 114,204 (3 runs) |
  | four cards, `readback` on every pair | **0 / 0 / 0** |
  | RTX 3090 + V100 (both at 8 GT/s), `release`, while another program sends through the slow port | **25,376** |
  | the same RTX 3090 + V100, `release`, alone | 0 |
  | RTX 2060 + RTX 3090 (the slow pair), `release` / `readback` | 10 of 10 short runs wrong / 0 |

  A program cannot see what other programs send through the machine, so no check inside the fork can make `release`
  safe. Use it only where every card's link runs at 8 GT/s and x4 or wider and nothing sends through a slower one; with
  `release` set on a pair whose own link is slow, the fork warns.
- **What `readback` costs**: little. RTX 3090 + V100 on CPU lanes (x4 each), Qwen3.8-27B Q8_0, prompt 2048, tokens/s,
  2 rounds: stock NCCL 819-831, the fork with `release` 861-862, with `readback` 856-857 (0.5 % less); generation 32.2
  with every route; `all_reduce_perf` the same for both orderings (2.07-2.08 GB/s at 128 MiB). The 4 bytes read back
  per step are far from what stopped a V100 behind a chipset (bursts of 1 MiB:
  [troubleshooting](troubleshooting.md#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory)).
- **Links between bursts**: a GeForce card runs its link at 2.5 GT/s when idle. With a program running, the links in use
  stayed at 8 GT/s through 3-second pauses (sampled four times a second), and `release` held across them (0 wrong): an
  idle card's slow link only matters once it carries traffic.

## Faster on CPU lanes: both routes at once

Where every card has its own CPU link, the card-to-card route alone was slower than stock NCCL on three or more cards
(above). Since 2026-11-27 the fork can send part of the large lane's channels card to card and the rest through host
memory: `NCCL_DRMSHARE_CHANNEL_MIX=<d>:<s>` puts `d` of every `d+s` channels on DRMShare and `s` on NCCL's shared
memory. The same four cards as above (GTX 1070 Ti, RTX 2060, RTX 3090, V100, PCIe 3.0 x4 each), every result checked:

- **The card-to-card route is bandwidth-bound here, not latency-bound**: NCCL's buffer size (4-16 MiB, so fewer copies
  and fewer start costs) and channel count (1-4) changed nothing (four cards 1.42-1.45 GB/s, two 2.06-2.11).
- `all_reduce_perf` at 128 MiB, GB/s (busbw):

  | | four cards | RTX 3090 + V100 |
  |---|---|---|
  | stock NCCL | 2.10 | 2.07-2.14 |
  | stock NCCL, `NCCL_MIN_NCHANNELS=4 NCCL_MAX_NCHANNELS=4` | 2.14 | 2.21 |
  | the fork, card to card only | 1.43 | 2.08 |
  | the fork, mix `1:1` (two channels) | 1.92 | 2.17 |
  | **the fork, mix `1:3` with four channels** | **2.15** | **2.24** |
  | the fork, mix `3:1` with four channels | 1.64 | 2.06 |

- llama.cpp-drmshare, Qwen3.8-27B Q8_0, `-sm tensor -ub 2048`, prompt 2048 tokens/s (2 rounds); generation was the same
  on every route (20.1-20.6 on four power-capped cards, 32.1-32.3 on the pair):

  | | four cards (`-ts 4/3/16/23`, power-capped) | RTX 3090 + V100 (`-ts 12/15`) |
  |---|---|---|
  | stock NCCL | 621-624 | 821-831 |
  | stock NCCL, four channels | 644 | 824 |
  | the fork, card to card only | 544-545 | 856-861 |
  | **the fork, mix `1:3`, four channels** | **657-658 (+6 % over stock)** | **869-872 (+5 %)** |

- **Correct**: the back-to-back test through the mix on four cards, 4-32 MiB x 300, f32 and bf16, 0 wrong; perplexity
  identical chunk for chunk to stock NCCL **with four channels** (6.0012; with two channels both give 5.9937: four
  channels sum in another order, in stock NCCL too).

So on such a machine use

```bash
export NCCL_DRMSHARE_CHANNEL_MIX=1:3 NCCL_MIN_NCHANNELS=4 NCCL_MAX_NCHANNELS=4
```

It is an opt-in because the best ratio depends on the machine: where a card's own link to host memory is the narrow
one (the V100 in a chipset slot at the top of this page), the card-to-card route alone was far faster than host
memory, and an even split by channel would hold it back. The mix was not tried there.

## How it works

- **The transport** (`src/transport/drmshare.cc`) follows NCCL's P2P transport in its copy-engine mode. The receiving
  card's buffer is Vulkan memory exported twice: as a dma-buf, which the sending card's Vulkan imports through
  DRMShare, and as a file descriptor that the receiving card's CUDA maps for NCCL's kernel. The sending kernel writes
  each step into a local buffer; NCCL's proxy thread copies the step across with a copy engine, waits for its fence,
  and then raises the "data ready" mark that the receiving kernel polls.
- **The pair check** (`drmsharePair`, from NCCL's `canConnect`, once per pair): each card writes 4 MiB into the other's
  memory through DRMShare and reads the last 16 bytes back, and the receiving card copies its own memory out and
  compares every word. A pair that fails is refused; on the large lane NCCL then tries its shared-memory transport,
  which comes after DRMShare there. Both ends of a connection get the same answer. The links (each card's PCIe path to
  its root port in sysfs) are read for the log, and for a warning when `release` is set on a slow one. For two cards
  whose sysfs path has no bridge between the card and its CPU root port, the check then times writes and reads across
  (128 MiB each way, both cards at once) and records whether reads are 15 % faster; read mode when that holds for
  every pair of the job's cards on the machine (with one process per GPU every rank tells the others its pairs'
  results) ([read or write mode](#read-or-write-mode-chosen-by-the-fork)).
- **Ordering.** `readback` (default): after each copy, 4 bytes are read back from the destination (a PCIe read cannot
  pass the writes before it); a card in `NCCL_DRMSHARE_NOREAD` fetches the data itself instead, so it is never read
  across; a pair in read mode works the same way, both cards fetching. `release` (opt-in): every card pushes, and each
  copy ends with a Vulkan queue-family release to the other device. Each card has two copy queues, so pushing and
  fetching run side by side.
- **Simple protocol only.** NCCL's LL and LL128 protocols put their flags inside the data, which needs writes to land
  in order; a copy engine does not promise that. The small lane, which uses LL, stays on NCCL's shared memory.
- **Two lanes** (`NCCL_DRMSHARE_SPLIT_BYTES`): each communicator gets a companion over the same GPUs that may use only
  NCCL's P2P and shared-memory transports; every collective below the cut goes to the companion (all-gather and
  reduce-scatter by their total size). The companion never shares the parent's resources.
- **No CUDA call in the proxy's copy loop**: a CUDA call there can wait on a driver lock held by the program's own
  thread while it loads a CUDA module, while NCCL's kernel waits for the proxy: a hang.
- **Why not real P2P?** CUDA cannot be given a pointer into the other card's memory on this pair: no peer access
  between two generations, CUDA's dma-buf import exists only on Tegra Thor, and NVIDIA's closed 580 driver refuses to
  register another card's memory window as I/O memory. Vulkan, through DRMShare, can reach it: hence copy engines.

## Limits

- **One process per GPU** works since 2026-11-29; its own limits are in [that section](#limits-with-one-process-per-gpu).
- **Decode-sized transfers gain nothing**: below the lanes' cut (4 MiB) the fork is stock NCCL through host memory, so
  where CUDA P2P is possible, real P2P stays ahead on them (vLLM's decode: 87-97 % of P2P on three RTX 3090s, 95-98 %
  between two of them in read mode).
- **Read mode on three or more cards** only when every pair reads faster: with a card behind a chipset in the job, all
  cards write ([read or write mode](#read-or-write-mode-chosen-by-the-fork)); a machine where most pairs read faster
  and one does not loses read mode for all.
- **Tested on**: a Tesla V100 + RTX 3090 and a GTX 750 Ti + RTX 3090 on NVIDIA's closed 580 (where `release` failed on
  the Maxwell card and `readback` held: [Maxwell](#maxwell-a-gtx-750-ti-with-an-rtx-3090)), a V100 + GTX 1650 SUPER, and
  rings over three, four and five generations on 580 (Maxwell, Pascal, Volta, Turing, Ampere: [three-generations.md](three-generations.md)),
  three RTX 3090s on driver 615 for four hours ([above](#three-rtx-3090s-on-driver-615-a-four-hour-stress)), and with
  one process per GPU on three RTX 3090s (615) and a V100 + RTX 3090 + RTX 2060 (580), the latter also with the RTX
  3090 and the V100 on one split CPU slot; the choice of read or write mode on both of those machines. The
  pair check and the `readback` default on four of those cards ([safe by default](#safe-by-default-every-pair-checked-readback-everywhere)).
- **Not always faster**: on cards that all have their own CPU lanes, stock NCCL through host memory was faster than the
  card-to-card route alone ([three generations](#three-generations-a-v100-a-gtx-1650-super-and-an-rtx-3090)); there the
  channel mix makes the fork a few per cent faster than stock ([both routes at once](#faster-on-cpu-lanes-both-routes-at-once)),
  and the large gains come where a card's link to host memory is the narrow one.
- **A pair that cannot carry peer traffic goes through host memory.** Two cards behind one AMD or Intel chipset cannot
  reach each other ([troubleshooting](troubleshooting.md#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives));
  the pair check finds that and sends that pair through NCCL's shared memory on the large lane, the others card to
  card. Tested with one pair refused on purpose and with every import failing; two real cards behind one chipset were
  not in the machine for this test. With every size card to card and `NCCL_SHM_DISABLE=1`, NCCL stops with "No
  transport found" for such a pair.
- **Outside the Vulkan specification**: NVIDIA's Vulkan driver lists a dma-buf and an opaque file descriptor as not
  compatible for one allocation; the transport exports one allocation as both, which works on 580 (every result
  checked) but could stop working in another driver version.
- **Copy-engine latency**: a copy across takes 28-45 µs to start and finish, so transfers below about 2 MiB are faster
  through host RAM; that is why the two lanes exist.
- The rest of DRMShare's limits apply: the board must carry peer traffic, and a V100 in a chipset slot must not be read
  across in large bursts (the default `readback` reads 4 bytes per step; `NCCL_DRMSHARE_NOREAD` avoids even that).
  Name that card alone: naming both cards of a pair where one is behind an AMD chipset reset a B550 machine
  ([troubleshooting](troubleshooting.md#the-machine-resets-data-fabric-sync-flood)).
