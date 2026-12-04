<a id="nccl-with-memory-sharing-an-nccl-fork-for-pairs-cuda-cannot-connect"></a>
# The NCCL fork: llama.cpp, PyTorch and vLLM across cards CUDA will not pair

- **What you get:** llama.cpp, PyTorch or vLLM, with one model split across your cards, sends its data straight from
  card to card instead of [through system RAM](glossary.md#the-detour-through-system-ram). On a Tesla V100 + RTX 3090
  that made vLLM about 15 % faster on prompts, and GPT training 20-26 % faster on such pairs. One chat stream gained
  nothing, llama.cpp gains more from [its own faster settings](#faster-llamacpp-vramshares-tensor-parallel-changes),
  and not every machine gains ([limits](#limits)).
- **Who it is for:** you run a CUDA program across cards CUDA will not pair: a Tesla V100 or a GTX 750 Ti beside an
  RTX 3090, or any older card beside a newer one. Where CUDA pairs your cards (two RTX 3090s, say), follow
  [the P2P guide](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus): you need no fork there, with
  [one exception](#with-real-cuda-p2p-too-p2p-for-small-calls-read-mode-for-large-ones).
- **What you need first:** VRAMShare working on your cards, up to
  [the copy test of guide.md](guide.md#8-copy-between-the-two-cards). The fork itself is a download. Every item, with
  its check: [What you need](#what-you-need).

[NCCL](glossary.md#nccl) is NVIDIA's library that moves data between cards for CUDA programs. Between two cards that
CUDA refuses to pair, such as a Tesla V100 and an RTX 3090, NCCL has no direct route and goes through system RAM.
This page sets up **a fork of NCCL 2.32.7 with one more transport**, NCCL's word for a route. The transport moves
NCCL's data card to card through VRAMShare's shared memory. The [fork](glossary.md#nccl-fork) is a drop-in
`libnccl.so.2`, so programs need no change.

The whole path, from the BIOS to your program running, is on one page: [guide.md](guide.md). This page has every
detail of the NCCL fork:

- **llama.cpp**: steps 1-5 below. They set the fork up for llama.cpp's CUDA backend, which runs one process for all
  cards.
- **PyTorch, vLLM** and other programs with
  [one process per card](glossary.md#one-process-for-all-cards-or-one-process-per-card): step 1, then
  [one process per GPU](#one-process-per-gpu-pytorch-vllm-torchrun-mpirun), which lists the few more things they need.
- **Every setting** is in [nccl-reference.md](nccl-reference.md), and **every measurement** in
  [results/nccl.md](results/nccl.md).
- **How it works**, in one sentence: the cards' [copy engines](glossary.md#copy-engine), driven through
  [Vulkan](glossary.md#cuda-and-vulkan), do the copying, and CUDA itself still sees no
  [peer access](glossary.md#p2p-peer-to-peer-peer-access). The rest is in
  [nccl-reference.md](nccl-reference.md#how-it-works).

## What you need

- **Cards CUDA will not pair.** Where CUDA already offers peer access, stock NCCL is the simple route. The fork adds
  something there only in one case: [with real CUDA P2P too](#with-real-cuda-p2p-too-p2p-for-small-calls-read-mode-for-large-ones).
- **VRAMShare working on your cards.** Check: `cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf` prints `Y`,
  and VRAMShare's copy test passes. Its [`nvidia-drm`](glossary.md#kernel-module-nvidia-drm), a part of NVIDIA's
  driver, is then loaded with `peer_vidmem_dmabuf=1`. [volta-dmabuf.md](volta-dmabuf.md) sets it up for a Tesla V100,
  a Pascal card (GTX 10 series) or a Maxwell card (GTX 750 Ti), and [dmabuf-615.md](dmabuf-615.md) for Turing cards
  (RTX 20 series) and newer. The glossary lists the [generation names](glossary.md#card-generations). It can be
  loaded by hand or at every boot ([boot-install.md](boot-install.md)).
- **Access to the cards' render nodes, for every program that uses the fork.** A render node is the file a program
  opens to reach a card: `/dev/dri/renderD*` (group `render`, mode 0660).
  - A user: `sudo usermod -aG render $USER`, then log in again.
  - A systemd service: `SupplementaryGroups=render` in its unit. A service user is in no such group, and a desktop
    login's own access to the cards does not reach it.
  - A container: pass the render nodes in.

  Without that access every pair goes through system RAM. The results stay right. The fork says why in a warning,
  shown with `NCCL_DEBUG` set, and once on standard error when `NCCL_DEBUG` is off. The reason: NVIDIA's Vulkan offers
  [dma-bufs](glossary.md#dma-buf), the shared pieces of memory, only to a process that can open the render nodes.
- **Vulkan on both cards**: the Vulkan loader and NVIDIA's Vulkan driver. Check: `vulkaninfo --summary` lists both
  cards. The fork's library needs the loader (`libvulkan1`) even with the transport off. Building the fork needs the
  headers too: `sudo apt install libvulkan-dev`.
- **To build the fork or llama.cpp: a CUDA toolkit that builds for both cards.** The downloaded fork needs no toolkit.
  A Tesla V100 (sm_70), a Pascal card or a Maxwell card (a GTX 750 Ti is sm_50) needs CUDA 12.x: CUDA 13 dropped
  Maxwell, Pascal and Volta. Ubuntu's `nvidia-cuda-toolkit` (12.4 on 26.04) works.
- **A program that uses NCCL**: llama.cpp's CUDA backend built with NCCL (step 2), PyTorch or vLLM.

<a id="1-build-the-nccl-fork"></a>
## 1. Get the NCCL fork: download it, or build it

This gives you the fork's `libnccl.so.2` in a directory that the later steps find as `$NCCL_DIR`.

**Download it.** The fork's [releases](https://github.com/Cinderella-Man/nccl-vramshare/releases) carry the library
in two builds. Each has every collective, NCCL's name for an [all-reduce](glossary.md#all-reduce) and its relatives,
so one download serves llama.cpp, PyTorch and vLLM. Which one:

- With a Tesla V100 (Volta), a Pascal card or a Maxwell card in the set, take the CUDA 12 build. CUDA 13 dropped them.
- With Turing or newer cards only, either build works. Only the CUDA 13 one has code for Blackwell cards (RTX 50xx).
- Both run on x86_64 Linux with glibc 2.35 or newer: Ubuntu 22.04 and newer, Debian 12 and newer.

```bash
R=https://github.com/Cinderella-Man/nccl-vramshare/releases/download/v2.32.7-vramshare.4
A=nccl-vramshare-2.32.7-8189a36-cuda12.9-x86_64       # or nccl-vramshare-2.32.7-8189a36-cuda13.5-x86_64
wget $R/$A.tar.xz $R/SHA256SUMS
sha256sum -c --ignore-missing SHA256SUMS
tar xf $A.tar.xz
export NCCL_DIR=$PWD/$A                              # lib/libnccl.so.2, include/nccl.h
```

Expected: `sha256sum` prints `OK` for the archive, and `$NCCL_DIR/lib/libnccl.so.2` exists.

What each archive holds:

| Archive | GPU code for | Driver |
|---|---|---|
| `nccl-vramshare-2.32.7-8189a36-cuda12.9-x86_64.tar.xz` | Maxwell to Ada: GTX 750 Ti and GTX 9xx (sm_50), Pascal (sm_60 and sm_61), Tesla V100 (sm_70), Turing (sm_75), Ampere (sm_80 and sm_86), Ada (sm_89). Newer cards (Hopper, Blackwell) run its PTX, portable code that is compiled the first time a program starts: 5.6 minutes on an RTX 5070 Laptop, then 1 s from CUDA's cache | one that runs CUDA 12 |
| `nccl-vramshare-2.32.7-8189a36-cuda13.5-x86_64.tar.xz` | Turing to Blackwell: sm_75, sm_80, sm_86, sm_89, sm_90 (Hopper), sm_100 and sm_120 (Blackwell: RTX 50xx) | 580 or newer |

The archive's README lists the cards and drivers again. Its BUILDINFO says how it was built: in NVIDIA's CUDA image on
Ubuntu 22.04, by [tools/nccl-release/build.sh](../tools/nccl-release/build.sh), which rebuilds it.

The archives are built from the fork's commit that is pinned here as `tools/nccl-vramshare`:
[Cinderella-Man/nccl-vramshare](https://github.com/Cinderella-Man/nccl-vramshare), branch `2.32.7-vramshare`. That is
NVIDIA's `v2.32.7-1` tag plus 79 commits. What each one added is in the [changelog](../CHANGELOG.md).

**Or build it**, for your cards only:

```bash
git submodule update --init --depth 1 tools/nccl-vramshare
make -C tools/nccl-vramshare -j8 src.build NVCC_GENCODE="-gencode=arch=compute_70,code=sm_70 -gencode=arch=compute_86,code=sm_86"
export NCCL_DIR=$PWD/tools/nccl-vramshare/build       # lib/libnccl.so.2, include/nccl.h
```

- Put your cards' compute capabilities, CUDA's numbers for the generations, in `NVCC_GENCODE`: 5.0 for a GTX 750 Ti,
  7.0 for a Tesla V100, 7.5 Turing, 8.6 RTX 30, 8.9 RTX 40.
- With Ubuntu's toolkit instead of NVIDIA's (`/usr/local/cuda`), add `CUDA_HOME=/usr CUDA_LIB=/usr/lib/x86_64-linux-gnu
  CUDA_INC=/usr/include`. Add `CUDARTLIB=cudart` too if `/usr/lib/x86_64-linux-gnu/libcudart_static.a` is missing.
- To build only what llama.cpp uses, which is much faster, add
  `ONLY_FUNCS="AllReduce Sum f32 * *|AllReduce Sum bf16 * *|SendRecv"`. PyTorch and vLLM need more
  ([one process per GPU](#what-it-needs-beyond-the-one-process-setup)).
- The library lands in `tools/nccl-vramshare/build/lib/libnccl.so.2.32.7`.

The steps below find the fork through `$NCCL_DIR`, downloaded or built.

## 2. Build llama.cpp with NCCL

This gives you a llama.cpp whose CUDA backend exchanges data through NCCL, and so through the fork. Any llama.cpp
with the CUDA backend's NCCL support builds against the fork as against NCCL itself: the ABI, the library's interface,
is the same. This example uses the copy pinned here as `tools/llama.cpp`
([llama.cpp-vramshare](https://github.com/Cinderella-Man/llama.cpp-vramshare)), which also carries the changes of
[the faster run](#faster-llamacpp-vramshares-tensor-parallel-changes). Fetch that copy with
`git submodule update --init --depth 1 tools/llama.cpp`, then build it from this repository's directory:

```bash
cmake -S tools/llama.cpp -B tools/llama.cpp/build-cuda -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_CUDA_NCCL=ON \
  -DNCCL_ROOT=$NCCL_DIR -DCMAKE_CUDA_ARCHITECTURES="70;86"
cmake --build tools/llama.cpp/build-cuda -j8 --target llama-bench llama-perplexity llama-server
```

Put your cards' compute capabilities in `CMAKE_CUDA_ARCHITECTURES`: 50 for a GTX 750 Ti, 70 for a Tesla V100,
75 Turing, 86 RTX 30, 89 RTX 40.

Expected: CMake's output says `Found NCCL`. Without it, llama.cpp builds without NCCL, silently. CMake finds the fork
through `$NCCL_DIR`, so check that it is still set in this shell.

## 3. Run

This runs one model across your cards through the fork, here with llama.cpp's benchmark:

```bash
export LD_LIBRARY_PATH=$NCCL_DIR/lib
export NCCL_VRAMSHARE_TRANSPORT=1
export NCCL_VRAMSHARE_SPLIT_BYTES=4194304    # 2097152 with NCCL_VRAMSHARE_ORDER=release
export NCCL_VRAMSHARE_DIRECT=1               # drivers 580 (closed) and 615; leave it out on others for now
tools/llama.cpp/build-cuda/bin/llama-bench -m model.gguf -ngl 99 -sm tensor -p 2048 -n 128
```

`-sm tensor` is llama.cpp's [tensor parallel](glossary.md#tensor-parallel-tensor-split-layer-split) mode: every card
works on every layer, and the cards exchange results after each one. That exchange is what the fork speeds up. With a
layer split the cards exchange little, and a faster route gains nothing.

| Setting | What it does |
|---|---|
| `NCCL_VRAMSHARE_TRANSPORT=1` | Turns the transport on. Without it the fork behaves as stock NCCL 2.32.7. |
| `NCCL_VRAMSHARE_SPLIT_BYTES=4194304` | [Two lanes](glossary.md#read-mode-write-mode-direct-mode-the-two-lanes), so that token generation does not slow down. A call is one exchange between the cards. Calls of 4 MiB and more, as in reading a prompt, go card to card by copy engine; smaller ones, as in generating tokens, go through NCCL's shared system RAM, or with `NCCL_VRAMSHARE_DIRECT=1` card to card too. A copy engine takes 28-45 µs to start and finish, too slow for the many small calls of token generation. **Three cards with one behind the chipset: `16777216`** (prompts as fast as CUDA P2P there, [below](#direct-mode-small-calls-card-to-card-too)). Set it only together with `NCCL_VRAMSHARE_TRANSPORT=1`. |
| `NCCL_VRAMSHARE_DIRECT=1` | The small calls go card to card as well. Every pair tested got faster small calls, and vLLM's token generation ran as fast as with CUDA P2P. Tested on drivers 580 ([closed](glossary.md#closed-driver-open-kernel-modules)) and 615. How: NCCL's own kernels, its GPU code, write into the other card's memory, through VRAMShare's import ([direct mode](#direct-mode-small-calls-card-to-card-too)). |
| `NCCL_VRAMSHARE_ORDER` | Leave the default, `readback`: it is safe on every link tested. `release` is a little faster but lets wrong data through when any link that carries peer writes is slow. Change it only if [nccl-reference.md](nccl-reference.md#nccl_vramshare_order-readback-or-release) says your machine qualifies. |

The fork also checks every pair of cards before it uses it. A pair that fails goes through system RAM, named in a
warning. Every other setting, and how the check and the ordering work: [nccl-reference.md](nccl-reference.md#settings).

Some machines take one more setting, each in its own section below:

- **PyTorch or vLLM**: [one process per GPU](#one-process-per-gpu-pytorch-vllm-torchrun-mpirun).
- **Three or more cards, each in its own [CPU slot](glossary.md#cpu-slot-cpu-lanes-chipset-slot)**:
  [both routes at once](#faster-on-cpu-lanes-both-routes-at-once).
- **CUDA P2P works on the machine too**:
  [P2P for small calls, read mode for large ones](#with-real-cuda-p2p-too-p2p-for-small-calls-read-mode-for-large-ones).
- **A Tesla V100 in a chipset slot**: one more setting can protect it ([limits](#limits)).

<a id="faster-llamacpp-drmshares-tensor-parallel-changes"></a>
### Faster: llama.cpp-vramshare's tensor-parallel changes

On the Tesla V100 + RTX 3090 these changes matter more than the fork. With stock NCCL they raise 2048-token prompts
from 720 to about 975 tokens/s. The fork with `NCCL_VRAMSHARE_ORDER=release` adds about 5 % on top
([results](results/nccl.md#tesla-v100--rtx-3090-all-reduce-and-llamacpp)).

They are four changes to llama.cpp's tensor parallelism, carried by the copy pinned as `tools/llama.cpp`. They are for
cards linked through system RAM or a slow slot. They change nothing unless their settings are on, and they help with
stock NCCL too. With the fork's settings above, add:

```bash
export GGML_CUDA_ALLREDUCE=split   # small all-reduces by llama.cpp's own path, large ones by NCCL
export GGML_META_ASYNC_AR=1        # a layer's all-reduces overlap the next part of its work
tools/llama.cpp/build-cuda/bin/llama-bench -m model.gguf -ngl 99 -sm tensor -ts 3/1 -ub 2048 -p 2048 -n 128
```

The P2P guide's
[llama.cpp section](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus#more-speed-tensor-parallel-changes-in-a-llamacpp-copy-experimental)
explains each change.

- `-ts 3/1` gives three quarters of each layer to CUDA device 0. CUDA numbers the fastest card first, here the RTX
  3090; llama.cpp lists the devices in that order when it starts. Split by your cards' speed. On this pair `-ts 3/1`
  is the best for prompts and `-ts 3/2` for generation, at about 37 tokens/s.
- On cards with different amounts of memory, split by memory first. Without `-ts`, `-sm tensor` gives every card an
  equal share of each layer, so the smaller card runs out first. llama.cpp's automatic fit (`--fit`) does not handle
  `-sm tensor`. llama.cpp-vramshare warns about it when it loads and prints a split by memory.
- The overlap needs batches of 1,024 tokens or more (`-ub 1024` or `-ub 2048`). It cuts each layer into two chunks of
  tokens, so far only for the Qwen3.5 / 3.8 family (`qwen35` in llama.cpp). Other models still get the two lanes.

For a server, use the split for chat. At `-ts 3/1` the RTX 3090 has no room left for a 32k context with this model:

```bash
tools/llama.cpp/build-cuda/bin/llama-server -m model.gguf -ngl 99 -sm tensor -ts 3/2 -ub 2048 -b 2048 -c 32768
```

llama-server's speed was not measured: the numbers on these pages are llama-bench's.

## 4. Check that it is used

This shows whether the data really goes card to card. A pair that falls back to system RAM still gives right results,
so only the log tells:

```bash
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT tools/llama.cpp/build-cuda/bin/llama-bench -m model.gguf -ngl 99 -sm tensor -p 2048 -n 16 -r 1 2>&1 | grep -E 'VRAMShare|via'
```

Expected:

- one line per card: `VRAMShare: CUDA device 0 = Vulkan NVIDIA GeForce RTX 3090, copy queues: ...`
- one line per pair of cards: `VRAMShare: CUDA devices 0 (0000:2C:00.0) and 1 (0000:2D:00.0): writes and read-backs
  across checked both ways; slowest links 8.0 GT/s x4 ..., ordering readback`. For two cards that both sit on CPU
  [root ports](glossary.md#root-port-host-bridge-socket), where a CPU slot enters the CPU, it goes on with what it
  measured: `both ways at once: writing across 16.20 GB/s, reading across 21.00 GB/s`.
  With a card behind a chipset it says `write mode (read mode only between two GPUs directly on CPU root ports; ...)`.
- one line with what the fork chose for all the pairs: `read mode on every pair (...)`, or
  `write mode on every pair: 1 of 3 pairs ... read faster, ...`
- connection lines `via VRAM`, made at the first large all-reduce. Without `NCCL_VRAMSHARE_DIRECT=1` the small lane's
  lines say `via SHM/direct`, which is system RAM. With it they say `via VRAM` too
  ([direct mode](#direct-mode-small-calls-card-to-card-too) has both wordings).

When it differs:

- **A pair that failed the check** has a warning saying why, and its large-lane connections say `via SHM/direct` too.
- **No `via VRAM` at all**: check `NCCL_VRAMSHARE_TRANSPORT` and that VRAMShare's module is loaded. The warnings say
  which.
- **Only when the program runs as a service or in a container**: it cannot open the render nodes
  ([troubleshooting](troubleshooting.md#nccl-every-pair-goes-through-host-memory-only-in-a-service)).

**A program that must keep `NCCL_DEBUG` unset**, such as one whose standard output is its own protocol: the fork
writes the first pair that does not get VRAMShare to standard error, once:
`NCCL VRAMShare: ... (the first pair without VRAMShare in this process; NCCL_DEBUG=WARN shows each)`. No such line means
every pair it checked got VRAMShare. While the program runs, the kernel lists VRAMShare's buffers:

```bash
sudo awk 'NR > 3 && /^[0-9]/ {print $1, $5}' /sys/kernel/debug/dma_buf/bufinfo | sort | uniq -c
```

The fork's large-lane buffers are exported by `nvidia_drm`, 16 MiB each (`16777216`), one per pair and direction: six
for three cards. A desktop's own screen buffers are listed there too. If the file is missing, mount debugfs first:
`sudo mount -t debugfs none /sys/kernel/debug`.

## 5. Check that the results are right

These checks show that the model gets the same numbers through the fork as without it, on your own cards:

- **NCCL's own test**, every result compared: build [nccl-tests](https://github.com/NVIDIA/nccl-tests) against the
  fork (`make MPI=0 NCCL_HOME=$NCCL_DIR`), then run `./build/all_reduce_perf -g 2 -b 8K -e 256M -f 2 -n 50 -c 1`.
  Expected: the `#wrong` columns must be 0.
- **Back to back**: [`tools/stale_test.cu`](../tools/stale_test.cu) runs thousands of all-reduces back to back and
  checks every element. It caught the early bug, which nccl-tests' check did not
  ([why](results/nccl.md#the-back-to-back-test)). Build it with `nvcc -O2 -arch=native stale_test.cu -o stale_test
  -I<nccl>/build/include -L<nccl>/build/lib -lnccl`, then run `./stale_test 65536 4194304 3000` with the fork's
  settings. Expected: its last line says `stale_test: every element right`. To send every size through the transport,
  leave out the split and add `NCCL_SHM_DISABLE=1 NCCL_NET_DISABLE_INTRA=1 NCCL_PROTO=Simple`.
- **llama.cpp's perplexity** with and without the `NCCL_VRAMSHARE_` variables. With two cards the sums come out the same
  in either order, so every chunk should be identical.

Why this needs a check: the transport has to get PCIe's ordering right. A copy engine reports "done" when its writes
have left. On a link with relaxed ordering, the "data ready" mark could be seen before the data. An early version of
the fork had exactly that bug: one step was read early. The default ordering, `readback`, gave 0 wrong on every
machine and link tested ([nccl-reference.md](nccl-reference.md#nccl_vramshare_order-readback-or-release)).

## One process per GPU: PyTorch, vLLM, torchrun, mpirun

The fork also works when each card is driven by its own process, as PyTorch's DDP (`torchrun`), vLLM's tensor
parallelism and `mpirun` run it. Nothing changes in the program, and the settings above apply.

**Where CUDA P2P is possible, take it.** It needs no fork, and it is the fastest for decode, which is
[generating tokens](glossary.md#prompt-processing-and-generation).

### What it needs, beyond the one-process setup

- **PyTorch and vLLM bring their own NCCL** in a pip wheel. Point them at the fork:

  ```bash
  export LD_PRELOAD=$NCCL_DIR/lib/libnccl.so.2
  export VLLM_NCCL_SO_PATH=$LD_PRELOAD          # vLLM only: its own NCCL wrapper
  export NCCL_VRAMSHARE_TRANSPORT=1 NCCL_VRAMSHARE_SPLIT_BYTES=4194304 NCCL_VRAMSHARE_DIRECT=1
  torchrun --nproc_per_node=2 train.py
  ```

  Check that it is used: `NCCL_DEBUG=INFO` prints `NCCL version 2.32.7`, not the wheel's, and `via VRAM` lines.
- **Every process's user can open its card's DRM render node** (`/dev/dri/renderD*`), as in
  [What you need](#what-you-need). Without it the fork warns "its Vulkan device offers no
  VK_EXT_external_memory_dma_buf ..." and that card's pairs go through system RAM, with right results.
- **The same `NCCL_VRAMSHARE_*` settings in every process**, as for NCCL's own settings. `torchrun`, vLLM and `mpirun`
  pass the environment on. If they differ, the fork keeps NCCL's buffer sizes and transports and says so.
- **The NCCL build, if you built the fork yourself**: PyTorch and vLLM call more collectives than llama.cpp. Build
  without `ONLY_FUNCS`, or add at least
  `AllReduce Sum f16 * *|AllReduce Sum i64 * *|AllReduce MinMax i64 * *|AllGather * *|Broadcast * *` to step 1's
  list. The downloaded fork has them all.
- **With a Tesla V100, set `CUDA_DEVICE_MAX_CONNECTIONS=1`**, at least in the V100's process. Without it, PyTorch's
  DDP on the V100 + RTX 3090 gained 1.26x instead of 1.42x, and three cards fell behind stock NCCL. The cause: with
  CUDA's default of several hardware queues, work waiting on another stream slows the fork's copies on a V100 by
  1-2 ms per all-reduce. DDP does exactly that: it starts each bucket's all-reduce while the backward pass still runs.
  Newer cards do not show it. Stock NCCL costs 0-1 % with the setting.
- **vLLM**:
  - Its own all-reduce, its [custom all-reduce](glossary.md#vllms-own-all-reduce-custom-all-reduce), needs CUDA P2P
    and turns itself off without it, so on cards CUDA will not pair the fork carries every sum.
    `--disable-custom-all-reduce` makes that explicit. Where CUDA P2P works too, keep it on with identical cards on
    CPU lanes and turn it off otherwise ([vLLM where CUDA P2P works too](#vllm-where-cuda-p2p-works-too-keep-vllms-own-all-reduce)).
  - vLLM's own builds have no code for a Tesla V100 (sm_70): 0.33 and newer come for CUDA 13 only, and its CUDA 12.9
    builds left Volta out too. On a V100 it runs through [volta-forever](glossary.md#volta-forever)
    ([below](#vllm-on-a-tesla-v100-through-volta-forever)): its `main` in one process, its release v0.1.6 one process
    per card. Pascal and older cards run no vLLM.
  - A Turing card beside an Ampere one (RTX 2060 + RTX 3090) needs `--dtype float16`, since Turing has no bf16. It also
    needs `--attention-backend TRITON_ATTN`. Otherwise vLLM picks FlashAttention from the first card, the Turing card's
    worker fails ("FlashAttention only supports Ampere GPUs"), and the engine waits forever.
  - A small card may need a higher `--gpu-memory-utilization` to keep room for its KV cache: 0.9 on the 6 GB RTX 2060.
- **Small cards**: the large lane's 16 MiB buffers take about 48 MiB more video memory per card than NCCL's 4 MiB.
  `NCCL_VRAMSHARE_BUFFSIZE=0` keeps NCCL's size, for a 2 GB GTX 750 Ti, say.
- **In a container**: NVIDIA's Vulkan driver and the render nodes come with the Container Toolkit's `graphics`
  capability: `NVIDIA_DRIVER_CAPABILITIES=compute,utility,graphics`, or `all`.
  - The image needs the Vulkan loader and what NVIDIA's Vulkan driver loads:
    `apt install libvulkan1 libegl1 libglvnd0 libx11-6 libxext6`. Without `libegl1` Vulkan finds no device, and the
    fork warns and goes through system RAM.
  - Give NCCL room in `/dev/shm`: `--shm-size 1g` or `--ipc host`.
  - One container for all ranks (`torchrun` or vLLM inside) runs at the same speed as bare metal. vLLM's own images
    carry what its Triton kernels build with at start; a minimal image needs `gcc libc6-dev python3-dev` too.
  - One container per card needs `--network host` (NCCL passes file descriptors over abstract Unix sockets),
    `--uts host` (or the same `NCCL_HOSTID`), `--ipc host`, and **`NCCL_CUMEM_HOST_ENABLE=0`**. With NCCL's default
    cuMem host memory, stock NCCL itself fails in that layout ("invalid device ordinal").

### vLLM on a Tesla V100, through volta-forever

vLLM's own builds have no code for a Tesla V100. [volta-forever](https://github.com/nbald/volta-forever) runs them on
one: it is a layer in front of NVIDIA's `libcuda` that adapts CUDA 13 programs' GPU code for Volta when they load it.

**What the fork gains there:** on the Tesla V100 + RTX 3090, with volta-forever's `main`, the fork was +15.6 % on
prompts and +7 % at batch-32 decode and in `vllm serve` against stock NCCL, with the same answers. With `main`, one
process tree was as fast as one process per card, prefill about 1 % faster
([results](results/nccl.md#vllm-on-a-tesla-v100-through-volta-forever)). Both ways of starting it were tested on that
pair, both cards on CPU ports of a [split slot](glossary.md#riser-oculink-bifurcation-splitter), with NVIDIA's closed
580.178.04 and vLLM 0.34 with its CUDA 13 PyTorch: volta-forever's `main` at `2cd5e9b` on 2026-12-01, v0.1.6
(`3acad54`) on 2026-11-29. The fork's pair check and read mode work as they do otherwise: vLLM's workers are a
process per card either way.

With a V100 beside a newer card, how vLLM starts depends on the volta-forever you have:

- **Its `main`, built from source (since `c37caa2`, 2026-11-30): one process tree, vLLM's own start**, every card
  through volta-forever ([below](#with-volta-forevers-main-one-process)).
- **Its release v0.1.6: one process per card**, volta-forever only in the V100's, started by
  [tools/vllm-volta](../tools/vllm-volta) ([below](#with-volta-forever-v016-one-process-per-card)).

Not usable: vLLM's batch-invariant mode, far too slow on the V100 through the layer. Not tried: volta-forever's
`VF_TRITON_TC=1`, larger models, two V100s (volta-forever's own tests ran SGLang on two).

#### With volta-forever's main: one process

This is vLLM's own start, all cards in one process tree. Build volta-forever from its `main` as its author gives it
([its README](https://github.com/nbald/volta-forever#build-and-test): Rust 1.88 or later and GCC; `fetch-all.sh redist`
downloads NVIDIA's CUDA 12.9.2 and 13.5.0 libraries, about 12 GB):

```bash
git clone https://github.com/nbald/volta-forever && cd volta-forever
scripts/build.sh && scripts/fetch-all.sh redist && scripts/build-forwarders.sh && scripts/vf doctor
```

Then start vLLM through its `scripts/vf` (link it into `PATH` as `vf`), all cards in one process tree:

```bash
export NCCL_VRAMSHARE_TRANSPORT=1 NCCL_VRAMSHARE_SPLIT_BYTES=4194304 CUDA_DEVICE_MAX_CONNECTIONS=1
export VF_AUDIT_MAP=libnccl.so.2=$NCCL_DIR/lib/libnccl.so.2
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2    # the RTX 3090 (GPU 1) and the V100 (GPU 2)
# an OpenAI-compatible server on port 8000
vf vllm serve Qwen/Qwen2.5-1.5B-Instruct --tensor-parallel-size 2 \
  --dtype float16 --attention-backend TRITON_ATTN --disable-custom-all-reduce
# or your own program, with LLM(..., tensor_parallel_size=2)
vf python offline.py
```

- `VF_AUDIT_MAP` gives every process of the tree the fork, step 1's CUDA 12 build with code for both cards, in place
  of the CUDA 13 NCCL that PyTorch and vLLM bring. Under `vf` it is the one setting needed: `LD_PRELOAD` and
  `VLLM_NCCL_SO_PATH` change nothing there. A CUDA 12 NCCL is needed: vLLM's own CUDA 13 one has no V100 code, so
  volta-forever hands it to the driver as PTX, which the driver compiled for 14 minutes before the server answered.
- `CUDA_DEVICE_MAX_CONNECTIONS=1` for the V100 ([above](#what-it-needs-beyond-the-one-process-setup)).
- The cards in either order: the V100 first or last gave the same speed.

Why it has to be `main`: version 0.1.6 breaks cuBLAS on the newer card
([below](#with-volta-forever-v016-one-process-per-card)). Its `main` fixes that
([nbald/volta-forever#27](https://github.com/nbald/volta-forever/issues/27)): in a process with a V100 and a
newer card, a library keeps each card's own code, and the driver picks per card.

#### With volta-forever v0.1.6: one process per card

[tools/vllm-volta](../tools/vllm-volta) starts a process per card. Each process sees only its own card, the
V100's through volta-forever, and every one uses the same NCCL:

```bash
export NCCL_VRAMSHARE_TRANSPORT=1 NCCL_VRAMSHARE_SPLIT_BYTES=4194304
# an OpenAI-compatible server on port 8000: rank 0 on the RTX 3090 (GPU 1), rank 1 on the V100 (GPU 2)
tools/vllm-volta --gpus 1,2 --nccl $NCCL_DIR serve Qwen/Qwen2.5-1.5B-Instruct \
  --dtype float16 --attention-backend TRITON_ATTN
# or your own program, with LLM(..., tensor_parallel_size=2, distributed_executor_backend="external_launcher")
tools/vllm-volta --gpus 1,2 --nccl $NCCL_DIR run python offline.py
```

- `--gpus`: the cards in rank order, by `nvidia-smi`'s numbers. Rank 0 prints and serves. `--dry-run` prints each
  process's environment and command, and starts nothing.
- `--nccl`: the NCCL of every process, with code for both cards: step 1's CUDA 12 build, downloaded or built. For the
  comparison through system RAM, build stock NCCL the same way. PyTorch and vLLM get it through `LD_PRELOAD` and
  `VLLM_NCCL_SO_PATH`, volta-forever through `VF_AUDIT_MAP=libnccl.so.2=...`, in place of its own CUDA 12 NCCL.
- volta-forever's `vf` must be on the `PATH` (its `install.sh` puts it in `~/.local/bin`), or give `--vf <path>`.
- `serve` runs `vllm serve` once per card in vLLM's multi-node mode, a "node" per card on this one machine
  (`--nnodes 2 --node-rank 0` and `1`, `--headless` on the V100's). The other `vllm serve` arguments pass through.
- `run` sets `RANK`, `WORLD_SIZE`, `LOCAL_RANK`, `MASTER_ADDR` and `MASTER_PORT` as `torchrun` does, for vLLM's
  `external_launcher`. [tools/nccl-bench/vllm_ab.py](../tools/nccl-bench/vllm_ab.py) `--external-launcher` is the
  benchmark in that form.
- With a V100 among the cards it sets `CUDA_DEVICE_MAX_CONNECTIONS=1`. The other ranks' output goes to
  `vllm-volta-logs/`. When one process fails the others are stopped, and Ctrl-C stops all.

Why not vLLM's own start: version 0.1.6 breaks cuBLAS in any process that runs on a newer card, with
`CUBLAS_STATUS_INTERNAL_ERROR`. That happens also with the RTX 3090 alone in the process: the machine code cuBLAS
loads for the newer card is replaced by code for the V100
([nbald/volta-forever#27](https://github.com/nbald/volta-forever/issues/27), fixed on its `main`, above). So
vLLM's own start, one environment for all its workers, fails.

### Limits with one process per GPU

- A process that dies keeps its peers waiting, as with any NCCL transport. The program's watchdog (PyTorch's NCCL
  timeout) aborts them. The dead process's receive buffers stay allocated in its card until the peers' communicators
  are destroyed: the imported dma-buf holds them.
- Processes start and end on a card while its peer is mid-transfer more often than with one process. A Tesla V100
  behind an AMD chipset can halt when read in large bursts while a program starts or ends on it. Keep `readback`
  (4 bytes per step), or name that card alone in `NCCL_VRAMSHARE_NOREAD`.
- Tested on two machines with 2 and 3 processes, PyTorch 2.14 and 2.15, vLLM 0.34. Not tested: more than three cards,
  multi-node jobs (the pair check talks only to cards of the same host), Pascal and Maxwell cards across processes.

## Read or write mode, chosen by the fork

**You set nothing here: the fork picks the faster direction for your board.** Each card either **writes** its data
into the other's memory (write mode) or **reads** the data it needs from the other's memory (read mode). Which
direction is faster depends on the board. Between two cards on CPU lanes, in slots wired straight to the CPU, reading
was 25-30 % faster than writing on both boards tested: an AMD X570 with a Ryzen 5000, and a B550 with a Ryzen 3000
and one x16 slot split four ways. On that split slot, writes from one port to the other ran no faster than system
RAM. With a card behind a chipset in the job, every pair writes.

- **What it chose** is in the log with `NCCL_DEBUG=INFO`. Per pair: `both ways at once: writing across 16.20 GB/s,
  reading across 21.00 GB/s`, or `write mode (read mode only between two GPUs directly on CPU root ports; ...)`. Then
  for all: `read mode on every pair (all 1 pairs of this host's 2 GPUs read faster; ...)`, or `write mode on every
  pair: 1 of 3 pairs of this host's 3 GPUs read faster, ranks 0 and 1 do not (...)`.
- **Off** with `NCCL_VRAMSHARE_AUTO_PULL=0`, and whenever `NCCL_VRAMSHARE_NOREAD` is set (your choice applies),
  `NCCL_VRAMSHARE_CHECK=0` or `NCCL_VRAMSHARE_ORDER=release`.
- **How it chooses**: the pair check also times both directions, both cards at once, as a ring moves data. Each card
  writes 128 MiB into the other's memory, then each reads 128 MiB from the other's: a warm-up round, then the best of
  two. A pair whose reads are at least 15 % faster reads faster. This adds about 0.3 s per such pair to the start.
- **One mode for all the cards**: read mode only when every pair of the job's cards on the machine reads faster.
  Otherwise every pair writes. A card that reads from one neighbour and writes to the other carries two hops of a ring
  with its copy engine while a neighbour's idles. Choosing per pair ran 22 % behind write mode on three RTX 3090s (one
  behind the chipset), and 1-7 % on three cards of the B550. Two cards on CPU lanes alone still read.
  `NCCL_VRAMSHARE_AUTO_PULL=2` lets each pair choose on its own.
- **Every process decides the same**: each sees every pair's result, so both ends of a connection always agree.
- **Only between two cards directly on CPU root ports.** With a chipset or a PCIe switch between a card and its root
  port, the fork does not even time reads. Reads through an AMD chipset are slow, and two cards reading each other's
  memory through a B550's chipset reset the machine
  ([troubleshooting](troubleshooting.md#the-machine-resets-data-fabric-sync-flood)). Such pairs stay in write mode.

## With real CUDA P2P too: P2P for small calls, read mode for large ones

This section is for a machine where CUDA already offers peer access between all your cards. That comes from the P2P
guide's [patched driver](glossary.md#stock-driver-patched-driver), or its
[patched copy of `libcuda`](glossary.md#the-shim-the-patched-copy-of-libcuda) for two generations. NCCL's own P2P
transport takes the cards there. There are three ways to run on such a machine:

- **With RTX 30 cards only, the fork as it comes is the fastest.** With VRAMShare's transport off it runs over CUDA
  P2P, reads where that is faster, and adds two cards' mid-sized sums with a kernel of its own
  ([faster over CUDA P2P](#faster-over-cuda-p2p-rtx-30-cards-on-one-machine)). Nothing to set.
- **Stock NCCL is the simple route.** On two cards on AMD CPU lanes, give it `NCCL_P2P_READ_ENABLE=1`: that was about
  6 % faster on prompts and in training. Leave it off with a card behind a chipset: there it made large all-reduces
  43 % slower, and it applies to every pair.
- **The fork can use P2P and VRAMShare together.** That made it level with stock NCCL with `NCCL_P2P_READ_ENABLE=1`
  on two CPU-lane cards, and it reads only where its check measured reading faster. It needs
  [VRAMShare's option in the patched driver](#vramshares-option-in-the-patched-drivers-nvidia-drm). Every prebuilt
  release has it.

With VRAMShare's option in the patched driver, the fork uses both routes. NCCL's P2P takes the small lane: the card's
own stores beat a copy engine's start, so answers come out at P2P's speed. VRAMShare in read mode takes the large lane,
where the fork chose read mode.

The fork uses VRAMShare on such a machine only if VRAMShare's option is in the patched driver's
`nvidia-drm` too. An outside report with P2P on, an RTX 3060 + RTX 2070 ([P2P guide
#6](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/issues/6)), got `via P2P/direct pointer` from the
fork, as stock NCCL gives. Without `NCCL_VRAMSHARE_TRANSPORT=1` the fork takes NCCL's routes, with the [small-call
changes](#faster-on-every-route-small-calls-and-cards-that-were-idle-at-the-start).

With `NCCL_VRAMSHARE_OVER_P2P=auto`, the default:

- **In read mode**: the large lane tries VRAMShare before P2P, and the small lane takes P2P. The log says
  `CUDA P2P works too; the large lane tries VRAMShare first (NCCL_VRAMSHARE_OVER_P2P=auto), the small lane takes P2P`,
  and the connection lines say `via VRAM` and `via P2P/CUMEM`.
- **In write mode**, with a card behind a chipset in the job: both lanes take P2P where NCCL offers it. VRAMShare's
  write mode only matched P2P.
- **Three or more cards on an AMD CPU**: NCCL offers P2P only with `NCCL_P2P_LEVEL`,
  [`PHB`](glossary.md#phb-sys-node-pix-nv2) on one socket and `SYS` across sockets. `SYS` was checked on the X570;
  `PHB` in an outside report on a single-socket EPYC 7302 with three RTX 3090s, at the same speed. Without the setting
  VRAMShare still takes those connections, in write mode, as on a machine without P2P.
- `NCCL_VRAMSHARE_OVER_P2P=0`: P2P first everywhere, VRAMShare only where CUDA refuses a pair. `=1`: VRAMShare first on
  every pair its check passes, read or write mode, for measuring. Set it the same on every rank: two ranks whose
  settings differ keep P2P between them, with a warning.

### VRAMShare's option in the patched driver's nvidia-drm

This puts VRAMShare's option into the patched driver, which the fork needs for both routes. Build `nvidia-drm` alone
in the patched driver's tree, with VRAMShare's three files, against that build's own modules:

```bash
P=~/geforce-dynbar1-p2p                     # the patched driver's tree, already built (the P2P guide's install)
cp -a $P/kernel-open ~/kernel-open-vramshare && cd ~/kernel-open-vramshare
cp ~/vramshare/tools/open-gpu-kernel-modules-615/kernel-open/nvidia-drm/{nvidia-drm-gem.c,nvidia-drm-gem-nvkms-memory.c,nvidia-drm-gem-nvkms-memory.h} nvidia-drm/
rm -f nvidia-drm.ko nvidia-drm/*.o
make -j"$(nproc)" SYSSRC=/lib/modules/$(uname -r)/build NV_KERNEL_MODULES=nvidia-drm \
  KBUILD_EXTRA_SYMBOLS=$P/kernel-open/Module.symvers modules
modinfo -F parm nvidia-drm.ko | grep peer_vidmem_dmabuf
```

Expected: a line that starts with `peer_vidmem_dmabuf:`.

Then swap the patched driver's `nvidia-drm` for this one, with the patched driver loaded and no program on the cards
(the display manager stopped): `sudo rmmod nvidia_drm && sudo insmod nvidia-drm.ko modeset=1 fbdev=1 peer_vidmem_dmabuf=1`.
`nvidia.ko` and `nvidia-modeset.ko` stay the patched build's. Check:

- `nvidia-smi topo -p2p r` still says `OK`, which is [P2P offered](glossary.md#ok-gns-cns-tns-ns).
- `/sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf` says `Y`.
- VRAMShare's copy test ([dmabuf-615.md](dmabuf-615.md)) passes, before you run NCCL.

That lasts until the next boot. For both at every boot, the patched driver is built with VRAMShare's change and
installed by its own boot install:
[boot-install.md](boot-install.md#with-the-p2p-guides-patched-driver-one-build-one-install).

Why this works: the patched driver
([geforce-dynbar1-p2p](https://github.com/Cinderella-Man/geforce-dynbar1-p2p)) changes only `nvidia.ko`. Its
`nvidia-drm` is NVIDIA's 615.71.09, the same that VRAMShare's 615 change applies to (three files, `git apply --check`
clean on it). The three files come from VRAMShare's pinned 615 tree, as in [dmabuf-615.md D1](dmabuf-615.md). The
patched tree's other `nvidia-drm` files are NVIDIA's own. So the result is the same source as VRAMShare's own 615
module (on the test machine even the same `srcversion`), built against the patched modules: every symbol it takes from
them carries their CRC.

## Faster on CPU lanes: both routes at once

**For three or more cards that each have their own CPU link**, add:

```bash
export NCCL_VRAMSHARE_CHANNEL_MIX=1:3 NCCL_MIN_NCHANNELS=4 NCCL_MAX_NCHANNELS=4
```

On four cards on CPU lanes, this made the fork about 6 % faster than stock NCCL
([results](results/nccl.md#both-routes-at-once-on-cpu-lanes)). The four were a GTX 1070 Ti, an RTX 2060, an RTX 3090
and a Tesla V100. Without the setting, the card-to-card route alone was slower than stock NCCL on three or more such
cards.

What it does: the fork sends part of the large lane's channels card to card and the rest through system RAM.
`NCCL_VRAMSHARE_CHANNEL_MIX=<d>:<s>` puts `d` of every `d+s` channels on VRAMShare and `s` on NCCL's shared memory.

It is an opt-in because the best ratio depends on the machine. Leave it out where a card's own link to system RAM is
the narrow one, such as a Tesla V100 in a chipset slot. There the card-to-card route alone was far faster than system
RAM, and an even split by channel would hold it back. The mix was not tried there.

<a id="vllm-where-cuda-p2p-works-too-keep-vllms-own-all-reduce"></a>
### vLLM where CUDA P2P works too: keep vLLM's own all-reduce

vLLM adds up the cards' results with a kernel of its own, its
[custom all-reduce](glossary.md#vllms-own-all-reduce-custom-all-reduce), whenever CUDA offers P2P. That decides more
than any NCCL on such a machine:

- **Two identical cards, both on CPU lanes: leave it on, with or without the fork.** On two RTX 3090s on an X570's
  CPU lanes it made vLLM generate 26-37 % faster than with P2P off, where NCCL's P2P alone gave 5-13 %, and read
  prompts 12 % faster. The released fork under it changed nothing there (within 0.3 %). With vLLM's own all-reduce
  off and the fork carrying every sum, vLLM was 5-21 % slower than with it on
  ([the report](results/nccl.md#two-rtx-3090s-with-cuda-p2p-vllms-own-all-reduce-against-the-fork-keep-vllms-own-all-reduce-on)).
- **A card in a chipset slot, or two different chips: pass `--disable-custom-all-reduce`.** In that kernel both cards
  read each other's memory at once. On the P2P guide's test rig (a B550, two different Turing chips, one behind the
  chipset) that reset the whole machine
  ([the machine resets](troubleshooting.md#the-machine-resets-data-fabric-sync-flood)). On two RTX 3090s on CPU lanes
  it ran clean in about 30 vLLM starts. Other boards are untested: save your work before the first long run, and if
  the machine resets, pass the option.

The vLLM numbers elsewhere on this page that compare with CUDA P2P ran with vLLM's own all-reduce off, so that NCCL
carried every sum.

## Direct mode: small calls card to card too

**On drivers 580 (closed) and 615, set `NCCL_VRAMSHARE_DIRECT=1` with `NCCL_VRAMSHARE_SPLIT_BYTES` (the setting
above), on every rank: in every process of the job.** The small lane then goes card to card as well: small calls
direct, large ones by copy engine. That was the fastest route at every size on both test machines:

- Two RTX 3090s: vLLM's prompts 7 % faster than with CUDA P2P, token generation as fast as P2P (vLLM's own
  all-reduce off in both; [with it on](#vllm-where-cuda-p2p-works-too-keep-vllms-own-all-reduce), vLLM is faster still).
- A Tesla V100 + RTX 3090 on [PCIe 3.0 x4](glossary.md#pcie-slot-lanes-x4-x8-x16): small calls 18-25 % faster than
  through system RAM, GPT training as fast as the copy engines alone (18 % faster than through system RAM).
- Two or three RTX 30 cards on an AMD CPU: small sums a quarter to almost half faster than with release `.3`, from the
  fork's quickest all-reduce ([below](#faster-over-cuda-p2p-rtx-30-cards-on-one-machine), `NCCL_VRAMSHARE_ONESHOTN`).
  On three RTX 3090s llama.cpp generated 4.5 % faster, on two 3 %.

A copy engine is too slow to start for small calls, so without direct mode they go through system RAM. The details:

- **Without `NCCL_VRAMSHARE_SPLIT_BYTES`**: every call direct, no companion communicator. Simpler, and the same speed
  on two RTX 3090s; but on slow links the copy engines move large calls faster (2.75 against 2.45 GB/s on the V100 +
  RTX 3090), and they leave the card's cores to the program: in GPT training direct mode alone was only 3 % faster
  than system RAM there.
- **Three cards with one in a slot behind the chipset: set the cut to `16777216`.** There the copy engines were up to
  15 % slower than direct mode at 4-16 MiB, the size of llama.cpp's prompt sums. On three RTX 3090s (X570, the third
  card behind the chipset) prompts went from about 1,580 to 1,720 tokens/s, as fast as NVIDIA's NCCL over CUDA P2P;
  generation stayed the same. On two RTX 3090s on the CPU's lanes the copy engines are the faster lane from 4 MiB, so
  `4194304` stays (`16777216` was within 1 % in llama.cpp).
- **Where CUDA P2P works too**, the small lane keeps P2P first, as without direct mode.
- **Check that it is used**: NCCL's log (`NCCL_DEBUG=INFO`) says `via VRAM (CUDA stores into the peer's memory` for
  the direct connections and `via VRAM (Vulkan copy engine` for the large lane's.
- **Tested on** NVIDIA's closed 580 (Tesla V100, RTX 3090, RTX 2060) and 615 (three RTX 3090s), one process and one
  process per GPU, every collective, with every result checked; not yet on 595 or 580's open modules, and not under
  volta-forever. If CUDA cannot map the other card's memory there, the pair check finds it before the first call:
  that pair goes through system RAM, and a warning says why. That fallback was tested by making the import fail on
  purpose, on both test machines.
- Each direct connection shares about 10 MiB of the receiving card's
  [memory window](glossary.md#bar1-the-memory-window). With a 256 MB window that limits the number of channels.

How it works: in direct mode NCCL's own kernels write straight into the other card's memory, as they do over CUDA P2P.
The other card's buffers are VRAMShare's dma-buf, imported by `nvidia-drm` and handed to CUDA (NVIDIA's own
`DRM_IOCTL_NVIDIA_GEM_EXPORT_DMABUF_MEMORY`, then `cudaImportExternalMemory`). It is still not CUDA P2P:
`cudaDeviceCanAccessPeer` stays 0, and only NCCL uses the memory.

Numbers: [results/nccl.md](results/nccl.md#direct-mode-and-the-combined-mode).

## Faster on every route: small calls, and cards that were idle at the start

**Nothing to set.** Since release `v2.32.7-vramshare.2` the fork carries changes that work with VRAMShare, over
CUDA P2P and through system RAM alike, also with `NCCL_VRAMSHARE_TRANSPORT` off:

- **Small exchanges take fewer trips.** Between two cards, a small [all-reduce](glossary.md#all-reduce) goes as one
  message each way instead of two in a row, and a call a little larger is split over two or more channels so that
  each part still goes in one message. Between three cards, the smallest ones go in two messages instead of four.
  These calls run on a short kernel of their own. On RTX 3090s over CUDA P2P, calls of up to 512 B took 6.1 µs
  instead of 7.6 on two cards, 8 KiB 8.4 instead of 9.4, and calls of up to 504 B 8.2 instead of 10.7 on three.
  Every card still gets the same bits.
- **Small calls through system RAM and with direct mode start sooner.** Before its first message, every call read
  how far the other card had got. Through system RAM and in VRAMShare's direct mode that number lives in system RAM,
  so each call first waited for a trip across the slot. The fork keeps the value from the call before. With it,
  VRAMShare is faster than CUDA P2P for every call up to 128 KiB between two RTX 3090s: 5.8 µs against 7.6 for the
  smallest, 7.9 against 9.4 at 8 KiB. Between three cards the smallest calls took 8.2 µs (CUDA P2P 10.6).
- **An idle card no longer slows a whole run.** When a program starts, NCCL reads how fast each card's slot runs. A
  GeForce card that is idle at that moment runs its slot at the lowest speed. NCCL then plans every call for that
  speed, for as long as the program runs: mid-sized calls up to 2.4 times slower. NVIDIA's own NCCL does this too.
  The fork takes the fastest speed the card and its slot allow. vLLM and PyTorch start NCCL early and were hit;
  llama.cpp starts it after loading the model, when the cards are busy.
- **Less CPU work per call** while a program keeps sending on one stream, as llama.cpp does: its generation about
  1 % faster, and small calls 5-10 % faster when one process drives two or three cards.

For a whole program the gain is small where CUDA P2P works. On three RTX 3090s, llama.cpp and GPT training ran as
fast with the fork over CUDA P2P as with NVIDIA's NCCL over CUDA P2P, and llama.cpp generated up to 1.5 % faster. The
gain shows in programs made of many small calls, and in any program that started while the cards were idle. Each
change has its own setting to turn it off ([nccl-reference.md](nccl-reference.md)). Numbers:
[results/nccl.md](results/nccl.md#release-2-final).

## Faster over CUDA P2P: RTX 30 cards on one machine

**Nothing to set.** Since release `v2.32.7-vramshare.3` the fork is faster than NVIDIA's NCCL where CUDA offers P2P
between RTX 30 cards. That is a machine with the P2P guide's [patched driver](glossary.md#stock-driver-patched-driver)
and two or three RTX 3060 to 3090 cards. Use it in place of NVIDIA's NCCL; VRAMShare's transport stays off.

- **Small and mid-sized sums a third to almost half faster.** The fork adds [all-reduces](glossary.md#all-reduce)
  of up to 1 MiB with kernels of its own: each card writes its part straight into the other cards' memory, and no
  card waits for a separate signal. NCCL's own path takes several steps for that. Against NVIDIA's NCCL on two RTX
  3090s: the smallest sums 38-40 % faster, 32 KiB to 128 KiB 43-46 %, 512 KiB 22 %. On three: the smallest 45 %,
  32 KiB to 128 KiB 40-45 %, 512 KiB 9 %. Larger calls go through NCCL on 8 channels instead of 2 between two cards:
  about 6 % more bandwidth.
- **Three cards: NCCL's own path is quicker too.** NCCL's ring runs on fewer threads, and LL128, a protocol NVIDIA
  allows on NVLink only, also runs over PCIe.
- **All-gather and reduce-scatter 23-41 % faster** at mid sizes on two and three cards.
- **The read tip is automatic.** The P2P guide's `NCCL_P2P_READ_ENABLE=1` made prompts faster on two cards on CPU
  lanes and cost 26 % with a card behind the chipset. The fork turns reads on only where every pair qualifies: an AMD
  CPU, every card on its lanes at PCIe 4.0 x8 or better.

In whole programs, against NVIDIA's NCCL 2.32.7 with the P2P guide's settings: on two RTX 3090s llama.cpp generated 5 %
faster and read prompts 1 % faster, and GPT training ran 2 % faster; on three, generation was 8 % faster and prompts
level. **vLLM: keep its own all-reduce on**
([vLLM where CUDA P2P works too](#vllm-where-cuda-p2p-works-too-keep-vllms-own-all-reduce)); the fork under it made
vLLM generate 2-5 % faster at batch 32 to 256 and read prompts 9 % faster than vLLM as installed. Every check gave
the right results.

Where these changes apply, and where they stay off:

- Only RTX 30 cards (sm_86), all in one machine, every pair over CUDA P2P on PCIe. With a Tesla V100, a Turing or an
  Ada card in the job, or across machines, the fork makes NVIDIA's choices, as release .2 did.
- LL128 over PCIe only on an AMD CPU, the only host it was tested on. `NCCL_VRAMSHARE_LL128=2` allows it on any host:
  try it on an Intel machine, compare the results, and tell us.
- The quickest kernel (sums up to 384 KiB, 192 KiB where two cards read) needs LL128, so it follows the same rule. It
  runs for two or three cards; `NCCL_VRAMSHARE_ONESHOTN=2` allows up to eight, not measured.
- Not with VRAMShare's transport (`NCCL_VRAMSHARE_TRANSPORT=1`), which uses its own settings. Its direct mode gets
  the quickest kernel too ([direct mode](#direct-mode-small-calls-card-to-card-too)).

To see them: run with `NCCL_DEBUG=INFO` and look for lines that start with `VRAMShare fork:`. On two RTX 3090s you see
`one-shot all-reduce for 2 ranks over CUDA P2P from 8 to 196608 bytes, LL128 lines`, `one-shot all-reduce over CUDA
P2P from 12288 to 1048576 bytes`, `8 channels set up for two ranks` and `LL128 allowed over CUDA P2P on PCIe`. Each
change has its own setting to turn it off ([nccl-reference.md](nccl-reference.md)). Every rank must use the same
settings. Numbers: [results/nccl.md](results/nccl.md#release-4-final).

## Limits

- **Decode-sized transfers without direct mode gain little.** These are the small calls of token generation. Below
  the lanes' cut (4 MiB) the fork goes through system RAM as stock NCCL does, with only the
  [smallest calls a little faster](#faster-on-every-route-small-calls-and-cards-that-were-idle-at-the-start). Where CUDA P2P is possible, real P2P stays ahead
  on them: vLLM's decode ran at 87-97 % of P2P on three RTX 3090s, 95-98 % between two of them in read mode. With
  `NCCL_VRAMSHARE_DIRECT=1` it ran as fast as P2P ([direct mode](#direct-mode-small-calls-card-to-card-too)).
- **Read mode on three or more cards** only when every pair reads faster. With a card behind a chipset in the job, all
  cards write. A machine where most pairs read faster and one does not loses read mode for all.
- **Not always faster.** On three or more cards that all have their own CPU lanes, stock NCCL through system RAM was
  faster than the card-to-card route alone. There the
  [channel mix](#faster-on-cpu-lanes-both-routes-at-once) makes the fork a few per cent faster than stock. The large
  gains come where a card's link to system RAM is the narrow one.
- **A pair that cannot carry peer traffic goes through system RAM.** Two cards behind one AMD or Intel chipset cannot
  reach each other ([troubleshooting](troubleshooting.md#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives)).
  The pair check finds that and sends that pair through NCCL's shared memory on the large lane, the others card to
  card. This was tested with one pair refused on purpose and with every import failing. Two real cards behind one
  chipset were not in the machine for this test. With every size card to card and `NCCL_SHM_DISABLE=1`, NCCL stops
  with "No transport found" for such a pair.
- **Outside the Vulkan specification.** NVIDIA's Vulkan driver lists a dma-buf and an opaque file descriptor as not
  compatible for one allocation. The transport exports one allocation as both. That works on 580, with every result
  checked, but could stop working in another driver version.
- **Copy-engine latency**: a copy across takes 28-45 µs to start and finish. Transfers below about 2 MiB are faster
  through system RAM, which is why the two lanes exist.
- **The rest of VRAMShare's limits apply.** The board must carry peer traffic. A Tesla V100 in a chipset slot must not
  be read across in large bursts: the default `readback` reads 4 bytes per step, and `NCCL_VRAMSHARE_NOREAD` avoids
  even that. Name that card alone: naming both cards of a pair where one is behind an AMD chipset reset a B550 machine
  ([troubleshooting](troubleshooting.md#the-machine-resets-data-fabric-sync-flood)).
- **Tested on**: a Tesla V100 + RTX 3090 and a GTX 750 Ti + RTX 3090 on NVIDIA's closed 580, a V100 + GTX 1650 SUPER,
  and rings over three, four and five generations on 580 (Maxwell, Pascal, Volta, Turing, Ampere). Three RTX 3090s on
  driver 615 ran for four hours. One process per GPU ran on three RTX 3090s (615) and on a V100 + RTX 3090 + RTX 2060
  (580), the latter also with the RTX 3090 and the V100 on one split CPU slot. The choice of read or write mode ran on
  both of those machines, the pair check and the `readback` default on four of those cards. Details:
  [results/nccl.md](results/nccl.md).

## Moved from this page

Sections that were on this page, for older links:

| Section | Now in |
|---|---|
| <a id="results"></a>Results | [results/nccl.md](results/nccl.md#tesla-v100--rtx-3090-all-reduce-and-llamacpp) |
| <a id="training-a-gpt-model-pytorch-ddp"></a>Training a GPT model (PyTorch DDP) | [results/nccl.md](results/nccl.md#training-a-gpt-model-pytorch-ddp) |
| <a id="maxwell-a-gtx-750-ti-with-an-rtx-3090"></a>Maxwell: a GTX 750 Ti with an RTX 3090 | [results/nccl.md](results/nccl.md#maxwell-a-gtx-750-ti-with-an-rtx-3090) |
| <a id="three-rtx-3090s-on-driver-615-a-four-hour-stress"></a>Three RTX 3090s on driver 615: a four-hour stress | [results/nccl.md](results/nccl.md#three-rtx-3090s-on-driver-615-a-four-hour-stress) |
| <a id="the-v100--rtx-3090-with-the-slots-swapped"></a>The V100 + RTX 3090 with the slots swapped | [results/nccl.md](results/nccl.md#the-v100--rtx-3090-with-the-slots-swapped) |
| <a id="three-generations-a-v100-a-gtx-1650-super-and-an-rtx-3090"></a>Three generations: a V100, a GTX 1650 SUPER and an RTX 3090 | [results/nccl.md](results/nccl.md#three-generations-a-v100-a-gtx-1650-super-and-an-rtx-3090) |
| <a id="safe-by-default-every-pair-checked-readback-everywhere"></a>Safe by default: every pair checked, `readback` everywhere | [nccl-reference.md](nccl-reference.md#safe-by-default-every-pair-checked-readback-everywhere) |
| <a id="how-it-works"></a>How it works | [nccl-reference.md](nccl-reference.md#how-it-works) |
