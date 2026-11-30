# NCCL with memory sharing: an NCCL fork for pairs CUDA cannot connect

NVIDIA's NCCL moves data between GPUs for CUDA programs. Between two cards that CUDA refuses to pair, like a Tesla V100
and an RTX 3090 (two GPU generations: no peer access), NCCL has no direct route and goes through host RAM. This page
sets up **a fork of NCCL 2.32.7 with one more transport**: it moves NCCL's data card to card through DRMShare's shared
memory, with the cards' copy engines (through Vulkan), while CUDA still sees no peer access. Programs need no change:
the fork is a drop-in `libnccl.so.2`, ready-built for download since 2026-11-29 ([step 1](#1-get-the-nccl-fork-download-it-or-build-it)).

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

Every setting: [nccl-reference.md](nccl-reference.md#settings).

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

This is the run behind the 1,017-1,028 tokens/s in [Results](results/nccl.md#results) (974-975 with stock NCCL; Qwen3.8-27B Q8_0 on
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

## Limits

- **One process per GPU** works since 2026-11-29; its own limits are in [that section](#limits-with-one-process-per-gpu).
- **Decode-sized transfers gain nothing**: below the lanes' cut (4 MiB) the fork is stock NCCL through host memory, so
  where CUDA P2P is possible, real P2P stays ahead on them (vLLM's decode: 87-97 % of P2P on three RTX 3090s, 95-98 %
  between two of them in read mode).
- **Read mode on three or more cards** only when every pair reads faster: with a card behind a chipset in the job, all
  cards write ([read or write mode](#read-or-write-mode-chosen-by-the-fork)); a machine where most pairs read faster
  and one does not loses read mode for all.
- **Tested on**: a Tesla V100 + RTX 3090 and a GTX 750 Ti + RTX 3090 on NVIDIA's closed 580 (where `release` failed on
  the Maxwell card and `readback` held: [Maxwell](results/nccl.md#maxwell-a-gtx-750-ti-with-an-rtx-3090)), a V100 + GTX 1650 SUPER, and
  rings over three, four and five generations on 580 (Maxwell, Pascal, Volta, Turing, Ampere: [three-generations.md](results/three-generations.md)),
  three RTX 3090s on driver 615 for four hours ([above](results/nccl.md#three-rtx-3090s-on-driver-615-a-four-hour-stress)), and with
  one process per GPU on three RTX 3090s (615) and a V100 + RTX 3090 + RTX 2060 (580), the latter also with the RTX
  3090 and the V100 on one split CPU slot; the choice of read or write mode on both of those machines. The
  pair check and the `readback` default on four of those cards ([safe by default](nccl-reference.md#safe-by-default-every-pair-checked-readback-everywhere)).
- **Not always faster**: on cards that all have their own CPU lanes, stock NCCL through host memory was faster than the
  card-to-card route alone ([three generations](results/nccl.md#three-generations-a-v100-a-gtx-1650-super-and-an-rtx-3090)); there the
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

## Moved from this page

Sections that were on this page, for older links:

| Section | Now in |
|---|---|
| <a id="results"></a>Results | [results/nccl.md](results/nccl.md#results) |
| <a id="training-a-gpt-model-pytorch-ddp"></a>Training a GPT model (PyTorch DDP) | [results/nccl.md](results/nccl.md#training-a-gpt-model-pytorch-ddp) |
| <a id="maxwell-a-gtx-750-ti-with-an-rtx-3090"></a>Maxwell: a GTX 750 Ti with an RTX 3090 | [results/nccl.md](results/nccl.md#maxwell-a-gtx-750-ti-with-an-rtx-3090) |
| <a id="three-rtx-3090s-on-driver-615-a-four-hour-stress"></a>Three RTX 3090s on driver 615: a four-hour stress | [results/nccl.md](results/nccl.md#three-rtx-3090s-on-driver-615-a-four-hour-stress) |
| <a id="the-v100--rtx-3090-with-the-slots-swapped"></a>The V100 + RTX 3090 with the slots swapped | [results/nccl.md](results/nccl.md#the-v100--rtx-3090-with-the-slots-swapped) |
| <a id="three-generations-a-v100-a-gtx-1650-super-and-an-rtx-3090"></a>Three generations: a V100, a GTX 1650 SUPER and an RTX 3090 | [results/nccl.md](results/nccl.md#three-generations-a-v100-a-gtx-1650-super-and-an-rtx-3090) |
| <a id="safe-by-default-every-pair-checked-readback-everywhere"></a>Safe by default: every pair checked, `readback` everywhere | [nccl-reference.md](nccl-reference.md#safe-by-default-every-pair-checked-readback-everywhere) |
| <a id="how-it-works"></a>How it works | [nccl-reference.md](nccl-reference.md#how-it-works) |
