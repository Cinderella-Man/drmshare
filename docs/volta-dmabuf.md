# Volta + Ampere: memory sharing between a Tesla V100 and an RTX 3090

A Tesla V100 cannot run on the [P2P guide](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus)'s patched driver, and NVIDIA's own driver refuses P2P between a V100 and a GeForce
card (`nvidia-smi topo -p2p` says `NS`). This page shares video memory between the two cards instead: one GPU's memory
is imported into the other through a Linux dma-buf, and each card copies straight into the other's memory. It runs on
NVIDIA's own closed 580 driver without touching any NVIDIA binary: one opt-in option in `nvidia-drm` (which NVIDIA
ships as source) does it. This repository calls that change **DRMShare** (formerly Hidden GEM), after `nvidia-drm`, NVIDIA's
part of Linux's DRM (Direct Rendering Manager): the buffers it shares are DRM's GEM objects, and the ability was already
there, hidden in NVIDIA's own open-source code. This is not CUDA P2P; [the next section](how-it-works.md#what-this-is-and-what-it-is-not) spells out the
difference.

Same two slots in all three columns, so the same PCIe ceiling: the V100's chipset slot (PCIe 3.0 x4). The route is
reachable from **Vulkan** only. CUDA programs (NCCL, PyTorch, vLLM) cannot use it. llama.cpp can: with a second small
change its tensor-parallel mode exchanges each layer's results straight between the two cards
([V6](#v6-llamacpp-tensor-parallel-with-an-all-reduce-through-shared-video-memory)).

Verified on 2026-11-24 on two machines, one driver version (580.178.04). Run the checks on your own
cards. The changed module is loaded by hand and gone after a reboot, or installed for every boot with
[`scripts/drmshare-boot`](boot-install.md) (tested with reboots on the V100 + RTX 3090).

## V1. Switch to NVIDIA's closed 580 driver

First the BIOS: **Above 4G Decoding** on (the V100's 32 GB window needs it), the IOMMU on, Secure Boot off
([machine-setup.md](machine-setup.md): every step).


Coming from the P2P guide's driver 615: note what is installed, release the holds, remove the 615 packages, install 580
with its kernel source, hold it, reboot. The same switch as for Pascal
([pascal-and-volta.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/pascal-and-volta.md#the-software-path-on-ubuntu-2604-verified)). There is also a
`ForceP2P` section on that page; this route does not need it.

```bash
dpkg -l | awk '/^(ii|hi)/ && /nvidia/ {print $1, $2, $3}' > ~/nvidia-packages-before-580.txt
apt-mark showhold > ~/holds-before-580.txt
sudo apt-mark unhold $(cat ~/holds-before-580.txt)
sudo apt purge $(dpkg -l | awk '/^(ii|hi)/ && /-615/ {print $2}')
sudo apt install nvidia-driver-580 nvidia-kernel-source-580
sudo apt-mark hold $(dpkg -l | awk '/^(ii|hi)/ && /-580/ {print $2}')
sudo reboot
```

Check: `nvidia-smi` lists both cards with driver 580.178.04, `nvidia-smi topo -p2p r` says `NS` for the pair, and
`/usr/src/nvidia-580.178.04` exists.

## V2. Build nvidia-drm with the option

Take a copy of the installed driver's source and put the three changed files of the pinned commit into it. NVIDIA's
open `580.178.04` `nvidia-drm` is the closed package's, file for file, except one line (`MODULE_LICENSE`, "Dual
MIT/GPL" against "MIT"), and the three files are not that one. The build links NVIDIA's binary parts exactly as
shipped, as a normal driver install does; only `nvidia-drm.ko` is used.

```bash
cd ~/drmshare   # this repository
git submodule update --init --depth 1 tools/open-gpu-kernel-modules-580
cp -a /usr/src/nvidia-580.178.04 ~/nv580-src
cp tools/open-gpu-kernel-modules-580/kernel-open/nvidia-drm/{nvidia-drm-gem.c,nvidia-drm-gem-nvkms-memory.c,nvidia-drm-gem-nvkms-memory.h} ~/nv580-src/nvidia-drm/
make -C ~/nv580-src -j"$(nproc)" SYSSRC=/lib/modules/$(uname -r)/build modules
modinfo -F parm ~/nv580-src/nvidia-drm.ko | grep peer
```

Expected: about 30 seconds of build, and
`peer_vidmem_dmabuf:Export video memory as dma-bufs another GPU can import (P2P through BAR1) (bool)`.

## V3. Load it (until the next reboot)

The display manager holds `nvidia-drm`, so stop it first. While experimenting, let the machine reboot itself after a
kernel crash instead of hanging (also only until the next reboot).

```bash
sudo sysctl kernel.panic=10 kernel.panic_on_oops=1
sudo systemctl stop display-manager
sudo rmmod nvidia_drm
sudo insmod ~/nv580-src/nvidia-drm.ko modeset=1 fbdev=1 peer_vidmem_dmabuf=1
cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf
```

Expected: `Y`. Undo: reboot (the stock module loads again).

**Or at every boot**, with the display manager left running: [boot-install.md](boot-install.md) builds the same module
for the installed driver and every kernel, installs it next to the stock one and rebuilds it after kernel and driver
updates. Test it by hand first (V4).

## V4. Test: each card writes and reads the other's memory

[`tools/p2p_dmabuf.cpp`](../tools/p2p_dmabuf.cpp): Vulkan on GPU A allocates video memory and exports it as a dma-buf,
Vulkan on GPU B imports it, B's copy engine writes into it and reads it back, and every word is checked on the other
card. GPU numbers follow the PCI bus order, as `nvidia-smi` counts them; the first number owns the memory.

```bash
sudo apt install -y libvulkan-dev
cd ~/drmshare/tools
g++ -O2 -std=c++17 p2p_dmabuf.cpp -o p2p_dmabuf -lvulkan
./p2p_dmabuf 0 1 64
./p2p_dmabuf 1 0 64
```

On the test rig (run as root), the V100 as GPU 0:

```
A = Tesla V100-PCIE-32GB (04:00), B = NVIDIA GeForce RTX 3090 (2b:00)
A: 64 MiB in memory type 7 (DEVICE_LOCAL ), heap 0
dma-buf in the kernel: 67108864  ...  nvidia_drm  ...
A fills its exported buffer:     823.3 GB/s
B: imported A's memory
B copies into A:     2.96 GB/s, checked on A: OK (0 wrong words)
B reads from A:      1.14 GB/s, checked on B: OK (0 wrong words)
4-byte copy B -> A:   1.04 us
ALL OK
```

The last line must be `ALL OK`. The exporter must say `nvidia_drm`: plain `drm` means the option is off, and the run
stops at `B cannot import A's dma-buf: no common memory type`. "A fills its exported buffer" at hundreds of GB/s shows
the buffer is video memory, not system RAM.

Both directions at once, writes only, from a shared start:

```bash
B=$(mktemp -d)
NO_READ=1 REPS=20 BARRIER=$B ./p2p_dmabuf 0 1 1024 > $B/a.log &
NO_READ=1 REPS=20 BARRIER=$B ./p2p_dmabuf 1 0 1024 > $B/b.log &
until [ -e $B/ready.01 ] && [ -e $B/ready.10 ]; do sleep 0.05; done; touch $B/go; wait
grep -h "copies into" $B/a.log $B/b.log
```

Leave heavy reads in both directions at once alone: on the test rig's B550 board they reset the machine, with CUDA
kernels on the Turing pair and with memory sharing's copy engines on an RTX 3090 + RTX 2060
([troubleshooting](troubleshooting.md#the-machine-resets-data-fabric-sync-flood)).

For the "through host RAM" column, [`tools/staged_baseline.cu`](../tools/staged_baseline.cu) times CUDA's own
`cudaMemcpyPeer`, which goes through host RAM for this pair. CUDA 13 cannot build for Volta, so use Ubuntu's
`nvidia-cuda-toolkit` (12.4):

```bash
/usr/bin/nvcc -O2 -gencode=arch=compute_70,code=sm_70 -gencode=arch=compute_86,code=sm_86 staged_baseline.cu -o staged_baseline
CUDA_DEVICE_ORDER=PCI_BUS_ID ./staged_baseline 0 1 64
```

## V6. llama.cpp: tensor-parallel with an all-reduce through shared video memory

llama.cpp splits a model across cards by layers (`-sm layer`) or, since recently, tensor-parallel (`-sm tensor`):
every layer is split across both cards, which add up their partial results (an all-reduce) after each one. Its Vulkan
backend does that all-reduce through host RAM: each card writes its part into a buffer in system memory and the other
reads it back over PCIe.

One commit, [`ab88444`](https://github.com/Cinderella-Man/llama.cpp-drmshare/commit/ab884449db7e416625f001d901155aff13d14ff9), on top of upstream's `0ce7f213` (branch `vk-allreduce-shared-vram`, pinned in this
repository as `tools/llama.cpp`; 233 lines in five files of `ggml/src/ggml-vulkan`), adds an opt-in
`GGML_VK_ALLREDUCE_P2P=1`: each card's receive buffer lives in its own video memory, shared with the other card through
the dma-buf route, and each card writes its part straight into the other's memory (one PCIe trip instead of two), then
adds locally. Same synchronisation and slot-reuse rules as upstream, so the arithmetic is identical. It needs V3's
option. A second commit on the branch, [`4edab03`](https://github.com/Cinderella-Man/llama.cpp-drmshare/commit/4edab03eff0937fc5d3923b8b63ec52d0baa1d24) (2026-11-25), releases ggml-vulkan's devices at exit, which
avoids a crash at exit on driver 615 ([benchmarks/llama](../benchmarks/llama/README.md#llama-bench-crashes-at-exit-on-driver-615)).
Four later commits (2026-11-26) are for llama.cpp's CUDA backend and change nothing unless their settings are on
([nccl.md](nccl.md#faster-llamacpp-drmshares-tensor-parallel-changes)).

```bash
sudo apt install -y glslc spirv-headers glslang-tools libvulkan-dev cmake build-essential
cd ~/drmshare   # this repository
git submodule update --init --depth 1 tools/llama.cpp
cd tools/llama.cpp
cmake -B build-vk -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build build-vk -j6 --target llama-bench llama-perplexity llama-server llama-cli
```

Expected: a build of about 4 minutes (`-j6` because the test rig has 8 GB of RAM). Then:

```bash
GGML_VK_ALLREDUCE_P2P=1 ./build-vk/bin/llama-bench -m model.gguf -ngl 99 -sm tensor -p 512,2048 -n 128 -r 5
```

To see which all-reduce ran, add `-v` to `llama-perplexity`: the shared-memory run logs
`ggml_vulkan: all-reduce writes straight into peer VRAM (dma-buf P2P)` and `P2P all-reduce: ... receive buffer in each
device's VRAM`. Without the variable it is upstream's host-RAM all-reduce. Note: on this pair llama.cpp numbers the
RTX 3090 as `Vulkan0` and the V100 as `Vulkan1`, and the V100 has no matrix cores under Vulkan
(`matrix cores: none`), so it is the slow card in this backend.

## Limits

- **Needs a board that carries peer traffic**, like CUDA P2P. On a mining board with PCIe switches nothing arrived,
  and nothing said so ([above](troubleshooting.md#on-a-board-that-does-not-carry-peer-traffic)); between two cards behind the same AMD
  B550 chipset neither ([troubleshooting](troubleshooting.md#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives)).
- **Vulkan only.** CUDA on the closed 580 driver cannot import a dma-buf, and memory Vulkan imported this way cannot
  be handed on to CUDA. NCCL, PyTorch and vLLM do not see this route.
- **Loaded by hand, or at every boot.** By hand (V3), a reboot returns to the stock module; the boot install
  ([boot-install.md](boot-install.md)) loads it at every boot and was tested with reboots on this driver (the V100 +
  RTX 3090).
- **The display manager has to be stopped** to swap the module by hand (the boot install swaps nothing).
- **Write across, do not read across** in bulk: reads of the other card's memory are slower and drop at large sizes,
  and heavy reads in both directions at once reset the B550 test rig
  ([troubleshooting](troubleshooting.md#the-machine-resets-data-fabric-sync-flood)). A V100 in a chipset slot can
  freeze when another card reads its memory while a program starts or stops on it; in a CPU slot it passed every run
  ([troubleshooting](troubleshooting.md#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory)).
- **Opt-in at two levels:** the module option and, for llama.cpp, the environment variable. Both default to off.

## Undo

- Reboot: the stock `nvidia-drm` loads again, and the crash settings of V3 are gone. With the boot install:
  `sudo drmshare-boot uninstall --yes`, then reboot ([boot-install.md](boot-install.md#back-to-the-stock-nvidia-drm)).
- Back to the P2P guide's driver 615: remove the 580 packages (`apt-mark unhold`, `apt purge`) and install the 615
  packages again as in [dmabuf-615.md D0](dmabuf-615.md#d0-install-driver-6157109);
  `~/nvidia-packages-before-580.txt` lists what was there.

## Moved from this page

Sections that were on this page, for older links:

| Section | Now in |
|---|---|
| <a id="what-this-is-and-what-it-is-not"></a>What this is, and what it is not | [how-it-works.md](how-it-works.md#what-this-is-and-what-it-is-not) |
| <a id="why-not-the-p2p-guides-driver"></a>Why not the P2P guide's driver | [how-it-works.md](how-it-works.md#why-not-the-p2p-guides-driver) |
| <a id="what-the-closed-580-driver-does-with-the-pair"></a>What the closed 580 driver does with the pair | [how-it-works.md](how-it-works.md#what-the-closed-580-driver-does-with-the-pair) |
| <a id="the-change-one-opt-in-option-in-nvidia-drm"></a>The change: one opt-in option in nvidia-drm | [how-it-works.md](how-it-works.md#the-change-one-opt-in-option-in-nvidia-drm) |
| <a id="nvidias-forcep2p-key-the-kernel-says-yes-cuda-still-says-no"></a>NVIDIA's ForceP2P key: the kernel says yes, CUDA still says no | [how-it-works.md](how-it-works.md#nvidias-forcep2p-key-the-kernel-says-yes-cuda-still-says-no) |
| <a id="credits"></a>Credits | [how-it-works.md](how-it-works.md#credits) |
| <a id="test-rigs"></a>Test rigs | [results/copies.md](results/copies.md#test-rigs) |
| <a id="v5-results"></a>V5. Results | [results/copies.md](results/copies.md#v5-results) |
| <a id="v100--rtx-2060-volta--turing"></a>V100 + RTX 2060 (Volta + Turing) | [results/copies.md](results/copies.md#v100--rtx-2060-volta--turing) |
| <a id="v100--gtx-1070-ti-volta--pascal"></a>V100 + GTX 1070 Ti (Volta + Pascal) | [results/copies.md](results/copies.md#v100--gtx-1070-ti-volta--pascal) |
| <a id="gtx-750-ti--rtx-3090-maxwell--ampere-no-v100"></a>GTX 750 Ti + RTX 3090 (Maxwell + Ampere), no V100 | [results/copies.md](results/copies.md#gtx-750-ti--rtx-3090-maxwell--ampere-no-v100) |
| <a id="v100--gtx-1650-super-volta--turing-tu116-three-cards-in-one-machine"></a>V100 + GTX 1650 SUPER (Volta + Turing TU116), three cards in one machine | [results/copies.md](results/copies.md#v100--gtx-1650-super-volta--turing-tu116-three-cards-in-one-machine) |
| <a id="on-a-board-that-does-not-carry-peer-traffic"></a>On a board that does not carry peer traffic | [troubleshooting.md](troubleshooting.md#on-a-board-that-does-not-carry-peer-traffic) |
| <a id="not-tested-yet"></a>Not tested yet | [compatibility.md](compatibility.md#not-tested-yet) |
