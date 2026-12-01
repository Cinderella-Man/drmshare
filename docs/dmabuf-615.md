<a id="vramshare-on-driver-615-turing-and-newer-cards-of-different-generations"></a>
<a id="memory-sharing-on-driver-615-an-rtx-2060-and-an-rtx-3060"></a>
# RTX 20, GTX 16 and newer cards of different generations: the driver 615 steps in detail

- **What you get:** two cards of different generations copy straight into each other's memory, with no
  [detour through system RAM](glossary.md#the-detour-through-system-ram). Vulkan programs use that directly.
  Programs that use [NCCL](glossary.md#nccl) (llama.cpp's CUDA backend, PyTorch DDP, vLLM) use it through the
  [NCCL fork](nccl.md).
- **Who it is for:** your cards are all [Turing](glossary.md#card-generations) or newer (RTX 20, GTX 16, RTX 30 and
  later). It suits two cards of different generations that CUDA refuses to pair, such as an RTX 2060 + RTX 3060, the
  pair these examples come from. With a Tesla V100, a Pascal or a Maxwell card in the machine, go to
  [volta-dmabuf.md](volta-dmabuf.md).
- **What you need first:** the machine set up ([machine-setup.md](machine-setup.md)), and a console or SSH: D2 stops
  the desktop until the next reboot.

The whole path, from the BIOS to your program running, is on one page: [guide.md](guide.md). This page has every
detail of the driver 615 steps. Come here when a guide step does not fit your machine:

| Guide step | Its details here |
|---|---|
| [Step 5](guide.md#5-install-the-driver), the driver | [D0](#d0-install-driver-6157109): also when you come from driver 580 |
| [Step 6](guide.md#6-build-vramshares-nvidia-drm), the build | [D1](#d1-build-nvidia-drm-with-the-option): Ubuntu's build fixes, and what to do when the build stops |
| [Step 7](guide.md#7-load-it-until-the-next-reboot), the load | [D2](#d2-load-it-until-the-next-reboot) |
| [Step 8](guide.md#8-copy-between-the-two-cards), the copy test | [D3](#d3-test-each-card-writes-and-reads-the-others-memory): also a copy that is slow into an idle card |
| [Step 9](guide.md#9-run-your-program), Vulkan programs | [D4](#d4-llamacpp-one-model-across-both-cards): llama.cpp's Vulkan backend |
| [Step 10](guide.md#10-load-it-at-every-boot), every boot | [boot-install.md](boot-install.md) |

This page sets up VRAMShare on Ubuntu's driver 615 with the
[open kernel modules](glossary.md#closed-driver-open-kernel-modules). That driver runs Turing and newer cards; it is
also the P2P guide's driver. Only one [module of the driver](glossary.md#kernel-module-nvidia-drm) changes,
`nvidia-drm`. The module is built from Ubuntu's own copy of the driver source. No patched driver and no patched
`libcuda` are involved.

VRAMShare's option in `nvidia-drm` lets Vulkan on one card import the other card's video memory through a Linux
[dma-buf](glossary.md#dma-buf), and each card copies straight into the other's memory. This is memory sharing, not
[CUDA P2P](glossary.md#p2p-peer-to-peer-peer-access): CUDA itself still sees no peer access
([how it works](how-it-works.md#what-this-is-and-what-it-is-not)).

D1 copies whole files, which fits 615 only. For 595 and other versions, see [dmabuf-drivers.md](dmabuf-drivers.md).
The numbers: [results/copies.md](results/copies.md).

## D0. Install driver 615.71.09

This puts Ubuntu's driver 615 on the machine, with its source.

First set up the machine: BIOS, IOMMU in passthrough mode, memory windows. [machine-setup.md](machine-setup.md) has
every step.

Then install Ubuntu's own packages of the 615 branch, with the open kernel modules. They put the driver source in
`/usr/src/nvidia-615.71.09`, which D1 builds from. `ubuntu-drivers devices` recommends `nvidia-driver-595-open`: do
not take that one, install the 615 branch by name. Coming from driver 580: first `sudo apt-mark unhold` the 580
packages and `sudo apt purge` them, as [volta-dmabuf.md V1](volta-dmabuf.md#v1-switch-to-nvidias-closed-580-driver)
does for 615.

```bash
sudo apt install -y nvidia-driver-615-open
```

```bash
sudo reboot
```

Check:

```bash
cat /proc/driver/nvidia/version
ls -d /usr/src/nvidia-615.71.09
```

Expected: the first line contains `NVIDIA UNIX Open Kernel Module for x86_64  615.71.09`, and the directory exists.

**Hold the driver packages.** The `nvidia-drm` you build in D1 must match the running driver's version exactly. Hold
every 615 package, so that apt or unattended-upgrades does not move them to a newer release:

```bash
dpkg -l | awk '/^ii/ && $2 ~ /615/ {print $2}' | xargs sudo apt-mark hold
```

Undo it later with `apt-mark unhold`, the same way.

## D1. Build nvidia-drm with the option

This gives you one file, `nvidia-drm.ko`, with VRAMShare's option in it. The installed driver stays as it is. This
needs the 615 packages of [D0](#d0-install-driver-6157109). The P2P guide's patched driver is not needed.

The commands take a copy of the driver source, apply the build fixes Ubuntu's DKMS applies for your kernel, and put
the three changed files in. DKMS is the tool that builds the driver for each kernel. On kernel 7.0 the fixes are two:

```bash
cd ~/vramshare   # this repository
git submodule update --init --depth 1 tools/open-gpu-kernel-modules-615
grep -E '^PATCH(_MATCH)?\[' /usr/src/nvidia-615.71.09/dkms.conf
cp -a /usr/src/nvidia-615.71.09 ~/nv615-src
cd ~/nv615-src
for p in buildfix_kernel_7.0-dma_buf_invalidate_mappings.patch buildfix_kernel_7.0-cxl_structs.patch; do patch -p1 < patches/$p; done
cp ~/vramshare/tools/open-gpu-kernel-modules-615/kernel-open/nvidia-drm/{nvidia-drm-gem.c,nvidia-drm-gem-nvkms-memory.c,nvidia-drm-gem-nvkms-memory.h} nvidia-drm/
make -j"$(nproc)" SYSSRC=/lib/modules/$(uname -r)/build modules
modinfo -F parm nvidia-drm.ko | grep peer
```

Expected: a 147 MB checkout, about 30 seconds of build, and
`peer_vidmem_dmabuf:Export video memory as dma-bufs another GPU can import (memory sharing through BAR1, not CUDA P2P) (bool)`.

- **Where the fixes come from.** DKMS lists the fixes in `dkms.conf`: `PATCH[n]`, each with the kernels it is for in
  `PATCH_MATCH[n]`. The `grep` line above prints them. A copy built by hand does not get them.
- **Without the kernel 7.0 fixes** the build stops at `nv-linux.h: error: field 'cxlds' has incomplete type`.
- **With them it can still stop there** in a tree built before for another kernel: its `conftest/` describes the old
  kernel. An outside report hit this with the P2P driver. Run `make SYSSRC=/lib/modules/$(uname -r)/build clean`
  first, which removes it, or start from a fresh copy of `/usr/src/nvidia-615.71.09`.
- Ubuntu's fixes do not touch the three files. Only `nvidia-drm.ko` is used; the other modules of this build stay
  unused.

## D2. Load it (until the next reboot)

This swaps the changed module in until the next reboot, so that you can test it before anything is installed. The
desktop stops for it: stop the display manager, which holds `nvidia-drm`. The first line lets the machine reboot
itself after a kernel crash instead of hanging.

```bash
sudo sysctl kernel.panic=10 kernel.panic_on_oops=1
sudo systemctl stop display-manager
sudo rmmod nvidia_drm
sudo insmod ~/nv615-src/nvidia-drm.ko modeset=1 fbdev=1 peer_vidmem_dmabuf=1
cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf
```

Expected: `Y`. Undo: reboot, and the stock module loads again.

**Or at every boot**, with the display manager left running: [boot-install.md](boot-install.md). It builds the same
module for the installed driver and every kernel, Ubuntu's kernel 7.0 fixes included. It installs the module next to
the stock one and rebuilds it after kernel and driver updates. Test it by hand first (D3).

## D3. Test: each card writes and reads the other's memory

This shows that the data really arrives. The Vulkan test of [`tools/p2p_dmabuf.cpp`](../tools/p2p_dmabuf.cpp) shares
one card's memory with the other, copies both ways and checks every word. GPU numbers follow the PCI bus order, as
`nvidia-smi` counts them. The first number owns the memory, the second copies into it.

```bash
sudo apt install -y libvulkan-dev
cd ~/vramshare/tools
g++ -O2 -std=c++17 p2p_dmabuf.cpp -o p2p_dmabuf -lvulkan
./p2p_dmabuf 0 1 64
./p2p_dmabuf 1 0 64
```

On the test rig (run as root), the RTX 2060 as GPU 0:

```
A = NVIDIA GeForce RTX 2060 (04:00), B = NVIDIA GeForce RTX 3060 (2b:00)
A: 64 MiB in memory type 1 (DEVICE_LOCAL ), heap 0
dma-buf in the kernel: 67108864  ...  nvidia_drm  ...
A fills its exported buffer:     287.2 GB/s
B: imported A's memory
B copies into A:     2.93 GB/s, checked on A: OK (0 wrong words)
B reads from A:      1.14 GB/s, checked on B: OK (0 wrong words)
4-byte copy B -> A:   2.14 us
ALL OK
```

Expected:

- The last line must be `ALL OK`, and the exporter must say `nvidia_drm`.
- With the stock module it says `drm`, and the run stops at `B cannot import A's dma-buf: no common memory type`.
  Repeat D2.
- Wrong words mean that the board does not carry the data between these two slots: see [Limits](#limits).

Both directions at once, and CUDA's copy through system RAM for comparison, run as in
[volta-dmabuf.md V4](volta-dmabuf.md#v4-test-each-card-writes-and-reads-the-others-memory). Build
[`staged_baseline.cu`](../tools/staged_baseline.cu) for both cards:
`-gencode=arch=compute_75,code=sm_75 -gencode=arch=compute_86,code=sm_86`.

### A one-way copy is slow while the receiving card sits idle

**Time a copy into a card that is busy, as it is in real use.** An idle GeForce card drops to the power state P8 and
its PCIe link to Gen1, and writes arriving from the other GPU do not wake it.

- For the RTX 2060 in the x4 chipset slot that capped a long copy into it at 1.08 GB/s (link `Gen1 x4`). The RTX 3060
  at `Gen1 x16` still received at full speed.
- When both cards work, as in the both-ways test or a model split across them, the links stay at Gen3.
- Locking the clocks (`nvidia-smi -lgc`) only reached P5 and Gen2 (1.85 GB/s).

To time one direction, keep the receiving card busy with [`tools/keep_busy.cu`](../tools/keep_busy.cu): one block
spinning, no memory traffic. Run it on the receiving card only. On the sending card it would take turns with the copy
and slow it down.

```bash
nvcc -O2 -gencode=arch=compute_75,code=sm_75 -gencode=arch=compute_86,code=sm_86 keep_busy.cu -o keep_busy
CUDA_DEVICE_ORDER=PCI_BUS_ID ./keep_busy 0 120 &
NO_READ=1 REPS=40 ./p2p_dmabuf 0 1 1024
nvidia-smi --query-gpu=index,pstate,pcie.link.gen.current,pcie.link.width.current --format=csv
```

Expected: GPU 0 at `P2` and link generation 3 while the copy runs, and about 2.9 GB/s.

## D4. llama.cpp: one model across both cards

For llama.cpp, first consider its CUDA backend built with NCCL ([nccl.md](nccl.md)). It was faster than this Vulkan
route on every pair where both ran. This section is for llama.cpp's Vulkan backend.

The changed llama.cpp of [volta-dmabuf.md V6](volta-dmabuf.md#v6-llamacpp-tensor-parallel-with-an-all-reduce-through-shared-video-memory)
runs on this pair unchanged; V6 has the build commands. With `GGML_VK_ALLREDUCE_P2P=1`, its
[tensor-parallel](glossary.md#tensor-parallel-tensor-split-layer-split) mode (`-sm tensor`) adds up each layer's
results through shared video memory instead of system RAM. That adding up is an
[all-reduce](glossary.md#all-reduce). On this pair the shared all-reduce gave the same results at the same speed as
system RAM ([results](results/llama-vulkan.md)).

Before loading a model larger than about 4 GB, give **both** cards `RMForceStaticBar1=0`
([the commands](troubleshooting.md#vulkan-the-kernel-log-fills-with-dmaallocmapping_gm107-cant-alloc-va-space)). With
[static BAR1](glossary.md#static-and-dynamic-bar1) on, the RTX 3060 lets Vulkan map only 4 GB of its 16 GB window,
and the kernel log fills with driver lines.

```bash
GGML_VK_ALLREDUCE_P2P=1 tools/llama.cpp/build-vk/bin/llama-bench -m model.gguf -ngl 99 -sm tensor -ts 1/2 -p 512,2048 -n 128 -r 3
```

`-ts 1/2` gives the 6 GB card a third of every layer.

## Limits

- **The board must carry the data between the two slots** (peer traffic), as for CUDA P2P. On a mining board with
  PCIe switches nothing arrived, and nothing said so
  ([troubleshooting](troubleshooting.md#on-a-board-that-does-not-carry-peer-traffic)).
- **Vulkan does the copies.** CUDA itself does not see this route; NCCL programs reach it through the NCCL fork.
- **A card shares only what fits its [memory window](glossary.md#bar1-the-memory-window).** A Turing card's stock
  256 MB window shares buffers up to 224 MiB, measured on 580 with an RTX 2060.
  [machine-setup.md step 3](machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory) enlarges it. RTX 30
  cards and newer usually show all their memory with Resizable BAR on.
- **An idle receiving card in a narrow slot is slow** (D3). Under a real load it is not.
- **Write across, do not read across in bulk.** Reads of the other card's memory are slower. Heavy reads in both
  directions at once reset the Turing rig
  ([troubleshooting](troubleshooting.md#the-machine-resets-data-fabric-sync-flood)).
- **Loaded by hand** with the display manager stopped, **or at every boot** ([boot-install.md](boot-install.md)). On
  615 the boot install was tested without a reboot: installed, then `nvidia-drm` reloaded through `modprobe` as udev
  loads it, `Y`, 0 wrong words, uninstalled, on three RTX 3090s. Its reboot was tested on the closed 580.
- **Not on Grace systems** (GH200, GB200): 615 itself refuses to map video memory there unless the buffer is
  physically contiguous.

## Undo

Reboot: the stock `nvidia-drm` loads again, and the crash settings of D2 are gone. Nothing was installed. With the boot
install: `sudo vramshare-boot uninstall --yes`, then reboot ([boot-install.md](boot-install.md#back-to-the-stock-nvidia-drm)).

## Moved from this page

Sections that were on this page, for older links:

| Section | Now in |
|---|---|
| <a id="what-changed-from-the-580-version"></a>What changed from the 580 version | [how-it-works.md](how-it-works.md#what-changed-from-the-580-version) |
| <a id="credits"></a>Credits | [how-it-works.md](how-it-works.md#credits) |
| <a id="test-rig"></a>Test rig | [results/copies.md](results/copies.md#test-rig) |
| <a id="d5-three-rtx-3090s"></a>D5. Three RTX 3090s | [results/copies.md](results/copies.md#d5-three-rtx-3090s) |
| <a id="results"></a>Results | [results/copies.md](results/copies.md#copies-on-driver-615) |
| <a id="not-tested-yet"></a>Not tested yet | [compatibility.md](compatibility.md#not-tested-yet) |
