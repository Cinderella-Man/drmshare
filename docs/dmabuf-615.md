# Memory sharing on driver 615: an RTX 2060 and an RTX 3060

The memory sharing of [volta-dmabuf.md](volta-dmabuf.md) also works on driver 615, the driver of the [P2P guide](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus), for the cards that driver
supports (Turing and newer). One opt-in option in `nvidia-drm` (**DRMShare**), built from Ubuntu's own copy of the
driver source, lets Vulkan on one card import the other card's video memory through a Linux dma-buf, and each card
copies straight into the other's memory. Tested on an RTX 2060 + RTX 3060, a pair CUDA refuses because the two cards are of different
generations. No patched driver and no patched `libcuda` are involved.

This is **not CUDA P2P**: CUDA itself still sees no peer access. Vulkan programs can use it, and so can NCCL programs
(llama.cpp's CUDA backend, PyTorch DDP, vLLM) through the [NCCL fork](nccl.md)
([what this is, and what it is not](how-it-works.md#what-this-is-and-what-it-is-not)).

Verified on 2026-11-24 on one pair (Ubuntu's 615.71.09 open packages; the same pair also on 580 and
595, see [dmabuf-drivers.md](dmabuf-drivers.md) for every driver version), and with llama.cpp on 2026-11-25 (D4). The changed module is loaded by hand and gone
after a reboot, or installed for every boot with [`scripts/drmshare-boot`](boot-install.md) (on 615: installed and
loaded through `modprobe` without a reboot; the reboot itself was tested on the closed 580).

## D0. Install driver 615.71.09

First the BIOS: **Above 4G Decoding** on, Resizable BAR on if the BIOS has it, the IOMMU on, Secure Boot off
([machine-setup.md](machine-setup.md): every step).

Then Ubuntu's own packages of the 615 branch, with the open kernel modules; they put the driver source in
`/usr/src/nvidia-615.71.09`, which D1 builds from. `ubuntu-drivers devices` recommends `nvidia-driver-595-open`: do not
take that one, install the 615 branch by name. (Coming from driver 580 as in [volta-dmabuf.md](volta-dmabuf.md): first
`sudo apt-mark unhold` the 580 packages and `sudo apt purge` them, as V1 does for 615.)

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

The first line must contain `NVIDIA UNIX Open Kernel Module for x86_64  615.71.09`, and the directory must exist.

The `nvidia-drm` you build in D1 must match the running driver's version exactly. Hold every 615 package, so that apt
(or unattended-upgrades) does not move them to a newer release:

```bash
dpkg -l | awk '/^ii/ && $2 ~ /615/ {print $2}' | xargs sudo apt-mark hold
```

Undo later with `apt-mark unhold`, the same way.

## D1. Build nvidia-drm with the option

Needs the 615 packages of [D0](#d0-install-driver-6157109). The P2P guide's patched driver is not needed.

Take a copy of that source, apply the build fixes Ubuntu's DKMS applies for your kernel, and put the three changed
files in. DKMS lists the fixes in `dkms.conf` (`PATCH[n]`, each with the kernels it is for in `PATCH_MATCH[n]`); a copy
built by hand does not get them. On kernel 7.0 these are two:

```bash
cd ~/drmshare   # this repository
git submodule update --init --depth 1 tools/open-gpu-kernel-modules-615
grep -E '^PATCH(_MATCH)?\[' /usr/src/nvidia-615.71.09/dkms.conf
cp -a /usr/src/nvidia-615.71.09 ~/nv615-src
cd ~/nv615-src
for p in buildfix_kernel_7.0-dma_buf_invalidate_mappings.patch buildfix_kernel_7.0-cxl_structs.patch; do patch -p1 < patches/$p; done
cp ~/drmshare/tools/open-gpu-kernel-modules-615/kernel-open/nvidia-drm/{nvidia-drm-gem.c,nvidia-drm-gem-nvkms-memory.c,nvidia-drm-gem-nvkms-memory.h} nvidia-drm/
make -j"$(nproc)" SYSSRC=/lib/modules/$(uname -r)/build modules
modinfo -F parm nvidia-drm.ko | grep peer
```

Expected: a 147 MB checkout, about 30 seconds of build, and
`peer_vidmem_dmabuf:Export video memory as dma-bufs another GPU can import (memory sharing through BAR1, not CUDA P2P) (bool)`.
Without the kernel 7.0 fixes the build stops at `nv-linux.h: error: field 'cxlds' has incomplete type`. With them it
can still stop there in a tree built before for another kernel: its `conftest/` describes the old kernel (seen in an
outside report with the P2P driver). Run `make SYSSRC=/lib/modules/$(uname -r)/build clean` first, which removes it,
or start from a fresh copy of `/usr/src/nvidia-615.71.09`. Ubuntu's fixes do not touch the three files. Only
`nvidia-drm.ko` is used; the other modules of this build stay unused.

## D2. Load it (until the next reboot)

As on 580 ([volta-dmabuf.md V3](volta-dmabuf.md#v3-load-it-until-the-next-reboot)): stop the display manager, which
holds `nvidia-drm`, and let the machine reboot itself after a kernel crash instead of hanging.

```bash
sudo sysctl kernel.panic=10 kernel.panic_on_oops=1
sudo systemctl stop display-manager
sudo rmmod nvidia_drm
sudo insmod ~/nv615-src/nvidia-drm.ko modeset=1 fbdev=1 peer_vidmem_dmabuf=1
cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf
```

Expected: `Y`. Undo: reboot (the stock module loads again).

**Or at every boot**, with the display manager left running: [boot-install.md](boot-install.md) builds the same module
for the installed driver and every kernel (Ubuntu's kernel 7.0 fixes included), installs it next to the stock one and
rebuilds it after kernel and driver updates. Test it by hand first (D3).

## D3. Test: each card writes and reads the other's memory

The same Vulkan test as [volta-dmabuf.md V4](volta-dmabuf.md#v4-test-each-card-writes-and-reads-the-others-memory).
GPU numbers follow the PCI bus order, as `nvidia-smi` counts them; the first number owns the memory, the second copies
into it.

```bash
sudo apt install -y libvulkan-dev
cd ~/drmshare/tools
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

The last line must be `ALL OK`, and the exporter must say `nvidia_drm`: with the stock module it says `drm`, and the
run stops at `B cannot import A's dma-buf: no common memory type`. D0 to D3 were run again as written on 2026-11-28, from a fresh clone, on
three RTX 3090s on another machine (AMD X570, one card behind the chipset, 256 MB windows): D0's checks (615 was already
installed), D1 in 27 s, D2 `Y`, and D3 `ALL OK` in all four directions tried, 0 wrong words, 6.60 GB/s through the
chipset's x4 link and 13.2 GB/s between the two cards on CPU lanes. Both directions at once, and CUDA's copy through
system memory for comparison, as in V4 (build [`staged_baseline.cu`](../tools/staged_baseline.cu) for both cards:
`-gencode=arch=compute_75,code=sm_75 -gencode=arch=compute_86,code=sm_86`).

**Time a copy into a card that is busy, as it is in real use.** An idle GeForce card drops to P8 and its PCIe link to
Gen1, and writes arriving from the other GPU do not wake it. For the RTX 2060 in the x4 chipset slot that capped a long
copy into it at 1.08 GB/s (link `Gen1 x4`); the RTX 3060 at `Gen1 x16` still received at full speed. When both cards
work, as in the both-ways test or a model split across them, the links stay at Gen3. Locking the clocks
(`nvidia-smi -lgc`) only reached P5 and Gen2 (1.85 GB/s). To time one direction, keep the receiving card busy with
[`tools/keep_busy.cu`](../tools/keep_busy.cu) (one block spinning, no memory traffic), on the receiving card only:
on the sending card it would take turns with the copy and slow it down.

```bash
nvcc -O2 -gencode=arch=compute_75,code=sm_75 -gencode=arch=compute_86,code=sm_86 keep_busy.cu -o keep_busy
CUDA_DEVICE_ORDER=PCI_BUS_ID ./keep_busy 0 120 &
NO_READ=1 REPS=40 ./p2p_dmabuf 0 1 1024
nvidia-smi --query-gpu=index,pstate,pcie.link.gen.current,pcie.link.width.current --format=csv
```

Expected: GPU 0 at `P2` and link generation 3 while the copy runs, and about 2.9 GB/s.

## D4. llama.cpp: one model across both cards

The changed llama.cpp of [volta-dmabuf.md V6](volta-dmabuf.md#v6-llamacpp-tensor-parallel-with-an-all-reduce-through-shared-video-memory)
runs on this pair unchanged: with `GGML_VK_ALLREDUCE_P2P=1` its tensor-parallel mode (`-sm tensor`) adds up each
layer's results through shared video memory instead of host RAM. Before loading a model larger than about 4 GB, give
**both** cards `RMForceStaticBar1=0` ([the commands](troubleshooting.md#vulkan-the-kernel-log-fills-with-dmaallocmapping_gm107-cant-alloc-va-space)):
with static BAR1 on, the RTX 3060 lets Vulkan map only 4 GB of its 16 GB window, and the kernel log fills with driver
lines ([troubleshooting](troubleshooting.md#vulkan-the-kernel-log-fills-with-dmaallocmapping_gm107-cant-alloc-va-space)).

```bash
GGML_VK_ALLREDUCE_P2P=1 tools/llama.cpp/build-vk/bin/llama-bench -m model.gguf -ngl 99 -sm tensor -ts 1/2 -p 512,2048 -n 128 -r 3
```

## Limits

- **Needs a board that carries peer traffic**, like CUDA P2P. On a mining board with PCIe switches nothing arrived,
  and nothing said so ([volta-dmabuf.md](troubleshooting.md#on-a-board-that-does-not-carry-peer-traffic)).
- **Vulkan only.** CUDA, NCCL, PyTorch and vLLM do not see this route.
- **A card shares only what fits its memory window.** A Turing card's stock 256 MB window shares buffers up to
  224 MiB (measured on 580 with an RTX 2060); [machine-setup.md step 3](machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory) enlarges it. RTX 30 cards and newer usually
  show all their memory with Resizable BAR on.
- **An idle receiving card in a narrow slot is slow** (above). Under a real load it is not.
- **Write across, do not read across** in bulk: reads of the other card's memory are slower, and heavy reads in both
  directions at once reset the Turing rig ([troubleshooting](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/troubleshooting.md#the-machine-resets-data-fabric-sync-flood)).
- **Loaded by hand,** with the display manager stopped, or at every boot ([boot-install.md](boot-install.md)). On 615
  the boot install was tested without a reboot (three RTX 3090s: installed, then `nvidia-drm` reloaded through
  `modprobe` as udev loads it, `Y`, 0 wrong words, uninstalled); its reboot was tested on the closed 580.
- **Not on Grace systems** (GH200, GB200): 615 itself refuses to map video memory there unless the buffer is
  physically contiguous.

## Undo

Reboot: the stock `nvidia-drm` loads again, and the crash settings of D2 are gone. Nothing was installed. With the boot
install: `sudo drmshare-boot uninstall --yes`, then reboot ([boot-install.md](boot-install.md#back-to-the-stock-nvidia-drm)).

## Moved from this page

Sections that were on this page, for older links:

| Section | Now in |
|---|---|
| <a id="what-changed-from-the-580-version"></a>What changed from the 580 version | [how-it-works.md](how-it-works.md#what-changed-from-the-580-version) |
| <a id="credits"></a>Credits | [how-it-works.md](how-it-works.md#credits) |
| <a id="test-rig"></a>Test rig | [results/copies.md](results/copies.md#test-rig) |
| <a id="d5-three-rtx-3090s"></a>D5. Three RTX 3090s | [results/copies.md](results/copies.md#d5-three-rtx-3090s) |
| <a id="results"></a>Results | [results/copies.md](results/copies.md#results-1) |
| <a id="not-tested-yet"></a>Not tested yet | [compatibility.md](compatibility.md#not-tested-yet) |
