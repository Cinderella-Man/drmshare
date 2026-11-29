# Volta + Ampere: memory sharing between a Tesla V100 and an RTX 3090, experimental

A Tesla V100 cannot run on the [P2P guide](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus)'s patched driver, and NVIDIA's own driver refuses P2P between a V100 and a GeForce
card (`nvidia-smi topo -p2p` says `NS`). This page shares video memory between the two cards instead: one GPU's memory
is imported into the other through a Linux dma-buf, and each card copies straight into the other's memory. It runs on
NVIDIA's own closed 580 driver without touching any NVIDIA binary: one opt-in option in `nvidia-drm` (which NVIDIA
ships as source) does it. This repository calls that change **DRMShare** (formerly Hidden GEM), after `nvidia-drm`, NVIDIA's
part of Linux's DRM (Direct Rendering Manager): the buffers it shares are DRM's GEM objects, and the ability was already
there, hidden in NVIDIA's own open-source code. This is not CUDA P2P; [the next section](#what-this-is-and-what-it-is-not) spells out the
difference.

| | Through host RAM (CUDA today) | **dma-buf route** | Real CUDA P2P, RTX 3090 pair ([benchmarks.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/benchmarks.md)) |
|---|---|---|---|
| Copy one way, 3090 -> V100 / V100 -> 3090 | 2.50 / 2.79 GB/s | **2.96 / 3.26 GB/s** | 2.96 / 3.27 GB/s |
| Both ways at once (writes) | | **5.62 GB/s** | 5.52 GB/s |
| A small (4-byte) copy | 17.0 / 19.5 µs | **1.0-2.4 / 2.1-3.1 µs** | 1.06 / 1.90 µs |
| Byte-exact checks | | 20 runs x 1 GiB, 0 wrong words | |

Same two slots in all three columns, so the same PCIe ceiling: the V100's chipset slot (PCIe 3.0 x4). The route is
reachable from **Vulkan** only. CUDA programs (NCCL, PyTorch, vLLM) cannot use it. llama.cpp can: with a second small
change its tensor-parallel mode exchanges each layer's results straight between the two cards
([V6](#v6-llamacpp-tensor-parallel-with-an-all-reduce-through-shared-video-memory)).

**Experimental.** Verified on 2026-11-24 on two machines, one driver version (580.178.04). Run the checks on your own
cards. The changed module is loaded by hand and gone after a reboot, or installed for every boot with
[`scripts/drmshare-boot`](boot-install.md) (tested with reboots on the V100 + RTX 3090).

## What this is, and what it is not

**It is memory sharing.** Vulkan on one GPU allocates video memory and exports it as a dma-buf, Linux's standard way
to hand a buffer from one device to another. Vulkan on the other GPU imports it, and that GPU's copy engine then
writes into (or reads from) the first card's memory over PCIe, without a stop in system RAM.

**It is not CUDA P2P**, and nothing on this page turns CUDA P2P on:

- `nvidia-smi topo -p2p r` still says `NS` for the pair, and `cudaDeviceCanAccessPeer` still says 0.
- CUDA, NCCL, PyTorch and vLLM do not see the shared memory and keep going through system RAM. Only Vulkan programs
  written for it use it: this page's test program and the changed llama.cpp in [V6](#v6-llamacpp-tensor-parallel-with-an-all-reduce-through-shared-video-memory),
  and, experimentally, CUDA programs that talk through an NCCL fork whose transport moves data with Vulkan's copy
  engines ([nccl.md](nccl.md)).
- It is not the GeForce P2P patch of the P2P guide either: different driver (NVIDIA's closed 580), different
  mechanism.

**Why the numbers sit next to CUDA P2P's.** Underneath, the transfer is the same kind: one GPU's DMA engine writing
into the other card's memory window (BAR1) over PCIe. So the speeds are comparable, and the tables compare them. That
comparison is all it is.

**Why some names still say P2P.** Code and log names use the word because of that hardware path: the llama.cpp
variable `GGML_VK_ALLREDUCE_P2P`, its log lines, and the module option's description ("P2P through BAR1"). They are
quoted exactly as they are, so you can match them; the text around them says memory sharing.

## Why not the P2P guide's driver

The P2P guide's driver is built on NVIDIA's open kernel modules, which need the GSP, a processor that came with Turing.
NVIDIA's own README: the open modules "can be used on any Turing or later GPU". A V100 (Volta) has none, and the open
source has no Volta chip table at all (`halmgrGetHalForGpu()` finds nothing, the probe prints "does not include the
required GPU System Processor"). The part of the driver that drives the hardware runs as closed firmware on the GSP;
the open half calls it through 222 different remote procedure calls. Adding Volta would mean rewriting that firmware's
work for Volta on the CPU, and NVIDIA never published the Volta power-management firmware, so such a port would likely
stay at the card's start-up clocks. NVIDIA's CUDA library also dropped Volta after branch 580. Not realistic.

Nor would it be faster. Measured on three RTX 3090s (Qwen3.8-27B Q8_0, llama.cpp with stock NCCL, 2026-11-27): driver
615 open, 615 closed with the GSP on and off, 580 closed with the GSP on and off are all within 0.5 % of each other
(tensor split 1,484-1,490 tokens/s on 2048-token prompts, 51.0-51.2 generating), with byte-identical answers. 580 with
the GSP off is the situation a V100 is always in, and it is as fast as the rest.

NVIDIA's closed 580 driver runs both cards. Its core is a binary, but two parts of it are source: the interface layer
of `nvidia.ko` and the whole of `nvidia-drm`. That is enough. For cards that driver 615 supports (Turing and newer), the
same option exists for 615, tested on an RTX 2060 + RTX 3060: [dmabuf-615.md](dmabuf-615.md). Every driver version
tested, in one table: [dmabuf-drivers.md](dmabuf-drivers.md).

## What the closed 580 driver does with the pair

| Path | Stock 580 |
|---|---|
| `nvidia-smi topo -p2p r` / `w` | `NS` both |
| [Route 2](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/mixed-generations.md#route-2-io-memory-without-cuda-peer-access) (`p2p_iomem`: register the other GPU's memory window as I/O memory) | refused, `invalid argument`. The check sits in the binary core, with no switch |
| CUDA: export GPU memory as a dma-buf | not supported (`CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED` is 0; the closed package's `nv-dmabuf.c` is a stub) |
| Vulkan: export video memory as a dma-buf | works (`VK_EXT_external_memory_dma_buf`) |
| Vulkan: import that dma-buf on the other NVIDIA GPU | fails: no common memory type. The kernel log shows `__nv_drm_gem_nvkms_prime_dup ... Failed to import NVKMS memory to GEM object` |

The last row is the whole problem, and it is in `nvidia-drm`:

- For a buffer from another NVIDIA GPU, `nvidia-drm` insists on an internal duplicate step (NVKMS `dupMemory()`)
  that fails across GPUs, and never tries Linux's standard dma-buf attach.
- Its standard path could not have served it either: it describes a buffer as a list of system-RAM pages, and video
  memory has none.

On the receiving side the closed core needs no change. `nvidia-drm` hands it the attached buffer as a list of device
addresses (`getSystemMemoryHandleFromSgt`), and its open interface code already takes a list without pages as it is:
`nv_register_sgt()` "Populate[s] phys addrs with DMA addrs from SGT", and `nv_dma_map_sgt()` "use[s] that directly".
The I/O-memory check that stops route 2 is not on this path.

## The change: one opt-in option in nvidia-drm

One commit, [`9904ca0`](https://github.com/Cinderella-Man/open-gpu-kernel-modules/commit/9904ca03caa2d1e133715fd902e503961d000eaa), on top of NVIDIA's own `580.178.04` tag in a fork of NVIDIA's open driver
(branch `580-peer-vidmem-dmabuf`, pinned in this repository as `tools/open-gpu-kernel-modules-580`). It changes three
files of `nvidia-drm` (127 lines) and adds the module option `peer_vidmem_dmabuf` (default off):

- **Export:** a video-memory buffer gets its own dma-buf handlers. Each importer gets a one-entry address list without
  pages, pointing at the buffer's place in this GPU's memory window (BAR1; NVKMS already maps it there for CPU
  access), mapped for the importing device with `dma_map_resource()`.
- **Import:** such a buffer from another GPU goes through the standard dma-buf attach instead of `dupMemory()`.

With the option off, the module behaves exactly like the stock one (checked: same refusal, same log line).

The technique is not new on Linux. AMD's `amdgpu` has exported video memory to peers this way since about 2020
(Christian König's dma-buf series, which the kernel names peer-to-peer), and the kernel has a `peer2peer` attach flag
for importers that can handle
memory without pages. This change applies it to `nvidia-drm`. A cleaner version should honour that flag, and hand the
address list only to importers that set it.

## Test rigs

| | Two V100s | V100 + RTX 3090 (the test rig) |
|---|---|---|
| Board, CPU | ASUS TUF GAMING B450-PLUS II, Ryzen 7 5700X | B550 board, Ryzen 9 3900X |
| GPU in the CPU slot | Tesla V100-PCIE-32GB, PCIe 3.0 x16 | RTX 3090 (GA102), PCIe 4.0 x16, 32 GB window (Resizable BAR) |
| GPU in the chipset slot | Tesla V100-PCIE-32GB, **PCIe 2.0 x4** | Tesla V100-PCIE-32GB, PCIe 3.0 x4 |
| Memory windows | 32 GB each, from the factory | 32 GB each |
| Software | Ubuntu 24.04.5, kernel 7.0.0-43, `nvidia-driver-580` 580.178.04 (Ubuntu's prebuilt modules), CUDA 12.9 | Ubuntu 26.04.1, kernel 7.0.0-44, `nvidia-driver-580` 580.178.04 (DKMS), Ubuntu's CUDA 12.4 |

Both run `iommu=pt` ([machine-setup.md step 2](machine-setup.md#2-iommu-in-passthrough-mode)). A V100 PCIe has no fan: give
it airflow straight through its fins. It takes an 8-pin CPU (EPS) power plug, not a PCIe one.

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

## V5. Results

V100 + RTX 3090, 64 MiB, every word checked. The V100 sits in the B550 board's chipset slot, **PCIe 3.0 x4** (about 3.3 GB/s each way at most),
the RTX 3090 in a CPU slot (PCIe 4.0 x16): the x4 link sets every speed below, for any route between the two cards.

| | Copies into the other card | Reads from it | 4-byte copy |
|---|---|---|---|
| V100's memory, 3090's copy engine | 2.96 GB/s | 1.14 GB/s | 1.04 µs |
| 3090's memory, V100's copy engine | 3.27 GB/s | 2.93 GB/s | 2.08 µs |
| Both ways at once (1 GiB, writes) | 2.76 + 2.86 = **5.62 GB/s** | | |

Soak, 20 runs at 1 GiB, one direction at a time: 20/20 `ALL OK`, 0 wrong words, nothing in the kernel log. Medians:
writes 2.96 / 3.26 GB/s, reads 1.14 / 1.38 GB/s, 4-byte copy 2.39 / 3.11 µs. Writes hold their speed at 1 GiB, reads of
the 3090's memory drop (2.93 GB/s at 64 MiB): write across, do not read across.

Two V100s on the second machine: 1.67 / 1.63 GB/s writes, 0.91 / 1.12 GB/s reads, 20/20 soak runs byte-exact. NVIDIA's
native CUDA P2P between the same two V100s: 1.62 / 1.67 GB/s. Both are capped by that board's PCIe 2.0 x4 chipset slot.

### V100 + RTX 2060 (Volta + Turing)

Same test rig, the V100 still in the chipset slot (PCIe 3.0 x4), an RTX 2060 (TU104) in the CPU slot (PCIe 3.0 x16);
same driver and steps.

**With the 2060's stock 256 MB window**, the memory sharing works for buffers that fit in it: 64 MiB both ways byte-exact
(writes 2.92 / 3.28 GB/s, reads 1.17 / 2.87 GB/s, a 4-byte copy in 1.15 / 2.17 µs), and the 2060 shared up to 224 MiB.
At 512 MiB its buffer no longer fits the window: `nvidia-drm` logs `Failed to map NvKmsKapiMemory` and the import is
refused (`no common memory type`). No crash, no wrong data.

**With the window enlarged to 8 GB** ([machine-setup.md step 3](machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory): the boot-time resize after the USB-C step), 1 GiB,
every word checked:

| | Through system memory (CUDA's `cudaMemcpyPeer`) | Memory sharing |
|---|---|---|
| Copy 2060 -> V100 | 2.27 GB/s | **2.91 GB/s** |
| Copy V100 -> 2060 | 2.51 GB/s | **3.28 GB/s** |
| Both ways at once (writes) | | **5.62 GB/s** (2.73 + 2.89) |
| A 4-byte copy, 2060 -> V100 / V100 -> 2060 | 19.9 / 21.5 µs | **2.15 / 3.19 µs** |
| Reads of the other card's memory | | 1.15 / 1.63 GB/s |

Soak, 20 runs at 1 GiB, one direction at a time: 20/20 `ALL OK`, 0 wrong words, nothing in the kernel log. Medians:
writes 2.91 / 3.28 GB/s, reads 1.15 / 1.61 GB/s, 4-byte copy 2.15 / 3.18 µs (the V100's memory / the 2060's memory).
Both ways at once gives the same 5.62 GB/s as with the RTX 3090: the V100's chipset slot is the ceiling for every pair.

### V100 + GTX 1070 Ti (Volta + Pascal)

Same test rig and steps, the RTX 2060 swapped for a GTX 1070 Ti (GP104) in the CPU slot (PCIe 3.0 x16; the V100 still
in the PCIe 3.0 x4 chipset slot). Stock `nvidia-drm` refuses the
import (`no common memory type`), the changed one allows it.

The 1070 Ti's memory window stays at 256 MB (the P2P guide's resize step is for Turing cards), so the buffers it shares stop
at 224 MiB: at 256 and 512 MiB `nvidia-drm` logs `Failed to map NvKmsKapiMemory` and the import is refused. No crash, no
wrong data. The V100's own buffers have no such limit: the 1070 Ti copies into 1 GiB of the V100's memory.

| | Through system memory (CUDA's `cudaMemcpyPeer`) | Memory sharing |
|---|---|---|
| Copy 1070 Ti -> V100 (1 GiB) | 2.82 GB/s | **2.96 GB/s** |
| Copy V100 -> 1070 Ti (192 MiB) | 3.22 GB/s | **3.28 GB/s** |
| Both ways at once (writes, 192 MiB x 100 each, three rounds) | | **5.63 GB/s** (2.75 + 2.88) |
| A 4-byte copy, 1070 Ti -> V100 / V100 -> 1070 Ti | 18.4 / 20.4 µs | **1.51 / 2.17 µs** |
| Reads of the other card's memory | | 1.18 / 2.84 GB/s |

Soak, 20 runs, one direction at a time (1 GiB of the V100's memory, 192 MiB of the 1070 Ti's): 20/20 `ALL OK`, 0 wrong
words, nothing new in the kernel log. Medians: writes 2.96 / 3.28 GB/s, reads 1.18 / 2.83 GB/s, 4-byte copy
1.51 / 2.17 µs (the V100's memory / the 1070 Ti's memory).

With this card, CUDA's copy through system memory is almost as fast for big copies; what the memory sharing adds is the
small copy (9-12 times shorter) and the same 5.6 GB/s both ways as with the other two cards.

### GTX 750 Ti + RTX 3090 (Maxwell + Ampere), no V100

The same board and driver (closed 580.178.04), the V100 swapped for a **GTX 750 Ti** (GM107, Maxwell, 2 GB) in the same
PCIe 3.0 x4 chipset slot, the RTX 3090 in the CPU slot (PCIe 4.0 x16). 580 is NVIDIA's last branch for Maxwell, and only
its closed package runs it. The steps are this page's V1-V4, unchanged: the stock `nvidia-drm` refuses the import
(`no common memory type`), the changed one allows it. Vulkan 1.4 on both cards.

Like the GTX 1070 Ti, the 750 Ti has a fixed 256 MB window (no Resizable BAR on Maxwell), so it shares buffers of up to
about 192-224 MiB; the 3090's own buffers have no such limit.

| | Through system memory (CUDA's `cudaMemcpyPeer`) | Memory sharing |
|---|---|---|
| Copy RTX 3090 -> 750 Ti (192 MiB) | 2.52 GB/s | **2.95 GB/s** |
| Copy 750 Ti -> RTX 3090 (1 GiB) | 2.80 GB/s | **3.28 GB/s** |
| Both ways at once (writes, 192 MiB x 100 each, three rounds) | | **5.63 GB/s** (2.75 + 2.88) |
| A 4-byte copy, 3090 -> 750 Ti / 750 Ti -> 3090 | 14.4 / 18.1 µs | **2.39 / 1.94 µs** |
| Reads of the other card's memory | | 1.16 / 1.29 GB/s |

Soak, 20 runs, one direction at a time (192 MiB of the 750 Ti's memory, 1 GiB of the 3090's): 20/20 `ALL OK`, 0 wrong
words, nothing new in the kernel log. Medians (in the table): writes 2.95 / 3.28 GB/s, reads 1.16 / 1.29 GB/s, 4-byte
copy 2.39 / 1.94 µs (the 750 Ti's memory / the 3090's memory).

The same chipset slot gives the same speeds as with the V100: the slot is the ceiling, not the card. llama.cpp's Vulkan
backend, Qwen3-0.6B Q8_0 split across both cards (`-sm tensor`), perplexity over 8 chunks: 20.3075 through the shared
memory and 20.3075 through host RAM, identical chunk for chunk.

CUDA programs can use it through the NCCL fork ([nccl.md](nccl.md#maxwell-a-gtx-750-ti-with-an-rtx-3090)); CUDA P2P
for this pair does not work, also with NVIDIA's `ForceP2P` key ([below](#nvidias-forcep2p-key-the-kernel-says-yes-cuda-still-says-no)).
As a llama.cpp partner a 750 Ti only costs speed (Qwen3.8-27B with DFlash2: 98 tokens/s on the RTX 3090 alone, 22.5
split across both): this pair shows coverage, not a gain.

### V100 + GTX 1650 SUPER (Volta + Turing TU116), three cards in one machine

The same board and driver, three generations at once (2026-11-27): the V100 in the CPU slot (PCIe 3.0 x16), an RTX 3090
in the chipset's x16-size slot (PCIe 3.0 x4), and a **GTX 1650 SUPER** (TU116, 4 GB, its window 256 MB at most) on a
USB-cable riser in one of the chipset's x1 slots. Two things to know about that setup first:

- **The riser needs the link held at 2.5 GT/s**, or the card falls off the bus when the driver starts it
  ([troubleshooting](troubleshooting.md#a-card-on-a-pcie-x1-riser-falls-off-the-bus-xid-79-when-the-driver-starts-it)).
  At 2.5 GT/s x1 it carries about 0.25 GB/s each way, and that is the ceiling for everything below with this card.
- **The RTX 3090 and the GTX 1650 SUPER cannot share memory with each other**: both sit behind the chipset, which does
  not pass traffic between its own slots
  ([troubleshooting](troubleshooting.md#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives)). The V100,
  on the CPU's lanes, works with each of them.

The default driver load (the GSP on for the two newer cards), 64 MiB, every word checked:

| Direction | Copies into the other card | Reads from it |
|---|---|---|
| V100's memory, 1650 SUPER's copy engine | 0.21 GB/s | 0.19 GB/s |
| 1650 SUPER's memory, V100's copy engine | 0.21 GB/s | 0.20 GB/s |
| V100's memory, 3090's copy engine | 3.27 GB/s | 2.57 GB/s |
| 3090's memory, V100's copy engine | 2.96 GB/s | 1.12 GB/s |

All four directions at once for 60 seconds, 64 MiB blocks with random pauses: **0 wrong in 47.9 GB checked** (0.90 +
1.95 GB/s on the 3090 pair, 0.17 + 0.20 GB/s on the 1650 SUPER pair), nothing in the kernel log. The first TU116 with
DRMShare: it works, at whatever its link carries.

**The same three cards on CPU lanes** (the board rebuilt the same day with a x16 -> 4 x x4 Gen 3 bifurcation splitter
in the CPU slot, the board's lane setting x4x4x4x4 and its speed Gen3; with the defaults the board found no card behind
the splitter at all: no picture, its VGA debug light on): each card on its own CPU port at PCIe 3.0 x4. **All six
directions work, the RTX 3090 <-> GTX 1650 SUPER pair included: 3.30 GB/s writes and 3.28-3.31 GB/s reads every way,
0 wrong; all six at once for 60 seconds, 196 GB checked, 0 wrong**, no link errors on the splitter's cables.

The NCCL fork on the V100 + GTX 1650 SUPER, one ring over all three, and llama.cpp across all three cards:
[nccl.md](nccl.md#three-generations-a-v100-a-gtx-1650-super-and-an-rtx-3090).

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

Correctness, Qwen3-0.6B Q8_0, perplexity over 16 chunks of 512 tokens of the P2P guide's own text:

| | Perplexity |
|---|---|
| layer split | 18.3425 +/- 0.95615 (different arithmetic) |
| tensor-parallel, upstream all-reduce | **18.3614 +/- 0.95733** |
| tensor-parallel, patched build, variable unset | **18.3614 +/- 0.95733** |
| tensor-parallel, all-reduce through shared video memory | **18.3614 +/- 0.95733** |

Speed, `llama-bench`, 5 repetitions, tokens per second:

| Qwen3-0.6B Q8_0 | Prompt, 512 | Prompt, 2048 | Generation, 128 |
|---|---|---|---|
| layer split | 12216 | 12547 | 318 |
| tensor-parallel, upstream all-reduce | 4115 | 3787 | 168 |
| tensor-parallel, all-reduce through shared video memory | 5048 (**+23 %**) | 4562 (**+20 %**) | 175 (**+4 %**) |

The all-reduce through shared video memory makes tensor-parallel 20-23 % faster on prompts. On a model this small, splitting by layer is still
faster than either: each layer is so little work that exchanging results after every layer dominates.

**Qwen3.8-27B Q8_0** ([unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/blob/main/Qwen3.8-27B-Q8_0.gguf),
29 GB, sha256 `a680f44a...`), split across the V100 and the RTX 3090. Perplexity over 8 chunks of 512 tokens: upstream
all-reduce and all-reduce through shared video memory both give **5.9896 +/- 0.32753**; the log shows a 40 MiB receive
buffer in each card. Speed, `llama-bench`, 3 repetitions, tokens per second:

| Qwen3.8-27B Q8_0 | Prompt, 512 | Prompt, 2048 | Generation, 128 |
|---|---|---|---|
| layer split | 433 +/- 48 | **504** | 23.3 |
| tensor-parallel, upstream all-reduce | 347 | 347 | 27.9 |
| tensor-parallel, all-reduce through shared video memory | 410 (**+18 %**) | 412 (**+18 %**) | **28.9** (+3.5 %) |

On the big model tensor-parallel pays off for generation: 27.9 tokens per second against 23.3 split by layer, which is
upstream's tensor parallelism at work. The all-reduce through shared video memory adds 3.5 % on top (28.9, the fastest
of the three for generation) and 18 % on prompts. Split by layer still reads a long prompt fastest.

**The slot layout decides the gain.** These runs had the V100 in the x4 chipset slot and the RTX 3090 in the x16 slot.
Measured again on 2026-11-26 in both layouts, same binary, same day, routes alternated (`-p 512,2048 -n 128 -r 3`,
tokens per second at 2048 / 128):

| Layout | Host RAM | Shared video memory |
|---|---|---|
| V100 in the x4 chipset slot, RTX 3090 in x16 (as above) | 347 / 27.8 | **413 / 28.9** (+19 % / +4 %) |
| V100 in x16, RTX 3090 in the x4 chipset slot | **474 / 30.1** | 388 / 30.2 (-18 % / 0 %) |

The V100 is the slower card and sets the pace. On the x4 link, reading the other card's partial results from host RAM
costs it most, and the shared all-reduce avoids those reads. On x16 they are cheap, while its write into the RTX 3090
then has to cross the 3090's x4 link, so stock llama.cpp is faster. On this board the fastest setup is the V100 on x16
with the all-reduce through host RAM.

**Against llama.cpp's CUDA backend.** The same cards in the first layout (V100 in the x4 chipset slot), the same day,
the same model and command, two rounds with the routes alternated; the CUDA routes from the same llama.cpp commit built
with CUDA 12.4 (CUDA 13 has no sm_70) and NCCL 2.32.6 for sm_70 + sm_86. CUDA refuses peer access between two
architectures, so every CUDA route goes through host memory. Tokens per second:

| Route | Prompts, 512 | Prompts, 2048 | Generation, 128 |
|---|---|---|---|
| Vulkan, all-reduce through host RAM | 347 | 347 | 27.9 |
| Vulkan, all-reduce through shared video memory | 412 | 412 | 28.9 |
| CUDA, generic copies through host RAM (`GGML_CUDA_ALLREDUCE=none`) | 419 | 420 | 33.1 |
| CUDA, built-in all-reduce through pinned host RAM | 668 | 647 | **34.7** |
| **CUDA with NCCL** (NCCL's shared host memory) | **739** | **719** | 33.2 |

The CUDA backend with NCCL reads prompts 74 % faster and generates 15 % faster than the Vulkan backend with memory
sharing, with no memory sharing and no P2P at all. For llama.cpp on this pair, use the CUDA backend built with NCCL;
memory sharing speeds up the Vulkan backend and other Vulkan programs. Perplexity over 8 chunks: 5.9896 on both Vulkan
routes, 5.993-5.996 on the CUDA routes, all within the ±0.33 error bar but not identical to each other; why the CUDA
routes differ (llama.cpp's NCCL path reduces some tensors in bf16) is still to be checked.

## On a board that does not carry peer traffic

The change removes NVIDIA's software refusals, not the hardware's: the data still travels from one card to the other
over PCIe, and the board has to route it. Tested on the P106-090 mining board from
[pascal-and-volta.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/pascal-and-volta.md#the-test-on-a-mining-box-the-driver-said-yes-the-hardware-said-no): Celeron
3865U (Intel Sunrise Point-LP chipset), nine P106-090 behind two ASMedia ASM1184e switches, IOMMU translated, the same
driver 580.178.04, with `nvidia-drm` built from [V2](#v2-build-nvidia-drm-with-the-option)'s steps. Writes only
(`NO_READ=1`), 64 MiB, both directions:

| Path between the two cards | Import | Words that arrived |
|---|---|---|
| Same ASM1184e switch | works | **0 of 16,777,216** |
| Two different switches | works | **0 of 16,777,216** |
| Chipset root port and a card behind a switch | works | **0 of 16,777,216** |

The software side works on Pascal too: the stock module refused the import, the changed one accepted it. Then the copy
engine "finished" (0.21 GB/s) and nothing arrived, on every path, with nothing in the kernel log: no IOMMU fault, no
PCIe error, no GPU error. So run [V4](#v4-test-each-card-writes-and-reads-the-others-memory)'s test, which checks every
word, on every new board before trusting it. What is known per board: [boards.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/boards.md).

**Two cards behind one AMD chipset** fail the same silent way on the test rig's B550 board: the chipset's ports answer a
request from one of its slots to another with Unsupported Request, so every word of the copy is lost, while each of the
two cards shares memory with a card in the CPU slot without a single wrong word. With the IOMMU translating, the traffic
goes to the CPU and back down instead and jams the chipset. Details and the error registers that show it:
[troubleshooting](troubleshooting.md#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives). At most one
card behind such a chipset; more cards need CPU lanes.

## Limits

- **Needs a board that carries peer traffic**, like CUDA P2P. On a mining board with PCIe switches nothing arrived,
  and nothing said so ([above](#on-a-board-that-does-not-carry-peer-traffic)); between two cards behind the same AMD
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

## NVIDIA's ForceP2P key: the kernel says yes, CUDA still says no

NVIDIA's driver reads a documented registry key, `ForceP2P` ([pascal-and-volta.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/pascal-and-volta.md#forcep2p-overriding-the-chipset-check)).
In 580's source (`p2p_caps.c`) it is checked before the chipset, topology and same-architecture tests. Loaded with
`NVreg_RegistryDwords="ForceP2P=0x11"` on the V100 + RTX 3090 (read-only check, no data moved):

| | Stock 580 | `ForceP2P=0x11` |
|---|---|---|
| `nvidia-smi topo -p2p r` / `w` | `NS` / `NS` | **`OK` / `OK`** |
| `nvidia-smi topo -p2p a` (atomics) | `NS` | `NS` |
| `cudaDeviceCanAccessPeer` ([`tools/p2p_access.cu`](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/tools/p2p_access.cu)), both ways | NO | **NO** |

The kernel driver accepts the pair, CUDA does not: `libcuda` has its own architecture check, the one that also
stops the RTX 2060 + RTX 3060 ([mixed-generations.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/mixed-generations.md#why-cuda-says-no)). CUDA P2P for this
pair would also need that check patched (as route 1 there does, on driver 615), and a test that forced P2P between a
data-center card and a GeForce card actually moves data correctly. The memory sharing on this page needs neither.

Tried on 2026-11-26, the V100 in the PCIe 3.0 x4 chipset slot:

- **Writes only** (`ForceP2P=0x10;RMPcieP2PType=1`): `nvidia-smi topo -p2p w` says `OK` both ways (reads `DR`, disabled
  as asked), but `cudaDeviceCanAccessPeer` stays NO, with the stock `libcuda` and with a copy patched at the same four
  checks as the P2P guide's 615 patch (580 keeps the compared field at another offset).
- **Reads allowed as well** (`ForceP2P=0x11;RMPcieP2PType=1`): the whole machine froze within about a second, while
  loading the driver or at the first CUDA call, before any data moved, and needed a power cycle (no Xid; the cards were fine after). The check
  in the table above, `0x11` without `RMPcieP2PType=1`, had loaded without trouble. Do not try this with a V100 in a
  chipset slot.

So CUDA P2P stays out for this layout. **The swapped layout froze too** (2026-11-27): with the V100 in the x16 CPU slot
and the RTX 3090 in the chipset slot, `ForceP2P=0x11;RMPcieP2PType=1` froze the machine within seconds again, while the
driver was being loaded with the key (the files on disk stop at the start of that load). Do not try reads-allowed
`ForceP2P` with a V100 on such a board, in either slot.

Tried again on 2026-11-27 with a **GTX 750 Ti (Maxwell) in the same chipset slot** and the RTX 3090, the same keys and
the same patched `libcuda` copy:

- **Writes only** (`0x10`): as with the V100, the kernel driver says `OK`, `cudaDeviceCanAccessPeer` stays NO.
- **Reads allowed** (`0x11`, with and without `RMPcieP2PType=1`): **no freeze** with this card (the freeze above was the
  V100's), and with the patched `libcuda` **`cudaDeviceCanAccessPeer` says YES both ways**. But
  `cudaDeviceEnablePeerAccess` fails both ways with `mapping of buffer object failed`, also when only the 750 Ti maps
  the RTX 3090's memory (32 GiB window). The driver itself refuses the peer mapping between the two chips; stock
  `libcuda` keeps saying NO.

So there is no CUDA P2P between a Maxwell and an Ampere card on 580 either; the memory sharing works for that pair
([above](#gtx-750-ti--rtx-3090-maxwell--ampere-no-v100)).

## Not tested yet

- Other GPU pairs on a board that carries peer traffic: any two NVIDIA GPUs with Vulkan on driver 580 should behave the
  same. Data crossed between two V100s, a V100 and an RTX 3090, a V100 and an RTX 2060, a V100 and a GTX 1070 Ti,
  a V100 and a GTX 1650 SUPER, and a GTX 750 Ti (Maxwell) and an RTX 3090 (and, on driver 615, an RTX 2060 and an RTX 3060:
  [dmabuf-615.md](dmabuf-615.md)); two P106-090s (Pascal) imported each other's memory, but on a board that carried
  nothing.

## Credits

- **NVIDIA:** `nvidia-drm` and the interface layer of `nvidia.ko` ship as source, MIT-licensed; the interface code
  already handled imported address lists without pages.
- **Christian König and the amdgpu developers:** the dma-buf technique for sharing video memory between devices.
- **ggml-org/llama.cpp:** tensor parallelism, and the Vulkan all-reduce this builds on
  ([PR #25051](https://github.com/ggml-org/llama.cpp/pull/25051) by pwilkin, merged 2026-11-02, host-memory transport).
- **TheBlueMatt:** the first direct GPU-to-GPU Vulkan all-reduce for llama.cpp, on Intel Xe, in a fork
  ([commit 5eb904a](https://github.com/TheBlueMatt/llama.cpp/commit/5eb904aaad6cc865bed2b30aad2559ef90558563),
  [issue #22648](https://github.com/ggml-org/llama.cpp/issues/22648)); not merged. It imported memory with Vulkan's
  external-memory fds across devices, which he later flagged against a Vulkan validity rule; this page's version imports
  through the dma-buf handle type, which Vulkan defines for sharing between devices.
- [volta-forever](https://github.com/nbald/volta-forever) (nbald) was checked: a user-space layer that runs CUDA 13
  programs on a V100 under driver 580. It does not share memory between GPUs.
