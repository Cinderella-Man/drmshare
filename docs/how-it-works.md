# How VRAMShare works

- **What you get:** the explanation behind VRAMShare. Nobody needs this page to use it. It says what the one changed
  part of NVIDIA's driver ([`nvidia-drm`](glossary.md#kernel-module-nvidia-drm)) does, why the change is needed, and
  what VRAMShare is not.
- **Who it is for:** the curious. To set VRAMShare up, follow [the guide](guide.md) instead: it needs none of this.
- **How to use it:** read the first section for the idea, then any section you are curious about. Technical words
  link to the [glossary](glossary.md) where they first appear.

<a id="the-name"></a>
## What this is, and what it is not

**It is [memory sharing](glossary.md#memory-sharing-vramshare).** VRAMShare shares VRAM: one card's video memory,
reached by another card. [Vulkan](glossary.md#cuda-and-vulkan) on one card allocates video memory and exports it as a
[dma-buf](glossary.md#dma-buf), Linux's standard way to hand a buffer from one device to another. Vulkan on the other
card imports it. That card's [copy engine](glossary.md#copy-engine), the part of a GPU that copies memory without
running a program on it, then writes into the first card's memory over PCIe, or reads from it. The data makes no stop
in [system RAM](glossary.md#system-ram).

**It is not [CUDA P2P](glossary.md#p2p-peer-to-peer-peer-access)**, NVIDIA's own way for one card to reach another
card's memory. Nothing in VRAMShare turns CUDA P2P on:

- `nvidia-smi topo -p2p r` still says [`NS`](glossary.md#ok-gns-cns-tns-ns) (not supported) for the pair, and
  `cudaDeviceCanAccessPeer` still says 0.
- CUDA, [NCCL](glossary.md#nccl) (NVIDIA's library for moving data between cards), PyTorch and vLLM do not see the
  shared memory and keep going through system RAM. Only two kinds of program use it. The first are Vulkan programs
  written for it: VRAMShare's test program and the changed llama.cpp in
  [V6](volta-dmabuf.md#v6-llamacpp-tensor-parallel-with-an-all-reduce-through-shared-video-memory). The second are
  CUDA programs that talk through an [NCCL fork](glossary.md#nccl-fork) whose transport moves data with Vulkan's copy
  engines ([nccl.md](nccl.md)).
- It is not the GeForce P2P patch of the P2P guide either: different driver (NVIDIA's closed
  [580](glossary.md#driver-580-595-615)), different mechanism.

**Why the numbers sit next to CUDA P2P's.** Underneath, the transfer is the same kind: one GPU's DMA engine writing
into the other card's [memory window](glossary.md#bar1-the-memory-window) (BAR1) over PCIe. So the speeds are
comparable, and the tables compare them. That comparison is all it is.

**Why some names still say P2P.** Code and log names use the word because of that hardware path: the llama.cpp
variable `GGML_VK_ALLREDUCE_P2P`, its log lines, and the module option's description ("P2P through BAR1"). They are
quoted exactly as they are, so you can match them; the text around them says memory sharing.

## Why not the P2P guide's driver

In short: the P2P guide's driver cannot run a Tesla V100, and it would not be faster if it could.

The P2P guide's driver is built on NVIDIA's [open kernel modules](glossary.md#closed-driver-open-kernel-modules).
Those need the GSP (GPU System Processor), a processor on the card that came with the
[Turing generation](glossary.md#card-generations): the RTX 20 series and the GTX 16 series. NVIDIA's own README: the
open modules "can be used on any Turing or later GPU". A Tesla V100 (Volta generation) has none, and the open source
has no Volta chip table at all (`halmgrGetHalForGpu()` finds nothing, the probe prints "does not include the required
GPU System Processor").

The part of the driver that drives the hardware runs as closed firmware on the GSP; the open half calls it through
222 different remote procedure calls. Adding Volta would mean rewriting that firmware's work for Volta on the CPU.
NVIDIA never published the Volta power-management firmware, so such a port would likely stay at the card's start-up
clocks. NVIDIA's CUDA library also dropped Volta after branch 580. Not realistic.

Nor would it be faster. Measured on three RTX 3090s (Qwen3.8-27B Q8_0, llama.cpp with stock NCCL, 2026-11-27): driver
615 open, 615 closed with the GSP on and off, 580 closed with the GSP on and off are all within 0.5 % of each other
([tensor split](glossary.md#tensor-parallel-tensor-split-layer-split) 1,484-1,490 tokens/s on 2048-token prompts,
51.0-51.2 generating), with byte-identical answers. 580 with the GSP off is the situation a Tesla V100 is always in,
and it is as fast as the rest.

NVIDIA's closed 580 driver runs both cards, a Tesla V100 as well as the newer one. Its core is a binary, but two
parts of it are source: the interface layer of `nvidia.ko` and the whole of `nvidia-drm`. That is enough. For cards
that driver 615 supports (Turing and newer), the same option exists for 615, tested on an RTX 2060 + RTX 3060:
[dmabuf-615.md](dmabuf-615.md). Every driver version tested, in one table: [dmabuf-drivers.md](dmabuf-drivers.md).

## What the closed 580 driver does with the pair

What each path between the two cards does on the [stock](glossary.md#stock-driver-patched-driver) driver:

| Path | Stock 580 |
|---|---|
| `nvidia-smi topo -p2p r` / `w` | `NS` both |
| [Route 2](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/mixed-generations.md#route-2-io-memory-without-cuda-peer-access) (`p2p_iomem`: register the other GPU's memory window as I/O memory) | refused, `invalid argument`. The check sits in the binary core, with no switch |
| CUDA: export GPU memory as a dma-buf | not supported (`CU_DEVICE_ATTRIBUTE_DMA_BUF_SUPPORTED` is 0; the closed package's `nv-dmabuf.c` is a stub) |
| Vulkan: export video memory as a dma-buf | works (`VK_EXT_external_memory_dma_buf`) |
| Vulkan: import that dma-buf on the other NVIDIA GPU | fails: no common memory type. The [kernel log](glossary.md#kernel-log) shows `__nv_drm_gem_nvkms_prime_dup ... Failed to import NVKMS memory to GEM object` |

The last row is the whole problem, and it is in `nvidia-drm`:

- For a buffer from another NVIDIA GPU, `nvidia-drm` insists on an internal duplicate step (NVKMS `dupMemory()`)
  that fails across GPUs, and never tries Linux's standard dma-buf attach.
- Its standard path could not have served it either: it describes a buffer as a list of system-RAM pages, and video
  memory has none.

On the receiving side the closed core needs no change. `nvidia-drm` hands it the attached buffer as a list of device
addresses (`getSystemMemoryHandleFromSgt`), and its open interface code already takes a list without pages as it is:
`nv_register_sgt()` "Populate[s] phys addrs with DMA addrs from SGT", and `nv_dma_map_sgt()` "use[s] that directly".
The I/O-memory check that stops route 2 is not on this path. So the ability was already there, in NVIDIA's own
open-source code.

## The change: one opt-in option in nvidia-drm

`nvidia-drm` is NVIDIA's part of Linux's DRM (Direct Rendering Manager, not copy protection). Its buffers are DRM's
GEM objects.

One commit, [`9904ca0`](https://github.com/Cinderella-Man/open-gpu-kernel-modules/commit/9904ca03caa2d1e133715fd902e503961d000eaa), on top of NVIDIA's own `580.178.04` tag in a fork of NVIDIA's open driver
(branch `580-peer-vidmem-dmabuf`, pinned in this repository as `tools/open-gpu-kernel-modules-580`). It changes three
files of `nvidia-drm` (127 lines with the blank ones, 110 without) and adds the module option `peer_vidmem_dmabuf` (default off):

- **Export:** a video-memory buffer gets its own dma-buf handlers. Each importer gets a one-entry address list without
  pages, pointing at the buffer's place in this GPU's memory window (BAR1; NVKMS already maps it there for CPU
  access), mapped for the importing device with `dma_map_resource()`.
- **Import:** such a buffer from another GPU goes through the standard dma-buf attach instead of `dupMemory()`.

With the option off, the module behaves exactly like the stock one (checked: same refusal, same log line).

The technique is not new on Linux. AMD's `amdgpu` has exported video memory to peers this way since about 2020
(Christian König's dma-buf series, which the kernel names peer-to-peer), and the kernel has a `peer2peer` attach flag
for importers that can handle memory without pages. This change applies it to `nvidia-drm`. A cleaner version should
honour that flag, and hand the address list only to importers that set it.

<a id="what-changed-from-the-580-version"></a>
## The 615 version: what changed from the 580 version

The same three `nvidia-drm` files as the 580 version, ported to NVIDIA's 615.71.09:
[`9616483`](https://github.com/Cinderella-Man/open-gpu-kernel-modules/commit/9616483fb515ed5ec93c7499fdda9d5e882c747f)
on branch `615-peer-vidmem-dmabuf` of a fork of NVIDIA's open kernel modules, pinned in this repository as
`tools/open-gpu-kernel-modules-615`. The 580 change applies to 615 as it is; two things are different:

- **The driver calls happen when the buffer is exported.** On 615, `nvidia.ko` first tries to attach and map an
  imported dma-buf itself, while it holds its own API lock. A first port called back into the driver at that moment,
  as the 580 version does (to map the memory window, and to keep the card awake), and the driver refused the nested
  call: the kernel log showed `Assertion failed: !rmapiLockIsOwner()` and `Error (89) while trying to import dma_buf!`,
  and the import fell back to a second path, which worked. Now both happen when the buffer is exported, and the map
  step only asks the kernel for a DMA address: no assertions, no failed first attempt.
- **The card stays awake while its memory is shared.** 615 can put an idle GPU into a deep power state (GC6) and keeps
  it out of it while the CPU maps its memory. The port does the same for a buffer another GPU uses.

## Which version of the change each driver takes

The [branch table](dmabuf-drivers.md#the-branches) says which driver takes which version. The change adds 110 lines
(580) or 144 lines (615) to three `nvidia-drm` files, and the option is off by default. Why there are two versions:

The code the change touches barely moves from 580 to 620: the three `nvidia-drm` files and the path by which
`nvidia.ko` imports a dma-buf change little between branches, and not in the parts the change uses. Two differences
decide which version to use:

- **The GC6 guard.** From 595 on, the driver keeps a GPU out of its deep power state (GC6) while its video memory is
  mapped, and the 615 version takes that guard while another GPU uses a buffer. 580 and 590 have no such guard, so
  the 615 version does not build there; they take the 580 version.
- **When the change calls into the driver.** The 580 version maps a buffer's memory window when the importing GPU
  first maps it. On 615 that moment can fall inside the driver's own import, under its API lock, and the nested call
  was refused (lock assertions in the kernel log, then a working fallback). The 615 version does it when the buffer is
  exported. On 580, closed package and open modules alike, no test logged a lock assertion or a failed import.

## NVIDIA's ForceP2P key: the kernel says yes, CUDA still says no

In short: NVIDIA's own override key does not bring CUDA P2P to a Tesla V100 + RTX 3090, nor to a GTX 750 Ti +
RTX 3090. With reads allowed it froze the whole machine when the Tesla V100 was in it, in either slot. Do not try
that. The record follows.

NVIDIA's driver reads a documented registry key, [`ForceP2P`](glossary.md#forcep2p)
([pascal-and-volta.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/pascal-and-volta.md#forcep2p-overriding-the-chipset-check)).
In 580's source (`p2p_caps.c`) it is checked before the chipset, topology and same-architecture tests. Loaded with
`NVreg_RegistryDwords="ForceP2P=0x11"` on the Tesla V100 + RTX 3090 (read-only check, no data moved):

| | Stock 580 | `ForceP2P=0x11` |
|---|---|---|
| `nvidia-smi topo -p2p r` / `w` | `NS` / `NS` | **`OK` / `OK`** |
| `nvidia-smi topo -p2p a` (atomics) | `NS` | `NS` |
| `cudaDeviceCanAccessPeer` ([`tools/p2p_access.cu`](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/tools/p2p_access.cu)), both ways | NO | **NO** |

The kernel driver accepts the pair, CUDA does not: `libcuda` has its own architecture check, the one that also
stops the RTX 2060 + RTX 3060 ([mixed-generations.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/mixed-generations.md#why-cuda-says-no)). CUDA P2P for this
pair would also need that check patched (as route 1 there does, on driver 615), and a test that forced P2P between a
data-center card and a GeForce card actually moves data correctly. The memory sharing on this page needs neither.

Tried on 2026-11-26, the Tesla V100 in the PCIe 3.0 x4 [chipset slot](glossary.md#cpu-slot-cpu-lanes-chipset-slot)
(a slot wired through the board's chipset, not straight to the CPU):

- **Writes only** (`ForceP2P=0x10;RMPcieP2PType=1`): `nvidia-smi topo -p2p w` says `OK` both ways (reads `DR`, disabled
  as asked), but `cudaDeviceCanAccessPeer` stays NO, with the stock `libcuda` and with a copy patched at the same four
  checks as the P2P guide's 615 patch (580 keeps the compared field at another offset).
- **Reads allowed as well** (`ForceP2P=0x11;RMPcieP2PType=1`): the whole machine froze within about a second, while
  loading the driver or at the first CUDA call, before any data moved, and needed a power cycle (no
  [Xid](glossary.md#xid), the driver's numbered error line; the cards were fine after). The check in the table above,
  `0x11` without `RMPcieP2PType=1`, had loaded without trouble. Do not try this with a Tesla V100 in a chipset slot.

So CUDA P2P stays out for this layout. **The swapped layout froze too** (2026-11-27): with the Tesla V100 in the x16
CPU slot and the RTX 3090 in the chipset slot, `ForceP2P=0x11;RMPcieP2PType=1` froze the machine within seconds again,
while the driver was being loaded with the key (the files on disk stop at the start of that load). Do not try
reads-allowed `ForceP2P` with a Tesla V100 on such a board, in either slot.

Tried again on 2026-11-27 with a **GTX 750 Ti (Maxwell) in the same chipset slot** and the RTX 3090, the same keys and
the same patched `libcuda` copy:

- **Writes only** (`0x10`): as with the Tesla V100, the kernel driver says `OK`, `cudaDeviceCanAccessPeer` stays NO.
- **Reads allowed** (`0x11`, with and without `RMPcieP2PType=1`): **no freeze** with this card (the freeze above was the
  Tesla V100's), and with the patched `libcuda` **`cudaDeviceCanAccessPeer` says YES both ways**. But
  `cudaDeviceEnablePeerAccess` fails both ways with `mapping of buffer object failed`, also when only the 750 Ti maps
  the RTX 3090's memory (32 GiB window). The driver itself refuses the peer mapping between the two chips; stock
  `libcuda` keeps saying NO.

So there is no CUDA P2P between a GTX 750 Ti (Maxwell) and an RTX 3090 (Ampere) on 580 either; the memory sharing
works for that pair ([the results](results/copies.md#gtx-750-ti--rtx-3090-maxwell--ampere-no-v100)).

## Where the code lives

The code lives in three forks, pinned here as submodules:
[Cinderella-Man/open-gpu-kernel-modules](https://github.com/Cinderella-Man/open-gpu-kernel-modules), branches
`580-peer-vidmem-dmabuf` and `615-peer-vidmem-dmabuf` (the `nvidia-drm` option `peer_vidmem_dmabuf`), and
[Cinderella-Man/llama.cpp-vramshare](https://github.com/Cinderella-Man/llama.cpp-vramshare), branch `vk-allreduce-shared-vram` (llama.cpp
with `GGML_VK_ALLREDUCE_P2P=1`), and [Cinderella-Man/nccl-vramshare](https://github.com/Cinderella-Man/nccl-vramshare),
branch `2.32.7-vramshare` (NCCL 2.32.7 with the transport of [nccl.md](nccl.md)). Code, option and log names still say P2P
after the hardware path; the text says memory sharing.

## Credits

- **NVIDIA:** `nvidia-drm` and the interface layer of `nvidia.ko` ship as source, MIT-licensed; the interface code
  already handled imported address lists without pages.
- **Christian König and the amdgpu developers:** the dma-buf technique for sharing video memory between devices.
- **ggml-org/llama.cpp:** tensor parallelism, and the Vulkan [all-reduce](glossary.md#all-reduce) this builds on
  ([PR #25051](https://github.com/ggml-org/llama.cpp/pull/25051) by pwilkin, merged 2026-11-02, with a transport
  through system RAM).
- **TheBlueMatt:** the first direct GPU-to-GPU Vulkan all-reduce for llama.cpp, on Intel Xe, in a fork
  ([commit 5eb904a](https://github.com/TheBlueMatt/llama.cpp/commit/5eb904aaad6cc865bed2b30aad2559ef90558563),
  [issue #22648](https://github.com/ggml-org/llama.cpp/issues/22648)); not merged. It imported memory with Vulkan's
  external-memory fds across devices, which he later flagged against a Vulkan validity rule; this page's version imports
  through the dma-buf handle type, which Vulkan defines for sharing between devices.
- [volta-forever](https://github.com/nbald/volta-forever) (nbald) was checked: a user-space layer that runs CUDA 13
  programs on a Tesla V100 under driver 580. It does not share memory between GPUs.
- **The 615 version** owes the same two: Christian König and the amdgpu developers for the dma-buf technique, and
  NVIDIA for shipping `nvidia-drm` and the driver's kernel interface as source. The RTX 2060's 8 GB window in its
  tests comes from [noon-at-cgn/geforce-bar1-resize](https://github.com/noon-at-cgn/geforce-bar1-resize) (a fork of
  it is pinned in [machine-setup.md step 3](machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory)).
