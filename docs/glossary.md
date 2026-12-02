# The words used here, in plain language

**What you get:** every technical word of these pages explained in a sentence or two, with what it means for you.
**Who it is for:** anyone who knows their cards' names and not much more. You do not need to read this first: the
pages link here where a word first appears.

The same page is in both repositories:
[VRAMShare](https://github.com/Cinderella-Man/vramshare) and
[the P2P guide](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus).

## Your cards

### Card generations

NVIDIA names each generation of GPU chips after a scientist. The generation decides which driver runs the card and
which cards CUDA will pair.

| Generation | Cards | Compute capability |
|---|---|---|
| Maxwell | GTX 750 Ti, GTX 900 series | 5.0, 5.2 |
| Pascal | GTX 10 series, the P106 and P104 mining cards, Tesla P40 | 6.0, 6.1 |
| Volta | Tesla V100 | 7.0 |
| Turing | RTX 20 series, GTX 16 series | 7.5 |
| Ampere | RTX 30 series | 8.0, 8.6 |
| Ada | RTX 40 series | 8.9 |
| Hopper | H100 | 9.0 |
| Blackwell | RTX 50 series | 10.0, 12.0 |

The **compute capability** is the number CUDA uses for a generation. Build commands ask for it, written `sm_86` or
`86` for 8.6.

### VRAM, video memory

The memory on the card itself. The model's weights sit there.

### System RAM

The computer's main memory, on the motherboard. Older pages and NVIDIA's own texts also say host RAM or host memory:
the same thing.

### The detour through system RAM

When two cards cannot reach each other directly, every piece of data one card sends to the other goes card, system
RAM, other card. That is two trips over the slots instead of one, and the CPU has to help. Both projects exist to
remove this detour.

## What the two projects do

### P2P, peer-to-peer, peer access

One card reads or writes the other card's memory directly over the PCIe slots, with no detour through system RAM.
**CUDA P2P** is NVIDIA's own form of it, which every CUDA program can use without a change. NVIDIA's stock driver
switches it off for GeForce cards. [The P2P guide](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus)
switches it on.

### Memory sharing, VRAMShare

A second way to remove the detour, for cards CUDA will not pair: cards of different generations, or a Tesla V100 or
older card beside a newer one. One card's video memory is handed to the other card, which then copies into it
directly. CUDA itself still sees no peer access, so programs reach it through Vulkan or through VRAMShare's NCCL
fork. [VRAMShare](https://github.com/Cinderella-Man/vramshare) sets it up.

### Offered and verified

**Offered** means the driver says a pair of cards can use P2P (`OK` in `nvidia-smi topo -p2p r`). **Verified** means
the data was checked after it crossed. The two are not the same: several machines offered P2P and lost every copy
without an error.

### Integrity test

A test that copies data between the cards in both directions and at many sizes, and compares every byte. Only this
verifies a pair.

### Soak

The same test repeated many times in a row, to catch a fault that shows up only now and then. "Soak 20/20" means
twenty runs, each ending without a wrong word.

### Perplexity

A number that says how well a model predicts a given text. Here it is used as a check, not as a score: when two
routes give the same perplexity on every chunk of the text, the model computed the same thing on both.

## How programs use more than one card

### CUDA and Vulkan

Two ways a program talks to an NVIDIA card. Almost all AI software uses **CUDA** (PyTorch, vLLM, llama.cpp's CUDA
backend). **Vulkan** is the graphics and compute interface that llama.cpp's Vulkan backend uses.

### NCCL

NVIDIA's library for moving data between cards, said "nickel". PyTorch and vLLM use it, and llama.cpp can be built
with it. NCCL picks the route by itself: P2P where CUDA offers it, system RAM otherwise. Its log line tells you which:
`via P2P`, `via SHM` (system RAM) or, with VRAMShare's fork, `via VRAM`.

### NCCL fork

VRAMShare's own build of NCCL, with one more route: VRAMShare's shared memory. It replaces the file `libnccl.so.2`,
and programs need no change.

### All-reduce

The exchange that happens when one model runs split across cards: each card computes its part of a layer, then the
cards add their parts up so that each has the full result. It happens after every layer, which is why the route
between the cards matters. All-gather, reduce-scatter and broadcast are its relatives. NCCL calls all of them
collectives.

<a id="vllms-own-all-reduce-custom-all-reduce"></a>
vLLM has an all-reduce of its own, its **custom all-reduce**: a kernel in which both cards read each other's memory
directly. vLLM uses it whenever CUDA offers P2P between the cards, and NCCL otherwise. `--disable-custom-all-reduce`
turns it off.

### Tensor parallel, tensor split, layer split

Two ways to put one model on several cards.

- **Layer split**: each card holds some of the layers and they work one after the other. The cards exchange little,
  so a faster route between them gains nothing.
- **Tensor parallel** (llama.cpp: `-sm tensor`; vLLM: `--tensor-parallel-size`): every card works on every layer at
  once and they exchange results after each one. Faster, and the route between the cards decides how much.

### Prompt processing and generation

A model first reads your prompt (also called prefill), then writes its answer token by token (also called decode).
Reading a long prompt moves large pieces of data between the cards, and that is where a direct route gains most.
Writing the answer moves many small pieces, and gains less.

### One process for all cards, or one process per card

llama.cpp runs as one program that drives every card. PyTorch training and vLLM start one process per card. Some
settings differ between the two.

## Slots and boards

### PCIe slot, lanes, x4, x8, x16

The slot a card sits in. Its width (x1, x4, x8, x16) and its PCIe generation (2.0, 3.0, 4.0) set how fast data can
leave or enter the card. **Every route between two cards is capped by the slower card's link**, whatever the method.
Speeds measured in these two repositories, one way:

| Link | About |
|---|---|
| x1 riser at PCIe 1.0 speed | 0.2 GB/s |
| PCIe 2.0 x4 | 1.7 GB/s |
| PCIe 3.0 x4 | 3.3 GB/s |
| PCIe 4.0 x4 | 6.6 GB/s |
| PCIe 3.0 x16 | 10.3 GB/s |
| PCIe 4.0 x8 | 13.1 GB/s |
| PCIe 4.0 x16 | 26.4 GB/s |

### CPU slot, CPU lanes, chipset slot

A slot is wired either straight to the CPU or to the motherboard's chipset, a second chip that shares one narrow
link to the CPU among several devices. On a consumer board the first long slot is usually a CPU slot and the lower
ones chipset slots. It matters twice: a chipset slot is slower, and **two cards behind the same chipset cannot reach
each other at all**.

### Root port, host bridge, socket

Where a slot enters the CPU. Two CPU slots on one CPU work. Two cards on two CPU sockets of a server are a special
case: P2P between them was slower than the detour through system RAM.

### `PHB`, `SYS`, `NODE`, `PIX`, `NV2`

What `nvidia-smi topo -m` prints for the path between two cards. `PIX` and `PXB`: through PCIe switches only. `PHB`:
through the CPU's host bridge, the usual case on one CPU. `NODE` and `SYS`: across host bridges or CPU sockets.
`NV2`: an NVLink bridge with two links.

### `OK`, `GNS`, `CNS`, `TNS`, `NS`

What `nvidia-smi topo -p2p r` prints for a pair of cards. `OK`: P2P offered. `GNS`: GPU not supported, what the stock
driver says for GeForce cards. `CNS`: chipset not supported. `TNS`: topology not supported, as between two CPU
sockets. `NS`: not supported.

### Riser, OCuLink, bifurcation, splitter

Ways to connect more cards than the board has long slots: a cable to a short slot (riser), a cable from an M.2 or
OCuLink port, or one x16 slot divided into several narrower ones by the BIOS (bifurcation) with a splitter card.
All of them work as slots; each has the width and speed of what it plugs into.

## Settings in the BIOS and at boot

### BAR1, the memory window

The window through which the rest of the machine sees a card's video memory. A card can share only what fits in its
window. An RTX 3090 with Resizable BAR on shows all of its memory. Many cards start with 256 MB, and a Turing or
RTX 30 card left at 256 MB needs the window enlarged first. Pascal and Maxwell cards keep a fixed 256 MB window.

### Resizable BAR, Above 4G Decoding

Two BIOS settings. **Above 4G Decoding** lets the board place large windows at all. **Resizable BAR** (also Re-Size
BAR Support) lets a card ask for a window as large as its memory. Some boards and some cards do not have it.

### geforce-bar1-resize

A small tool that enlarges a card's memory window at every boot, for cards and boards without Resizable BAR.

### Static and dynamic BAR1

Two ways the driver uses the window. **Static**: all of the card's memory is mapped into it for good. **Dynamic**:
the driver maps pieces as programs ask for them. The patched driver needs dynamic BAR1 for P2P, and programs that map
a lot of video memory need it too. The option is `RMForceStaticBar1=0`.

### IOMMU, passthrough, `iommu=pt`

A part of the CPU that checks which device may touch which memory. In its default mode on Ubuntu it blocks or
silently drops traffic between two cards. **Passthrough mode**, the kernel option `iommu=pt`, lets that traffic
pass. AMD boards call it AMD-Vi, Intel boards VT-d. `IO_PAGE_FAULT` (AMD) and `DMAR` (Intel) lines in the kernel
log are the IOMMU blocking something.

### Secure Boot, MOK

**Secure Boot** makes the kernel refuse modules that are not signed with a known key. A module you build yourself
is not, so Secure Boot is switched off, or the module is signed with your own key (a MOK, machine owner key).

## The driver

### Driver 580, 595, 615

Versions of NVIDIA's Linux driver. Your oldest card decides: Tesla V100, Pascal and Maxwell cards run only on 580.
Turing and newer cards run on 615, Ubuntu 26.04's package.

### Closed driver, open kernel modules

NVIDIA ships the kernel part of its driver in two forms. The **open kernel modules** come as source code and run
Turing and newer cards. The **closed** driver runs the older cards too. One small part, `nvidia-drm`, comes as source
in both.

### Stock driver, patched driver

**Stock**: the driver as NVIDIA and Ubuntu ship it. **Patched**: the open kernel modules built from changed source,
which the P2P guide uses. VRAMShare keeps the stock driver and replaces only `nvidia-drm`.

### Kernel module, `nvidia-drm`

A kernel module is a piece of the driver that the Linux kernel loads. NVIDIA's driver has several. `nvidia-drm` is
the one that connects the driver to the Linux display system, and the one VRAMShare changes.

### Trial load, boot install

A **trial load** puts the changed module in place by hand, until the next reboot. Nothing is installed, and a reboot
brings the stock driver back. A **boot install** makes the change load at every boot and rebuilds it after kernel
and driver updates.

### The shim, the patched copy of `libcuda`

CUDA refuses peer access between two different chips even when the driver offers it. The P2P guide has two
workarounds: for two different Turing chips, a small library loaded before the program (the shim); for two
generations, a copy of NVIDIA's `libcuda` with four bytes changed. Both are loaded per program. The installed driver
files stay as they are.

### volta-forever

A project by nbald that runs software built for newer CUDA versions on a Tesla V100, which CUDA 13 no longer
supports. vLLM on a V100 needs it.

## When something goes wrong

### Kernel log

The messages of the Linux kernel and of the drivers. Read it with `sudo dmesg`. Most problems here show up in it and
nowhere else.

### Xid

A numbered error line that NVIDIA's driver writes to the kernel log. `Xid 79`: the card fell off the bus and is gone
until a reboot. `Xid 62`: the card stopped answering.

### AER

The kernel's reports of errors on a PCIe link. None after a test is a good sign.

### Falls off the bus

The card stops answering on its slot. `nvidia-smi` no longer lists it, and only a reboot brings it back.

### GSP firmware

Newer NVIDIA cards run part of the driver on a small processor of their own, the GSP. A kernel-log line about a GSP
timeout means that processor stopped answering the driver.

## For the curious

### dma-buf

The Linux kernel's way to hand a piece of memory from one device driver to another. VRAMShare hands one card's
video memory to the other card as a dma-buf.

### Copy engine

The part of a GPU that copies memory without running a program on it. VRAMShare's large copies use it.

### Read mode, write mode, direct mode, the two lanes

Settings of VRAMShare's NCCL fork: whether a card fetches data from the other or pushes its own, and whether small
and large pieces take different routes. The fork picks sensible values. They are explained where you set them, in
VRAMShare's [NCCL page](https://github.com/Cinderella-Man/vramshare/blob/main/docs/nccl.md).

### `ForceP2P`

A key of NVIDIA's driver that overrides its own refusal to offer P2P on a board. It makes the driver say yes. It
does not make the board carry the traffic.
