# Results: copies between two cards

- **What you find here:** one report for every set of cards VRAMShare's copy test ran on: the cards and their slots,
  the driver, the speeds, what went wrong on the way and what was not tested. Every word of every copy was checked.
- **In short:** every set below copies straight from card to card with 0 wrong words, at the speed of the slower
  card's [slot](../glossary.md#pcie-slot-lanes-x4-x8-x16). On three RTX 3090s that let llama.cpp's Vulkan backend
  read a 2048-token prompt 45 % faster, with generation unchanged. In copy speed, a Tesla V100 + RTX 3090 reach
  2.96 / 3.26 GB/s against 2.50 / 2.79 GB/s through [system RAM](../glossary.md#system-ram). The limits: the slot
  sets the top speed, not the method; a card whose [memory window](../glossary.md#bar1-the-memory-window) is 256 MB
  shares only buffers of up to 224 MiB; and two cards behind the same chipset cannot share with each other at all.
- **Who it is for:** you own cards like these and want to know what they would get, or you want to check the number
  behind a claim. To set up your own cards, follow [the guide](../guide.md). What a faster copy does for a model, in
  tokens per second, is in [llama-vulkan.md](llama-vulkan.md) and [nccl.md](nccl.md).

## The reports

One row per set of cards that was tested. A CPU slot is wired straight to the CPU. A
[chipset slot](../glossary.md#cpu-slot-cpu-lanes-chipset-slot) goes through the board's chipset and is narrower.
"Closed" and "open" are the two forms of NVIDIA's driver
([glossary](../glossary.md#closed-driver-open-kernel-modules)). If your cards are not here,
[compatibility.md](../compatibility.md) lists every pair, tested or not.

| Cards and their slots | Driver | Outcome | Report |
|---|---|---|---|
| Tesla V100 (chipset slot, PCIe 3.0 x4) + RTX 3090 (CPU slot, PCIe 4.0 x16) | 580.178.04, closed | works: as fast as CUDA P2P between two RTX 3090s in the same slots | [Tesla V100 + RTX 3090](#v5-results) |
| Two Tesla V100s (CPU slot, PCIe 3.0 x16, and chipset slot, PCIe 2.0 x4) | 580.178.04, closed | works: as fast as CUDA P2P, which this pair has | [Two Tesla V100s](#two-tesla-v100s-one-in-a-pcie-20-x4-chipset-slot-works) |
| Tesla V100 (chipset slot, PCIe 3.0 x4) + RTX 2060 (CPU slot, PCIe 3.0 x16) | 580.178.04, closed | works once the RTX 2060's memory window is enlarged; buffers of up to 224 MiB before that | [Tesla V100 + RTX 2060](#v100--rtx-2060-volta--turing) |
| Tesla V100 (chipset slot, PCIe 3.0 x4) + GTX 1070 Ti (CPU slot, PCIe 3.0 x16) | 580.178.04, closed | works with limits: the GTX 1070 Ti shares buffers of up to 224 MiB | [Tesla V100 + GTX 1070 Ti](#v100--gtx-1070-ti-volta--pascal) |
| GTX 750 Ti (chipset slot, PCIe 3.0 x4) + RTX 3090 (CPU slot, PCIe 4.0 x16) | 580.178.04, closed | works with limits: the GTX 750 Ti shares buffers of up to about 192-224 MiB, and it slows a model down | [GTX 750 Ti + RTX 3090](#gtx-750-ti--rtx-3090-maxwell--ampere-no-v100) |
| Tesla V100 (CPU slot) + RTX 3090 (chipset slot) + GTX 1650 SUPER (x1 riser on the chipset); then all three on a splitter in the CPU slot | 580.178.04, closed | works with limits: the two cards behind the chipset cannot share with each other; on the splitter every direction works | [Tesla V100 + GTX 1650 SUPER + RTX 3090](#v100--gtx-1650-super-volta--turing-tu116-three-cards-in-one-machine) |
| RTX 2060 (chipset slot, PCIe 3.0 x4) + RTX 3060 (CPU slot, PCIe 4.0 x16) | 615.71.09, open; 580.178.04 and 595.99.02, open, in [the table below](#every-driver-one-table) | works: 2.93 / 3.28 GB/s against 2.48 / 2.77 GB/s through system RAM | [RTX 2060 + RTX 3060](#rtx-2060--rtx-3060-on-driver-615) |
| Three RTX 3090s (one behind the chipset at PCIe 4.0 x4, two on CPU lanes at x8 each) | 615.71.09, open | works: 0 wrong words in every test; llama.cpp's Vulkan backend reads 2048-token prompts 45 % faster | [Three RTX 3090s](#d5-three-rtx-3090s) |
| The same three RTX 3090s with 256 MB windows | 615 | works: the setup steps run again from a fresh clone | [Three RTX 3090s, the steps run again](#the-steps-run-again-on-three-rtx-3090s) |

<a id="every-driver-one-table"></a>
## Every pair and driver in one table

Copies of 1 GiB into the first card's memory / into the second card's memory, every word checked.
"[Memory sharing](../glossary.md#memory-sharing-vramshare)" is VRAMShare's route: one card copies straight into the
other card's memory. "Through system RAM" is CUDA's own copy between two cards, `cudaMemcpyPeer`, which goes through
system RAM for every pair here. "Soak" is the whole test repeated: 20/20 means that 20 runs of 20 ended without a
wrong word.

| Driver | Cards (slots) | Copy, memory sharing | Both ways at once | 4-byte copy | Through system RAM | Soak |
|---|---|---|---|---|---|---|
| 580.178.04, closed | Tesla V100 (chipset, PCIe 3.0 x4) + RTX 3090 (CPU slot) | 2.96 / 3.26 GB/s | 5.62 GB/s | 2.39 / 3.11 µs | 2.50 / 2.79 GB/s, 17.0 / 19.5 µs | 20/20 |
| 580.178.04, closed | Tesla V100 (chipset) + RTX 2060 (CPU slot) | 2.91 / 3.28 GB/s | 5.62 GB/s | 2.15 / 3.18 µs | 2.27 / 2.51 GB/s, 19.9 / 21.5 µs | 20/20 |
| 580.178.04, closed | Tesla V100 (chipset) + GTX 1070 Ti (CPU slot) | 2.96 / 3.28 GB/s | 5.63 GB/s | 1.51 / 2.17 µs | 2.82 / 3.22 GB/s, 18.4 / 20.4 µs | 20/20 |
| 580.178.04, closed | two Tesla V100s (another board, PCIe 2.0 x4 chipset slot) | 1.67 / 1.63 GB/s | | | (CUDA P2P works here: 1.62 / 1.67 GB/s) | 20/20 |
| 580.178.04, open | RTX 2060 (chipset) + RTX 3060 (CPU slot) | 2.95 / 3.18 GB/s | 5.63 GB/s | 2.09 / 2.94 µs | 2.47 / 2.79 GB/s, 13.7 / 17.8 µs | 10/10 |
| 595.99.02, open | RTX 2060 (chipset) + RTX 3060 (CPU slot) | 2.97 / 3.28 GB/s | 5.64 GB/s | 2.19 / 3.05 µs | 2.47 / 2.78 GB/s, 13.6 / 17.5 µs | 10/10 |
| 615.71.09, open | RTX 2060 (chipset) + RTX 3060 (CPU slot) | 2.93 / 3.28 GB/s | 5.62 GB/s | 1.59 / 2.68 µs | 2.48 / 2.77 GB/s, 13.5 / 17.8 µs | 20/20 |

How to read it:

- **Every run:** the stock [`nvidia-drm`](../glossary.md#kernel-module-nvidia-drm), the part of NVIDIA's driver that
  VRAMShare changes, refuses the import (`no common memory type`). The changed one allows it, and the
  [kernel log](../glossary.md#kernel-log) has no line from the driver (apart from the expected refusal of a buffer
  larger than a card's window).
- **Both ways at once** is the same 5.6 GB/s for every pair on this board: its x4 chipset slot is the ceiling.
- **The 4-byte copy**, the time one small copy takes, varies between runs and buffer sizes (1.5-3.2 µs); through
  system RAM it takes 13.5-21.5 µs.
- **On the RTX 2060 + RTX 3060** one-way copies were timed with the receiving card kept busy
  ([why](../dmabuf-615.md#d3-test-each-card-writes-and-reads-the-others-memory)).
- **The memory window** limits what a card can share: a 256 MB window (GTX 1070 Ti; RTX 2060 before
  [machine-setup.md step 3](../machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory)) shares buffers up
  to 224 MiB.
- **Software:** Ubuntu 26.04.1, kernel 7.0.0-44, Ubuntu's driver packages (DKMS), `iommu=pt`, B550 board with a
  Ryzen 9 3900X; the two V100s on Ubuntu 24.04.5, kernel 7.0.0-43, ASUS TUF GAMING B450-PLUS II with a Ryzen 7 5700X.

The GTX 750 Ti + RTX 3090, the three-card set and the three RTX 3090s are not in this table. Their numbers are in
their reports below.

<a id="tesla-v100-pairs-on-driver-580"></a><a id="v5-results"></a>
## Tesla V100 + RTX 3090, the Tesla V100 in a chipset slot (works)

**In short:** a Tesla V100 and an RTX 3090 copy into each other at 2.96 / 3.26 GB/s, against 2.50 / 2.79 GB/s through
system RAM, which is the route CUDA takes for this pair. That is the speed of real
[CUDA P2P](../glossary.md#p2p-peer-to-peer-peer-access), NVIDIA's own direct route between two cards, on two RTX 3090s
in the same two slots. Reading the other card's memory is slower than writing into it. Other pages call this report
V5.

<a id="test-rigs"></a>
The machine is the right column: our test rig, 2026-11-24. The left column is the second machine, of
[the two Tesla V100s](#two-tesla-v100s-one-in-a-pcie-20-x4-chipset-slot-works).

| | Two V100s | V100 + RTX 3090 (the test rig) |
|---|---|---|
| Board, CPU | ASUS TUF GAMING B450-PLUS II, Ryzen 7 5700X | B550 board, Ryzen 9 3900X |
| GPU in the CPU slot | Tesla V100-PCIE-32GB, PCIe 3.0 x16 | RTX 3090 (GA102), PCIe 4.0 x16, 32 GB window (Resizable BAR) |
| GPU in the chipset slot | Tesla V100-PCIE-32GB, **PCIe 2.0 x4** | Tesla V100-PCIE-32GB, PCIe 3.0 x4 |
| Memory windows | 32 GB each, from the factory | 32 GB each |
| Software | Ubuntu 24.04.5, kernel 7.0.0-43, `nvidia-driver-580` 580.178.04 (Ubuntu's prebuilt modules), CUDA 12.9 | Ubuntu 26.04.1, kernel 7.0.0-44, `nvidia-driver-580` 580.178.04 (DKMS), Ubuntu's CUDA 12.4 |

Both run `iommu=pt`, the [IOMMU in passthrough mode](../glossary.md#iommu-passthrough-iommupt), which lets traffic
pass between two cards ([machine-setup.md step 2](../machine-setup.md#2-iommu-in-passthrough-mode)).
[Resizable BAR](../glossary.md#resizable-bar-above-4g-decoding) is the BIOS setting that gives a card a window as
large as its memory. A V100 PCIe has no fan: give it airflow straight through its fins. It takes an 8-pin CPU (EPS)
power plug, not a PCIe one.

<a id="tesla-v100--rtx-3090-against-cuda-p2p"></a>
**Result, against CUDA P2P:**

| | Through system RAM (CUDA today) | **Memory sharing** | Real CUDA P2P, RTX 3090 pair ([benchmarks.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/benchmarks.md)) |
|---|---|---|---|
| Copy one way, 3090 -> V100 / V100 -> 3090 | 2.50 / 2.79 GB/s | **2.96 / 3.26 GB/s** | 2.96 / 3.27 GB/s |
| Both ways at once (writes) | | **5.62 GB/s** | 5.52 GB/s |
| A small (4-byte) copy | 17.0 / 19.5 µs | **1.0-2.4 / 2.1-3.1 µs** | 1.06 / 1.90 µs |
| Byte-exact checks | | 20 runs x 1 GiB, 0 wrong words | |

Same two slots in all three columns, so the same PCIe ceiling: the V100's chipset slot (PCIe 3.0 x4).

**Result, each direction:** Tesla V100 + RTX 3090, 64 MiB, every word checked. The V100 sits in the B550 board's
chipset slot, **PCIe 3.0 x4** (about 3.3 GB/s each way at most), the RTX 3090 in a CPU slot (PCIe 4.0 x16): the x4
link sets every speed below, for any route between the two cards. Each row names the card whose memory is shared and
the card whose [copy engine](../glossary.md#copy-engine), the part of a card that copies memory, does the work.

| | Copies into the other card | Reads from it | 4-byte copy |
|---|---|---|---|
| V100's memory, 3090's copy engine | 2.96 GB/s | 1.14 GB/s | 1.04 µs |
| 3090's memory, V100's copy engine | 3.27 GB/s | 2.93 GB/s | 2.08 µs |
| Both ways at once (1 GiB, writes) | 2.76 + 2.86 = **5.62 GB/s** | | |

Soak, 20 runs at 1 GiB, one direction at a time: 20/20 `ALL OK`, 0 wrong words, nothing in the kernel log. Medians:
writes 2.96 / 3.26 GB/s, reads 1.14 / 1.38 GB/s, 4-byte copy 2.39 / 3.11 µs. Writes hold their speed at 1 GiB, reads of
the RTX 3090's memory drop (2.93 GB/s at 64 MiB): write across, do not read across.

**On the way:** a Tesla V100 in a chipset slot can freeze while another card reads its memory and a program starts or
stops on it
([troubleshooting](../troubleshooting.md#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory)).
Writes into it are not affected.

## Two Tesla V100s, one in a PCIe 2.0 x4 chipset slot (works)

**In short:** two Tesla V100s share memory and copy at 1.67 / 1.63 GB/s with every soak run byte-exact. CUDA P2P works
between these two cards without VRAMShare, and it is as fast: the board's PCIe 2.0 x4 chipset slot caps both.

| | |
|---|---|
| Cards | two Tesla V100-PCIE-32GB: one in the CPU slot (PCIe 3.0 x16), one in the chipset slot (PCIe 2.0 x4); 32 GB windows from the factory |
| Board | ASUS TUF GAMING B450-PLUS II, Ryzen 7 5700X |
| Software | Ubuntu 24.04.5, kernel 7.0.0-43, `nvidia-driver-580` 580.178.04 (Ubuntu's prebuilt modules), CUDA 12.9, `iommu=pt` |
| Who, when | a second machine of ours, 2026-11-24 |

**Result:** two V100s on the second machine: 1.67 / 1.63 GB/s writes, 0.91 / 1.12 GB/s reads, 20/20 soak runs
byte-exact. NVIDIA's native CUDA P2P between the same two V100s: 1.62 / 1.67 GB/s. Both are capped by that board's
PCIe 2.0 x4 chipset slot.

**On the way:** on this board too, the Tesla V100 in the chipset slot can freeze while the other card reads its memory
through memory sharing and a program starts or stops on it
([troubleshooting](../troubleshooting.md#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory)).

<a id="v100--rtx-2060-volta--turing"></a>
## Tesla V100 + RTX 2060, the RTX 2060's window enlarged to 8 GB (works)

**In short:** with the RTX 2060's memory window enlarged to 8 GB, the pair copies 1 GiB at 2.91 / 3.28 GB/s, against
2.27 / 2.51 GB/s through system RAM. With its stock 256 MB window the RTX 2060 shares only buffers of up to 224 MiB.

| | |
|---|---|
| Cards | Tesla V100 ([Volta](../glossary.md#card-generations)) still in the chipset slot (PCIe 3.0 x4); an RTX 2060 (Turing, TU104) in the CPU slot (PCIe 3.0 x16) |
| Board | the same test rig: B550 board, Ryzen 9 3900X |
| Software | the same driver and steps: NVIDIA's closed 580.178.04 |
| Who, when | our test rig, 2026-11-24 |

**Result:** with the window enlarged to 8 GB
([machine-setup.md step 3](../machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory): the boot-time
resize after the USB-C step), 1 GiB, every word checked:

| | Through system RAM (CUDA's `cudaMemcpyPeer`) | Memory sharing |
|---|---|---|
| Copy 2060 -> V100 | 2.27 GB/s | **2.91 GB/s** |
| Copy V100 -> 2060 | 2.51 GB/s | **3.28 GB/s** |
| Both ways at once (writes) | | **5.62 GB/s** (2.73 + 2.89) |
| A 4-byte copy, 2060 -> V100 / V100 -> 2060 | 19.9 / 21.5 µs | **2.15 / 3.19 µs** |
| Reads of the other card's memory | | 1.15 / 1.63 GB/s |

Soak, 20 runs at 1 GiB, one direction at a time: 20/20 `ALL OK`, 0 wrong words, nothing in the kernel log. Medians:
writes 2.91 / 3.28 GB/s, reads 1.15 / 1.61 GB/s, 4-byte copy 2.15 / 3.18 µs (the V100's memory / the RTX 2060's
memory). Both ways at once gives the same 5.62 GB/s as with the RTX 3090: the V100's chipset slot is the ceiling for
every pair.

**On the way:** with the RTX 2060's stock 256 MB window, the memory sharing works for buffers that fit in it: 64 MiB
both ways byte-exact (writes 2.92 / 3.28 GB/s, reads 1.17 / 2.87 GB/s, a 4-byte copy in 1.15 / 2.17 µs), and the
RTX 2060 shared up to 224 MiB. At 512 MiB its buffer no longer fits the window: `nvidia-drm` logs
`Failed to map NvKmsKapiMemory` and the import is refused (`no common memory type`). No crash, no wrong data.

<a id="v100--gtx-1070-ti-volta--pascal"></a>
## Tesla V100 + GTX 1070 Ti, a fixed 256 MB window (works with limits)

**In short:** the pair shares memory with 0 wrong words, but the GTX 1070 Ti can share only buffers of up to 224 MiB.
With this card, CUDA's copy through system RAM is almost as fast for big copies; what the memory sharing adds is the
small copy (9-12 times shorter) and the same 5.6 GB/s both ways as with the other two cards.

| | |
|---|---|
| Cards | Tesla V100 (Volta) still in the PCIe 3.0 x4 chipset slot; the RTX 2060 swapped for a GTX 1070 Ti (Pascal, GP104) in the CPU slot (PCIe 3.0 x16) |
| Board | the same test rig: B550 board, Ryzen 9 3900X |
| Software | the same steps and driver: NVIDIA's closed 580.178.04 |
| Who, when | our test rig, 2026-11-24 |

**Result:** the stock `nvidia-drm` refuses the import (`no common memory type`), the changed one allows it.

| | Through system RAM (CUDA's `cudaMemcpyPeer`) | Memory sharing |
|---|---|---|
| Copy 1070 Ti -> V100 (1 GiB) | 2.82 GB/s | **2.96 GB/s** |
| Copy V100 -> 1070 Ti (192 MiB) | 3.22 GB/s | **3.28 GB/s** |
| Both ways at once (writes, 192 MiB x 100 each, three rounds) | | **5.63 GB/s** (2.75 + 2.88) |
| A 4-byte copy, 1070 Ti -> V100 / V100 -> 1070 Ti | 18.4 / 20.4 µs | **1.51 / 2.17 µs** |
| Reads of the other card's memory | | 1.18 / 2.84 GB/s |

Soak, 20 runs, one direction at a time (1 GiB of the V100's memory, 192 MiB of the GTX 1070 Ti's): 20/20 `ALL OK`,
0 wrong words, nothing new in the kernel log. Medians: writes 2.96 / 3.28 GB/s, reads 1.18 / 2.83 GB/s, 4-byte copy
1.51 / 2.17 µs (the V100's memory / the GTX 1070 Ti's memory).

**On the way:** the GTX 1070 Ti's memory window stays at 256 MB (the P2P guide's resize step is for Turing cards), so
the buffers it shares stop at 224 MiB: at 256 and 512 MiB `nvidia-drm` logs `Failed to map NvKmsKapiMemory` and the
import is refused. No crash, no wrong data. The V100's own buffers have no such limit: the GTX 1070 Ti copies into
1 GiB of the V100's memory.

<a id="gtx-750-ti--rtx-3090-maxwell--ampere-no-v100"></a>
## GTX 750 Ti + RTX 3090, the oldest generation the driver runs (works with limits)

**In short:** a GTX 750 Ti shares memory with an RTX 3090, and a model split across both gives identical results. As
a llama.cpp partner a GTX 750 Ti only costs speed (Qwen3.8-27B with DFlash2: 98 tokens/s on the RTX 3090 alone, 22.5
split across both): this pair shows coverage, not a gain. The copies run at 2.95 / 3.28 GB/s, against
2.52 / 2.80 GB/s through system RAM, and the GTX 750 Ti shares only buffers of up to about 192-224 MiB.

| | |
|---|---|
| Cards | the V100 swapped for a **GTX 750 Ti** (GM107, Maxwell, 2 GB) in the same PCIe 3.0 x4 chipset slot; the RTX 3090 (Ampere) in the CPU slot (PCIe 4.0 x16) |
| Board | the same board as the reports above: B550 board, Ryzen 9 3900X |
| Software | the same driver, closed 580.178.04; Vulkan 1.4 on both cards |
| Who | our test rig |

**Result:** the steps are [volta-dmabuf.md](../volta-dmabuf.md)'s V1-V4, unchanged, with the GTX 750 Ti (2 GB) in the
PCIe 3.0 x4 chipset slot and the RTX 3090 in the PCIe 4.0 x16 CPU slot, on the closed 580.178.04. 580 is NVIDIA's last
branch for Maxwell, and only its closed package runs it. The stock `nvidia-drm` refuses the import
(`no common memory type`), the changed one allows it.

| | Through system RAM (CUDA's `cudaMemcpyPeer`) | Memory sharing |
|---|---|---|
| Copy RTX 3090 -> 750 Ti (192 MiB) | 2.52 GB/s | **2.95 GB/s** |
| Copy 750 Ti -> RTX 3090 (1 GiB) | 2.80 GB/s | **3.28 GB/s** |
| Both ways at once (writes, 192 MiB x 100 each, three rounds) | | **5.63 GB/s** (2.75 + 2.88) |
| A 4-byte copy, 3090 -> 750 Ti / 750 Ti -> 3090 | 14.4 / 18.1 µs | **2.39 / 1.94 µs** |
| Reads of the other card's memory | | 1.16 / 1.29 GB/s |

Soak, 20 runs, one direction at a time (192 MiB of the GTX 750 Ti's memory, 1 GiB of the RTX 3090's): 20/20 `ALL OK`,
0 wrong words, nothing new in the kernel log. Medians (in the table): writes 2.95 / 3.28 GB/s, reads 1.16 / 1.29 GB/s,
4-byte copy 2.39 / 1.94 µs (the GTX 750 Ti's memory / the RTX 3090's memory).

The same chipset slot gives the same speeds as with the V100: the slot is the ceiling, not the card. llama.cpp's Vulkan
backend, Qwen3-0.6B Q8_0 split across both cards with
[tensor parallel](../glossary.md#tensor-parallel-tensor-split-layer-split) (`-sm tensor`: every card works on every
layer), perplexity over 8 chunks: 20.3075 through the shared memory and 20.3075 through system RAM, identical chunk
for chunk. Perplexity is a score of the model's output on a text, so equal scores mean equal results.

CUDA programs can use it through the [NCCL fork](../glossary.md#nccl-fork), VRAMShare's own build of NVIDIA's library
for moving data between cards ([nccl.md](nccl.md#maxwell-a-gtx-750-ti-with-an-rtx-3090)); CUDA P2P for this pair does
not work, also with NVIDIA's [`ForceP2P`](../glossary.md#forcep2p) key
([how-it-works.md](../how-it-works.md#nvidias-forcep2p-key-the-kernel-says-yes-cuda-still-says-no)).

**On the way:** like the GTX 1070 Ti, the GTX 750 Ti has a fixed 256 MB window (no Resizable BAR on Maxwell), so it
shares buffers of up to about 192-224 MiB; the RTX 3090's own buffers have no such limit.

<a id="v100--gtx-1650-super-volta--turing-tu116-three-cards-in-one-machine"></a>
## Tesla V100 + GTX 1650 SUPER + RTX 3090, three cards in one machine (works with limits)

**In short:** the first GTX 1650 SUPER with VRAMShare works, at whatever its link carries: 0.21 GB/s on a USB-cable
riser. With two of the three cards behind the chipset, those two cannot share memory with each other, and the Tesla
V100 on the CPU's lanes works with each of them. With all three cards on a splitter in the CPU slot, all six
directions work at 3.30 GB/s.

| | |
|---|---|
| Cards | three generations at once (2026-11-27): the Tesla V100 in the CPU slot (PCIe 3.0 x16), an RTX 3090 in the chipset's x16-size slot (PCIe 3.0 x4), and a **GTX 1650 SUPER** (TU116, 4 GB, its window 256 MB at most) on a USB-cable [riser](../glossary.md#riser-oculink-bifurcation-splitter) in one of the chipset's x1 slots |
| Board | the same board as the reports above: B550 board, Ryzen 9 3900X |
| Software | the same driver, closed 580.178.04, in its default load (the GSP on for the two newer cards) |
| Who, when | our test rig, 2026-11-27 |

**Result:** the default driver load (the GSP on for the two newer cards), 64 MiB, every word checked:

| Direction | Copies into the other card | Reads from it |
|---|---|---|
| V100's memory, 1650 SUPER's copy engine | 0.21 GB/s | 0.19 GB/s |
| 1650 SUPER's memory, V100's copy engine | 0.21 GB/s | 0.20 GB/s |
| V100's memory, 3090's copy engine | 3.27 GB/s | 2.57 GB/s |
| 3090's memory, V100's copy engine | 2.96 GB/s | 1.12 GB/s |

All four directions at once for 60 seconds, 64 MiB blocks with random pauses: **0 wrong in 47.9 GB checked** (0.90 +
1.95 GB/s on the RTX 3090 pair, 0.17 + 0.20 GB/s on the GTX 1650 SUPER pair), nothing in the kernel log. The first
TU116 with VRAMShare: it works, at whatever its link carries.

**The same three cards on CPU lanes** (the board rebuilt the same day with a x16 -> 4 x x4 Gen 3 bifurcation splitter
in the CPU slot, the board's lane setting x4x4x4x4 and its speed Gen3): each card on its own CPU port at PCIe 3.0 x4.
**All six directions work, the RTX 3090 <-> GTX 1650 SUPER pair included: 3.30 GB/s writes and 3.28-3.31 GB/s reads
every way, 0 wrong; all six at once for 60 seconds, 196 GB checked, 0 wrong**, no link errors on the splitter's cables.

The NCCL fork on the V100 + GTX 1650 SUPER, one ring over all three, and llama.cpp across all three cards:
[nccl.md](nccl.md#three-generations-a-v100-a-gtx-1650-super-and-an-rtx-3090).

**On the way:** two things to know about the first setup, and one about the splitter.

- **The riser needs the link held at 2.5 GT/s**, or the card
  [falls off the bus](../glossary.md#falls-off-the-bus) (it stops answering until a reboot) when the driver starts it
  ([troubleshooting](../troubleshooting.md#a-card-on-a-pcie-x1-riser-falls-off-the-bus-xid-79-when-the-driver-starts-it)).
  At 2.5 GT/s x1 it carries about 0.25 GB/s each way, and that is the ceiling for everything above with this card.
- **The RTX 3090 and the GTX 1650 SUPER cannot share memory with each other**: both sit behind the chipset, which does
  not pass traffic between its own slots
  ([troubleshooting](../troubleshooting.md#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives)).
  The V100, on the CPU's lanes, works with each of them.
- **The splitter needs the board's lane setting and speed set as above.** With the defaults the board found no card
  behind the splitter at all: no picture, its VGA debug light on.

<a id="rtx-2060--rtx-3060-on-driver-615"></a>
## RTX 2060 + RTX 3060 on driver 615, the RTX 2060 in a chipset slot (works)

**In short:** an RTX 2060 and an RTX 3060 copy into each other at 2.93 / 3.28 GB/s, against 2.48 / 2.77 GB/s through
system RAM, on NVIDIA's [stock driver](../glossary.md#stock-driver-patched-driver), the driver as NVIDIA and Ubuntu
ship it. A copy into the RTX 2060 while that card is idle is slower, 1.08 GB/s: its link drops to `Gen1 x4`.

<a id="test-rig"></a>
The machine, our test rig, 2026-11-24:

| | |
|---|---|
| Board, CPU | B550 board, Ryzen 9 3900X |
| GPU in the CPU slot | RTX 3060, PCIe 4.0 x16, 16 GB window (Resizable BAR) |
| GPU in the chipset slot | RTX 2060, PCIe 3.0 x4, 8 GB window ([machine-setup.md step 3](../machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory)) |
| Software | Ubuntu 26.04.1, kernel 7.0.0-44, `nvidia-driver-615-open` 615.71.09 (Ubuntu's packages, DKMS), `iommu=pt`, Ubuntu's CUDA 12.4 for the baseline |

**Result:**

| RTX 2060 (chipset slot, PCIe 3.0 x4) + RTX 3060 (PCIe 4.0 x16), driver 615 | Through system RAM (CUDA's `cudaMemcpyPeer`) | **Memory sharing** |
|---|---|---|
| Copy 3060 -> 2060 / 2060 -> 3060 | 2.48 / 2.77 GB/s | **2.93 / 3.28 GB/s** |
| Both ways at once (writes) | | **5.62 GB/s** |
| A small (4-byte) copy, 3060 -> 2060 / 2060 -> 3060 | 13.5 / 17.8 µs | **1.59 / 2.68 µs** |
| Byte-exact checks | | 20 runs x 1 GiB, 0 wrong words |

The same speeds as
[route 2 of mixed-generations.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/mixed-generations.md)
(writes through the other card's memory window with the P2P guide's patched driver, 2.93 / 3.28 GB/s): the same PCIe
path, here on NVIDIA's stock driver.

<a id="copies-on-driver-615"></a>
Every measurement on driver 615, 1 GiB in each direction, every word checked:

| | Through system RAM (CUDA's `cudaMemcpyPeer`) | Memory sharing |
|---|---|---|
| Copy 3060 -> 2060, the 2060 kept busy | 2.48 GB/s | **2.93 GB/s** |
| Copy 3060 -> 2060, the 2060 idle (link `Gen1 x4`) | | 1.08 GB/s |
| Copy 2060 -> 3060 | 2.77 GB/s | **3.28 GB/s** |
| Both ways at once (writes, 1 GiB x 20 each, four rounds) | | **5.62 GB/s** (2.89 + 2.73) |
| A 4-byte copy, 3060 -> 2060 / 2060 -> 3060 | 13.5 / 17.8 µs | **1.59 / 2.68 µs** |
| Reads of the other card's memory, 3060 reads the 2060's / 2060 reads the 3060's | | 0.56 / 1.42 GB/s |

Soak, 20 runs at 1 GiB, writes and reads, 10 in each direction: 20/20 `ALL OK`, 0 wrong words, no line from the driver
in the kernel log. Both cards ran `keep_busy` through the soak, so its speeds are not comparable and not shown.

Both ways at once gives 5.62 GB/s, the same as every V100 pair on 580: the x4 chipset slot is the ceiling.

The same pair on drivers 580 and 595, open modules, is in [the table above](#every-driver-one-table). The same pair
with a model split across it is in [llama-vulkan.md](llama-vulkan.md#rtx-2060--rtx-3060-on-driver-615-d4).

<a id="d5-three-rtx-3090s"></a>
## Three RTX 3090s, one behind the chipset (works)

**In short:** three RTX 3090s share memory in all six directions, with 0 wrong words in every test. With one model
split across them in llama.cpp's Vulkan backend, 2048-token prompts went from 835 to 1,213 tokens per second (+45 %).
Generation stayed the same, and from about 32,000 prompt tokens on the gain is a few percent. For cards that CUDA
runs, like these, llama.cpp's CUDA backend built with NCCL is faster still: use that. Other pages call this report D5.

| | |
|---|---|
| Cards | three RTX 3090 24 GB: one card behind the chipset at PCIe 4.0 x4, two on CPU lanes at x8 each |
| Board | another board, an AMD X570 desktop board |
| Software | Ubuntu's driver 615.71.09 with the open modules, the 615 version of the change |
| Set for this test | each card's window 32 GiB (enlarged at runtime with [geforce-bar1-resize](../glossary.md#geforce-bar1-resize), `RMForceStaticBar1=0` per card) and the IOMMU in passthrough; the cards ran at a 250 W power cap |
| Who | another machine of ours |

**Result**, three RTX 3090 24 GB with one behind the chipset at PCIe 4.0 x4, on driver 615.71.09 with the 615 version
of the change: every exported buffer is imported by both other cards, every card writes into both others at once, and
llama.cpp's [all-reduce](../glossary.md#all-reduce), the exchange of partial results after every layer, runs over
three devices.

| Test | Result |
|---|---|
| Copies, 1 GiB, every word checked | 6.60 GB/s for each pair with the card behind the chipset (its x4 link), 13.1-13.2 GB/s between the two x8 cards; 4-byte copy 2.6-3.2 µs. Through system RAM (CUDA, stock driver): 4.0-4.1 GB/s, 15.5-18.8 µs |
| All six directions at once | 10 minutes (7 TB checked), then an hour with the copy engine (42.6 TB) and 15 minutes of shader writes (6.8 TB): 0 wrong words |
| llama.cpp, Qwen3.8-27B Q8_0, `-sm tensor -ts 1,1,1` | perplexity identical chunk for chunk; 20 greedy answers through llama-server identical token by token, also after 15 minutes of serving under load |
| Speed, `llama-bench`, routes alternated, same binary | 2048-token prompts 835 -> 1,213 tokens/s (**+45 %**), 512: +47 %; generation the same (37.2 -> 37.0). Layer split, same binary: prompts faster still (1,483) but generation at half the speed (18.5) |
| Reads while programs start and stop on the card being read (the case that freezes a V100 in a chipset slot, [troubleshooting](../troubleshooting.md#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory)) | 386 runs, with the card behind the chipset and with one on CPU lanes as the card being read: none failed |

Long context, llama-server `-c 262144 -np 1`, one request per length with exactly that many prompt tokens, then 200
tokens generated; tokens per second, one run per length and route:

| Prompt tokens | Prompt, system RAM | Prompt, shared | Generation, system RAM | Generation, shared |
|---|---|---|---|---|
| 8,192 | 800 | 1,120 | 37.9 | 37.3 |
| 32,768 | 478 | 524 | 38.0 | 38.5 |
| 65,536 | 458 | 467 | 34.9 | 36.4 |
| 131,072 | 432 | 518 | 31.9 | 34.0 |
| 261,888 | 397 | 410 | 29.0 | 29.5 |

The 200 generated tokens were identical on both routes at every length. The cards' clocks varied between runs under the
power cap, so each figure carries about ±10 %. The gain is large at short prompts and shrinks to a few percent from
about 32,000 tokens on: the all-reduce per step stays the same size while the attention work grows with the context.

**Against CUDA on the same cards.** For cards that CUDA runs, use llama.cpp's CUDA backend built with
[NCCL](../glossary.md#nccl), NVIDIA's library for moving data between cards
([nccl.md step 2](../nccl.md#2-build-llamacpp-with-nccl) builds it); memory sharing is for pairs CUDA cannot join and
for Vulkan programs. Card to card, memory sharing copies exactly as fast as CUDA P2P with the P2P guide's patched
driver: 6.60 GB/s through the chipset's x4 link, 13.1-13.2 GB/s between the x8 cards, for both. In llama.cpp the two
cannot be compared one to one (memory sharing works only in the Vulkan backend, CUDA P2P only in the CUDA backend),
but llama.cpp's **CUDA backend built with NCCL** was faster on these cards than the Vulkan backend with memory
sharing, even without P2P: 1,366 tokens/s on 2048-token prompts and 51.2 generating on the stock driver (through
system RAM), 1,695 / 54.7 with the patched driver, against 1,213 / 37.0 here
([the P2P guide's three-cards.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/three-cards.md#llamacpp-build-it-with-nccl)).
Whole stacks compared on different days, not copy paths.

**On the way:** one `llama-bench` run in 41 aborted at exit with a heap corruption, not reproduced in 38 more tries
(with and without AddressSanitizer); after a two-hour benchmark (copies, shader writes, perplexity and serving),
unloading the changed module left one card's display engine hung until a reboot (the two earlier unloads were clean).
Neither is explained.

**Not tested:** anything beyond the limits of this test: about four and a half hours with the module loaded, one
board, one model, the machine's runtime state above (not its boot state with 256 MB windows). The copy test in that
boot state is the next report.

<a id="the-steps-run-again-on-three-rtx-3090s"></a>
## Three RTX 3090s with 256 MB windows, the setup steps run again (works)

**In short:** the setup steps of [dmabuf-615.md](../dmabuf-615.md), followed as written from a fresh clone, work on
three RTX 3090s with their 256 MB windows: the test ends `ALL OK` in all four directions tried, with 0 wrong words.

| | |
|---|---|
| Cards | three RTX 3090s, one card behind the chipset, 256 MB windows |
| Board | AMD X570 |
| Software | driver 615, already installed |
| Who, when | another machine of ours, 2026-11-28 |

**Result:** [D0 to D3](../dmabuf-615.md) were run again as written on 2026-11-28, from a fresh clone, with the cards'
256 MB windows: D0's checks (615 was already installed), D1 in 27 s, D2 `Y`, and D3 `ALL OK` in all four directions
tried, 0 wrong words, 6.60 GB/s through the chipset's x4 link and 13.2 GB/s between the two cards on CPU lanes.
