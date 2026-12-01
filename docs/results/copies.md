# Results: copies between two cards

VRAMShare's copy test on every pair and driver, every word checked.

## Every driver, one table

Copies into the first card's memory / into the second card's memory, 1 GiB, every word checked. "Through system memory"
is CUDA's own `cudaMemcpyPeer`, which goes through host RAM for every pair here.

| Driver | Cards (slots) | Copy, memory sharing | Both ways at once | 4-byte copy | Through system memory | Soak |
|---|---|---|---|---|---|---|
| 580.178.04, closed | Tesla V100 (chipset, PCIe 3.0 x4) + RTX 3090 (CPU slot) | 2.96 / 3.26 GB/s | 5.62 GB/s | 2.39 / 3.11 µs | 2.50 / 2.79 GB/s, 17.0 / 19.5 µs | 20/20 |
| 580.178.04, closed | Tesla V100 (chipset) + RTX 2060 (CPU slot) | 2.91 / 3.28 GB/s | 5.62 GB/s | 2.15 / 3.18 µs | 2.27 / 2.51 GB/s, 19.9 / 21.5 µs | 20/20 |
| 580.178.04, closed | Tesla V100 (chipset) + GTX 1070 Ti (CPU slot) | 2.96 / 3.28 GB/s | 5.63 GB/s | 1.51 / 2.17 µs | 2.82 / 3.22 GB/s, 18.4 / 20.4 µs | 20/20 |
| 580.178.04, closed | two Tesla V100s (another board, PCIe 2.0 x4 chipset slot) | 1.67 / 1.63 GB/s | | | (CUDA P2P works here: 1.62 / 1.67 GB/s) | 20/20 |
| 580.178.04, open | RTX 2060 (chipset) + RTX 3060 (CPU slot) | 2.95 / 3.18 GB/s | 5.63 GB/s | 2.09 / 2.94 µs | 2.47 / 2.79 GB/s, 13.7 / 17.8 µs | 10/10 |
| 595.99.02, open | RTX 2060 (chipset) + RTX 3060 (CPU slot) | 2.97 / 3.28 GB/s | 5.64 GB/s | 2.19 / 3.05 µs | 2.47 / 2.78 GB/s, 13.6 / 17.5 µs | 10/10 |
| 615.71.09, open | RTX 2060 (chipset) + RTX 3060 (CPU slot) | 2.93 / 3.28 GB/s | 5.62 GB/s | 1.59 / 2.68 µs | 2.48 / 2.77 GB/s, 13.5 / 17.8 µs | 20/20 |

Every run: the stock `nvidia-drm` refuses the import (`no common memory type`), the changed one allows it, and the
kernel log has no line from the driver (apart from the expected refusal of a buffer larger than a card's window). Both ways at once is the same 5.6 GB/s for every pair on this board: its x4
chipset slot is the ceiling. The 4-byte copy varies between runs and buffer sizes (1.5-3.2 µs); through system memory
it takes 13.5-21.5 µs. On the RTX 2060 + RTX 3060 one-way copies were timed with the receiving card kept busy
([why](../dmabuf-615.md#d3-test-each-card-writes-and-reads-the-others-memory)). The memory window limits what a card can
share: a 256 MB window (GTX 1070 Ti; RTX 2060 before [machine-setup.md step 3](../machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory)) shares buffers up to 224 MiB.

Software: Ubuntu 26.04.1, kernel 7.0.0-44, Ubuntu's driver packages (DKMS), `iommu=pt`, B550 board with a Ryzen 9
3900X; the two V100s on Ubuntu 24.04.5, kernel 7.0.0-43, ASUS TUF GAMING B450-PLUS II with a Ryzen 7 5700X.

## Tesla V100 pairs on driver 580

### Test rigs

| | Two V100s | V100 + RTX 3090 (the test rig) |
|---|---|---|
| Board, CPU | ASUS TUF GAMING B450-PLUS II, Ryzen 7 5700X | B550 board, Ryzen 9 3900X |
| GPU in the CPU slot | Tesla V100-PCIE-32GB, PCIe 3.0 x16 | RTX 3090 (GA102), PCIe 4.0 x16, 32 GB window (Resizable BAR) |
| GPU in the chipset slot | Tesla V100-PCIE-32GB, **PCIe 2.0 x4** | Tesla V100-PCIE-32GB, PCIe 3.0 x4 |
| Memory windows | 32 GB each, from the factory | 32 GB each |
| Software | Ubuntu 24.04.5, kernel 7.0.0-43, `nvidia-driver-580` 580.178.04 (Ubuntu's prebuilt modules), CUDA 12.9 | Ubuntu 26.04.1, kernel 7.0.0-44, `nvidia-driver-580` 580.178.04 (DKMS), Ubuntu's CUDA 12.4 |

Both run `iommu=pt` ([machine-setup.md step 2](../machine-setup.md#2-iommu-in-passthrough-mode)). A V100 PCIe has no fan: give
it airflow straight through its fins. It takes an 8-pin CPU (EPS) power plug, not a PCIe one.

### Tesla V100 + RTX 3090, against CUDA P2P

| | Through host RAM (CUDA today) | **dma-buf route** | Real CUDA P2P, RTX 3090 pair ([benchmarks.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/benchmarks.md)) |
|---|---|---|---|
| Copy one way, 3090 -> V100 / V100 -> 3090 | 2.50 / 2.79 GB/s | **2.96 / 3.26 GB/s** | 2.96 / 3.27 GB/s |
| Both ways at once (writes) | | **5.62 GB/s** | 5.52 GB/s |
| A small (4-byte) copy | 17.0 / 19.5 µs | **1.0-2.4 / 2.1-3.1 µs** | 1.06 / 1.90 µs |
| Byte-exact checks | | 20 runs x 1 GiB, 0 wrong words | |

Same two slots in all three columns, so the same PCIe ceiling: the V100's chipset slot (PCIe 3.0 x4).

### V5. Results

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

#### V100 + RTX 2060 (Volta + Turing)

Same test rig, the V100 still in the chipset slot (PCIe 3.0 x4), an RTX 2060 (TU104) in the CPU slot (PCIe 3.0 x16);
same driver and steps.

**With the 2060's stock 256 MB window**, the memory sharing works for buffers that fit in it: 64 MiB both ways byte-exact
(writes 2.92 / 3.28 GB/s, reads 1.17 / 2.87 GB/s, a 4-byte copy in 1.15 / 2.17 µs), and the 2060 shared up to 224 MiB.
At 512 MiB its buffer no longer fits the window: `nvidia-drm` logs `Failed to map NvKmsKapiMemory` and the import is
refused (`no common memory type`). No crash, no wrong data.

**With the window enlarged to 8 GB** ([machine-setup.md step 3](../machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory): the boot-time resize after the USB-C step), 1 GiB,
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

#### V100 + GTX 1070 Ti (Volta + Pascal)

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

#### GTX 750 Ti + RTX 3090 (Maxwell + Ampere), no V100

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
for this pair does not work, also with NVIDIA's `ForceP2P` key ([below](../how-it-works.md#nvidias-forcep2p-key-the-kernel-says-yes-cuda-still-says-no)).
As a llama.cpp partner a 750 Ti only costs speed (Qwen3.8-27B with DFlash2: 98 tokens/s on the RTX 3090 alone, 22.5
split across both): this pair shows coverage, not a gain.

#### V100 + GTX 1650 SUPER (Volta + Turing TU116), three cards in one machine

The same board and driver, three generations at once (2026-11-27): the V100 in the CPU slot (PCIe 3.0 x16), an RTX 3090
in the chipset's x16-size slot (PCIe 3.0 x4), and a **GTX 1650 SUPER** (TU116, 4 GB, its window 256 MB at most) on a
USB-cable riser in one of the chipset's x1 slots. Two things to know about that setup first:

- **The riser needs the link held at 2.5 GT/s**, or the card falls off the bus when the driver starts it
  ([troubleshooting](../troubleshooting.md#a-card-on-a-pcie-x1-riser-falls-off-the-bus-xid-79-when-the-driver-starts-it)).
  At 2.5 GT/s x1 it carries about 0.25 GB/s each way, and that is the ceiling for everything below with this card.
- **The RTX 3090 and the GTX 1650 SUPER cannot share memory with each other**: both sit behind the chipset, which does
  not pass traffic between its own slots
  ([troubleshooting](../troubleshooting.md#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives)). The V100,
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
VRAMShare: it works, at whatever its link carries.

**The same three cards on CPU lanes** (the board rebuilt the same day with a x16 -> 4 x x4 Gen 3 bifurcation splitter
in the CPU slot, the board's lane setting x4x4x4x4 and its speed Gen3; with the defaults the board found no card behind
the splitter at all: no picture, its VGA debug light on): each card on its own CPU port at PCIe 3.0 x4. **All six
directions work, the RTX 3090 <-> GTX 1650 SUPER pair included: 3.30 GB/s writes and 3.28-3.31 GB/s reads every way,
0 wrong; all six at once for 60 seconds, 196 GB checked, 0 wrong**, no link errors on the splitter's cables.

The NCCL fork on the V100 + GTX 1650 SUPER, one ring over all three, and llama.cpp across all three cards:
[nccl.md](nccl.md#three-generations-a-v100-a-gtx-1650-super-and-an-rtx-3090).

## RTX 2060 + RTX 3060 on driver 615

| RTX 2060 (chipset slot, PCIe 3.0 x4) + RTX 3060 (PCIe 4.0 x16), driver 615 | Through system memory (CUDA's `cudaMemcpyPeer`) | **Memory sharing** |
|---|---|---|
| Copy 3060 -> 2060 / 2060 -> 3060 | 2.48 / 2.77 GB/s | **2.93 / 3.28 GB/s** |
| Both ways at once (writes) | | **5.62 GB/s** |
| A small (4-byte) copy, 3060 -> 2060 / 2060 -> 3060 | 13.5 / 17.8 µs | **1.59 / 2.68 µs** |
| Byte-exact checks | | 20 runs x 1 GiB, 0 wrong words |

The same speeds as [route 2 of mixed-generations.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/mixed-generations.md) (writes through the other card's memory
window with the P2P guide's patched driver, 2.93 / 3.28 GB/s): the same PCIe path, here on NVIDIA's stock driver.

### Test rig

| | |
|---|---|
| Board, CPU | B550 board, Ryzen 9 3900X |
| GPU in the CPU slot | RTX 3060, PCIe 4.0 x16, 16 GB window (Resizable BAR) |
| GPU in the chipset slot | RTX 2060, PCIe 3.0 x4, 8 GB window ([machine-setup.md step 3](../machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory)) |
| Software | Ubuntu 26.04.1, kernel 7.0.0-44, `nvidia-driver-615-open` 615.71.09 (Ubuntu's packages, DKMS), `iommu=pt`, Ubuntu's CUDA 12.4 for the baseline |

### Copies on driver 615

1 GiB in each direction, every word checked:

| | Through system memory (CUDA's `cudaMemcpyPeer`) | Memory sharing |
|---|---|---|
| Copy 3060 -> 2060, the 2060 kept busy | 2.48 GB/s | **2.93 GB/s** |
| Copy 3060 -> 2060, the 2060 idle (link `Gen1 x4`) | | 1.08 GB/s |
| Copy 2060 -> 3060 | 2.77 GB/s | **3.28 GB/s** |
| Both ways at once (writes, 1 GiB x 20 each, four rounds) | | **5.62 GB/s** (2.89 + 2.73) |
| A 4-byte copy, 3060 -> 2060 / 2060 -> 3060 | 13.5 / 17.8 µs | **1.59 / 2.68 µs** |
| Reads of the other card's memory, 3060 reads the 2060's / 2060 reads the 3060's | | 0.56 / 1.42 GB/s |

Soak, 20 runs at 1 GiB, writes and reads, 10 in each direction: 20/20 `ALL OK`, 0 wrong words, no line from the driver in
the kernel log. Both cards ran `keep_busy` through the soak, so its speeds are not comparable and not shown.

Both ways at once gives 5.62 GB/s, the same as every V100 pair on 580: the x4 chipset slot is the ceiling.

### The steps run again on three RTX 3090s

[D0 to D3](../dmabuf-615.md) were run again as written on 2026-11-28, from a fresh clone, on three RTX 3090s on another machine (AMD X570, one card behind the chipset, 256 MB windows): D0's checks (615 was already installed), D1 in 27 s, D2 `Y`, and D3 `ALL OK` in all four directions tried, 0 wrong words, 6.60 GB/s through the chipset's x4 link and 13.2 GB/s between the two cards on CPU lanes.

## D5. Three RTX 3090s

Three RTX 3090 24 GB on another board (an AMD X570 desktop board: one card behind the chipset at PCIe 4.0 x4, two on
CPU lanes at x8 each), Ubuntu's driver 615.71.09 with the open modules, the 615 version of the change. Each card's
window was 32 GiB (enlarged at runtime with geforce-bar1-resize, `RMForceStaticBar1=0` per card) and the IOMMU in
passthrough, both set for this test; the cards ran at a 250 W power cap. Every exported buffer is imported by both other
cards, every card writes into both others at once, and llama.cpp's all-reduce runs over three devices.

| Test | Result |
|---|---|
| Copies, 1 GiB, every word checked | 6.60 GB/s for each pair with the card behind the chipset (its x4 link), 13.1-13.2 GB/s between the two x8 cards; 4-byte copy 2.6-3.2 µs. Through host RAM (CUDA, stock driver): 4.0-4.1 GB/s, 15.5-18.8 µs |
| All six directions at once | 10 minutes (7 TB checked), then an hour with the copy engine (42.6 TB) and 15 minutes of shader writes (6.8 TB): 0 wrong words |
| llama.cpp, Qwen3.8-27B Q8_0, `-sm tensor -ts 1,1,1` | perplexity identical chunk for chunk; 20 greedy answers through llama-server identical token by token, also after 15 minutes of serving under load |
| Speed, `llama-bench`, routes alternated, same binary | 2048-token prompts 835 -> 1,213 tokens/s (**+45 %**), 512: +47 %; generation the same (37.2 -> 37.0). Layer split, same binary: prompts faster still (1,483) but generation at half the speed (18.5) |
| Reads while programs start and stop on the card being read (the case that freezes a V100 in a chipset slot, [troubleshooting](../troubleshooting.md#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory)) | 386 runs, with the card behind the chipset and with one on CPU lanes as the card being read: none failed |

Long context, llama-server `-c 262144 -np 1`, one request per length with exactly that many prompt tokens, then 200
tokens generated; tokens per second, one run per length and route:

| Prompt tokens | Prompt, host RAM | Prompt, shared | Generation, host RAM | Generation, shared |
|---|---|---|---|---|
| 8,192 | 800 | 1,120 | 37.9 | 37.3 |
| 32,768 | 478 | 524 | 38.0 | 38.5 |
| 65,536 | 458 | 467 | 34.9 | 36.4 |
| 131,072 | 432 | 518 | 31.9 | 34.0 |
| 261,888 | 397 | 410 | 29.0 | 29.5 |

The 200 generated tokens were identical on both routes at every length. The cards' clocks varied between runs under the
power cap, so each figure carries about ±10 %. The gain is large at short prompts and shrinks to a few percent from
about 32,000 tokens on: the all-reduce per step stays the same size while the attention work grows with the context.

**Against CUDA on the same cards.** Card to card, memory sharing copies exactly as fast as CUDA P2P with the P2P
guide's patched driver: 6.60 GB/s through the chipset's x4 link, 13.1-13.2 GB/s between the x8 cards, for both. In
llama.cpp the two cannot be compared one to one (memory sharing works only in the Vulkan backend, CUDA P2P only in the
CUDA backend), but llama.cpp's **CUDA backend built with NCCL** was faster on these cards than the Vulkan backend with
memory sharing, even without P2P: 1,366 tokens/s on 2048-token prompts and 51.2 generating on the stock driver
(through host memory), 1,695 / 54.7 with the patched driver, against 1,213 / 37.0 here
([the P2P guide's three-cards.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/three-cards.md#llamacpp-build-it-with-nccl)).
Whole stacks compared on different days, not copy paths. For cards that CUDA runs, use the CUDA backend built with
NCCL ([nccl.md step 2](../nccl.md#2-build-llamacpp-with-nccl) builds it); memory sharing is for pairs CUDA cannot join and for Vulkan programs.

Problems: one `llama-bench` run in 41 aborted at exit with a heap corruption, not reproduced in 38 more tries (with and
without AddressSanitizer); after a two-hour benchmark (copies, shader writes, perplexity and serving), unloading the changed module left one card's display engine hung
until a reboot (the two earlier unloads were clean). Neither is explained. Limits of this test: about four and a half
hours with the module loaded, one board, one model, the machine's runtime state above (not its boot state with 256 MB
windows).
