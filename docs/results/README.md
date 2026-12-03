# Results

- **What you find here:** every number behind the README and the guides, with the machine, the driver and the date it
  was measured. Successes and failures both.
- **In short:** on cards CUDA cannot connect, programs that split one model across the cards ran faster with VRAMShare
  than through system RAM, with identical answers: GPT training 20-26 %, vLLM's prompts about 15 %. llama.cpp's
  prompts ran between 18 % slower and 45 % faster, depending on the cards and the slots they sit in. A single stream
  of generated text gains little or nothing.
- **Who it is for:** you own cards like the ones measured and want to know what to expect, or you want to check the
  number behind a claim.

## Where to look

| You want | Page |
|---|---|
| Your pair of cards: does it work, and how fast are copies between them | [copies.md](copies.md): copies between two cards, every pair and driver |
| llama.cpp, PyTorch, vLLM or training through the NCCL fork | [nccl.md](nccl.md): the NCCL fork (llama.cpp's CUDA backend, PyTorch, vLLM, training) |
| llama.cpp's Vulkan backend | [llama-vulkan.md](llama-vulkan.md): llama.cpp's Vulkan backend with the all-reduce through shared memory |
| Cards of many generations in one machine | [three-generations.md](three-generations.md): three, four and five GPU generations in one machine |
| One day on the test rig, in the order things happened | [test-rig-log.md](test-rig-log.md): what was run on the test rig on 2026-11-25, in order |
| To run the measurements yourself | [benchmarks/llama](../../benchmarks/llama/README.md) and [tools/nccl-bench](../../tools/nccl-bench/README.md): the scripts behind the numbers |
| A yes or no for your cards | [compatibility.md](../compatibility.md): every pair in one table |

## Test coverage

Tested on three machines, three driver versions and eight setups (seven pairs, and three RTX 3090s together), every
word of every copy checked: about 21 hours of tests, plus a four-hour stress of the NCCL fork on three RTX 3090s with
every answer identical to stock NCCL ([nccl.md](nccl.md#three-rtx-3090s-on-driver-615-a-four-hour-stress)). Every pair
since, and the ones not tested yet: [compatibility.md](../compatibility.md).

<a id="results"></a>
## Summary

### llama.cpp, one model across the cards

llama.cpp, [tensor parallel](../glossary.md#tensor-parallel-tensor-split-layer-split), with the
[all-reduce](../glossary.md#all-reduce) through shared video memory instead of system RAM:

| Cards, model | Results | Prompt | Generation |
|---|---|---|---|
| V100 (PCIe 3.0 x4 chipset slot) + RTX 3090 (PCIe 4.0 x16), Qwen3.8-27B Q8_0 | identical (perplexity equal on every chunk) | **+19 %** (413 vs 347 tokens/s) | +4 % (28.9 vs 27.8) |
| the same cards with the slots swapped: V100 (PCIe 3.0 x16) + RTX 3090 (PCIe 3.0 x4 chipset slot) | identical | **-18 %** (388 vs 474) | 0 % (30.2 vs 30.1) |
| three RTX 3090s (one at PCIe 4.0 x4 behind the chipset, two at PCIe 4.0 x8), Qwen3.8-27B Q8_0, driver 615 | identical (perplexity equal on every chunk) | **+45 %** (1213 vs 835) | the same (37.0 vs 37.2) |
| RTX 2060 (PCIe 3.0 x4 chipset slot) + RTX 3060 (PCIe 4.0 x16), Qwen3.8-27B UD-Q3_K_XL, drivers 580 / 595 / 615 | identical on each driver | -1.5 to -3.5 % | +0.7 to +1.1 % (19.3 vs 19.2) |

Prompts of 2048 tokens; the two routes alternated, same binary. **On the V100 + RTX 3090 the slot layout decides.** The
V100 is the slower card and sets the pace. With it on the narrow x4 link, the shared all-reduce saves it from reading
system RAM over that link; with it on x16, system RAM is the better route and stock llama.cpp is faster
([volta-dmabuf.md V6](../volta-dmabuf.md#v6-llamacpp-tensor-parallel-with-an-all-reduce-through-shared-video-memory)).
On three RTX 3090s the gain shrinks with longer prompts: +40 % at 8,000 tokens, a few percent from 32,000 to 262,000
(single runs), with the generated text identical at every length ([D5](copies.md#d5-three-rtx-3090s)).

On the RTX 2060 + RTX 3060 the shared all-reduce gives no meaningful gain; tensor parallel itself generates 42 % faster
than layer split there ([benchmarks/llama](../../benchmarks/llama/README.md)).

### llama.cpp: which backend, and what the NCCL fork adds

**llama.cpp's CUDA backend is faster than its Vulkan backend on this pair, and the fork speeds it up.** With V6's
llama.cpp commit built for CUDA 12.4 with NCCL 2.32.6, every transfer through system RAM because CUDA refuses peer
access between two architectures: 719-720 tokens/s on 2048-token prompts and 33.2 generating with NCCL, 647 / 34.7 with
its built-in all-reduce, against 412 / 28.9 for the Vulkan backend with memory sharing. The NCCL fork moves the CUDA
backend's large all-reduces through the shared memory: 932 tokens/s (+29 %), with no change to llama.cpp. llama.cpp's
own tensor-parallel changes in [llama.cpp-vramshare](https://github.com/Cinderella-Man/llama.cpp-vramshare) help more, with stock NCCL as well (974-984,
the P2P guide's [llama.cpp section](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus#more-speed-tensor-parallel-changes-in-a-llamacpp-copy-experimental)),
and the fork adds 5 % on top of them (1,017-1,028). Perplexity was identical in every comparison. On three RTX 3090s
the CUDA backend with NCCL was faster than Vulkan too ([D5](copies.md#d5-three-rtx-3090s)); the fork has not
run there yet.

Every llama.cpp route on the V100 + RTX 3090 in one table (rows 5 and 7 use the NCCL fork, rows 6-8 llama.cpp-vramshare's
changes; row 7 is the fastest on prompts, row 8 on generation):

![Tesla V100 + RTX 3090, Qwen3.8-27B Q8_0, llama.cpp tokens/s, 2048-token prompt / generation: 1 Vulkan through host RAM 347 / 27.9; 2 Vulkan + VRAMShare 412 / 28.9; 3 CUDA, llama.cpp's own all-reduce 647 / 34.7; 4 CUDA + NCCL through host RAM 720 / 33.2; 5 CUDA + the NCCL fork (VRAMShare transport) 932 / 33.1; 6 CUDA + NCCL + llama.cpp-vramshare's speed-ups, -ts 3/1, 974-984 / 33.8; 7 the same with the NCCL fork 1,017-1,028 / 33.7; 8 the speed-ups at -ts 3/2 925 / 37.3](../assets/llama-routes-v100-3090.png)

So for llama.cpp, use the CUDA backend built with NCCL, with the fork on pairs CUDA cannot connect; memory sharing also
speeds up the Vulkan backend and other Vulkan programs ([V6](../volta-dmabuf.md#v6-llamacpp-tensor-parallel-with-an-all-reduce-through-shared-video-memory)).

### NCCL, through the fork

**NCCL, through the fork** ([docs/nccl.md](../nccl.md)), on the same V100 (PCIe 3.0 x4 chipset slot) +
RTX 3090 (PCIe 4.0 x16), NCCL's `all_reduce_perf` with every result checked:

| NCCL all-reduce, two cards | 8 B | 2 MiB | 128 MiB |
|---|---|---|---|
| NCCL as shipped (through system RAM) | 13.6 µs | 1.75 GB/s | 1.82 GB/s |
| **the fork (through the shared memory)** | 13.0 µs | **2.18 GB/s** | **2.63 GB/s (+44 %)** |

The ceiling is the V100's x4 slot with both directions busy, about 2.8 GB/s. Small all-reduces take NCCL's own route
through system RAM either way.

### Copies between two cards

Copies of 1 GiB into the first card's memory / into the second card's, every word checked, against CUDA's
`cudaMemcpyPeer`, which goes through system RAM for every one of these pairs:

| Driver | Cards | Memory sharing | Both ways at once | 4-byte copy | Through system RAM |
|---|---|---|---|---|---|
| 580, closed | Tesla V100 (PCIe 3.0 x4 chipset slot) + RTX 3090 (PCIe 4.0 x16) | **2.96 / 3.26 GB/s** | **5.62 GB/s** | **2.4 / 3.1 µs** | 2.50 / 2.79 GB/s, 17.0 / 19.5 µs |
| 580, closed | Tesla V100 (PCIe 3.0 x4 chipset slot) + RTX 2060 (PCIe 3.0 x16) | **2.91 / 3.28 GB/s** | **5.62 GB/s** | **2.2 / 3.2 µs** | 2.27 / 2.51 GB/s, 19.9 / 21.5 µs |
| 580, closed | Tesla V100 (PCIe 3.0 x4 chipset slot) + GTX 1070 Ti (PCIe 3.0 x16) | **2.96 / 3.28 GB/s** | **5.63 GB/s** | **1.5 / 2.2 µs** | 2.82 / 3.22 GB/s, 18.4 / 20.4 µs |
| 580, closed | GTX 750 Ti (PCIe 3.0 x4 chipset slot) + RTX 3090 (PCIe 4.0 x16) | **2.95 / 3.28 GB/s** | **5.63 GB/s** | **2.4 / 1.9 µs** | 2.52 / 2.80 GB/s, 14.4 / 18.1 µs |
| 580 open, 595, 615 | RTX 2060 (PCIe 3.0 x4 chipset slot) + RTX 3060 (PCIe 4.0 x16) | **2.93-2.97 / 3.18-3.28 GB/s** | **5.61-5.64 GB/s** | **1.6-2.2 / 2.7-3.1 µs** | 2.47 / 2.78 GB/s, 13.5 / 17.8 µs |
| 615 open | RTX 3090 (PCIe 4.0 x4 chipset slot) + RTX 3090 (PCIe 4.0 x8) | **6.60 / 6.60 GB/s** | **12.84 GB/s** | **3.2 / 2.6 µs** | 4.11 / 4.02 GB/s, 18.8 / 15.5 µs |
| 580, closed | two Tesla P40 (PCIe 3.0 x16 each, on the two CPUs of a dual-socket X99) | 0.30 GB/s written, 0.95 GB/s read: **slower than system RAM** ([why](nccl.md#two-tesla-p40s-on-two-cpu-sockets-of-an-x99-server-works-slower-than-system-ram)) | not measured | 0.73-0.78 µs | 11.4 GB/s, 6.9-7.4 µs |

**The slot sets these speeds, not the method:** a PCIe 3.0 x4 link carries about 3.3 GB/s each way at most, and every
route between two cards, memory sharing, system RAM or CUDA P2P, is capped by the slower card's link. Both ways at once
is 5.6 GB/s for every pair on the first board: its PCIe 3.0 x4 chipset slot is the ceiling. Two V100s on another
board reach 1.67 / 1.63 GB/s in a PCIe 2.0 x4 slot, the same as CUDA P2P there. On a third board, the two RTX 3090s on
x8 CPU lanes copy at 13.1-13.2 GB/s ([D5](copies.md#d5-three-rtx-3090s)).

## Add your machine

These pages are the record of every machine VRAMShare ran on, and they only grow. A result from your cards belongs
here whether it worked or not: a failure tells the next owner of the same board what to expect.

**Send it** to [this repository's issues](https://github.com/Cinderella-Man/vramshare/issues), with:

- the output of `python3 tools/which-setup.py` (your cards, their slots and memory windows);
- the board, the driver version and the kernel;
- what you ran, and what came out: the last lines of `p2p_dmabuf` for each direction, and the speed of your program
  with and without VRAMShare if you measured it;
- anything in the kernel log (`sudo dmesg`) from the time of the run.

**Where it goes.** Each machine or pair becomes one report: a section in the page of its kind (copies, the NCCL fork,
llama.cpp's Vulkan backend), a row in that page's index, and a row in [compatibility.md](../compatibility.md). A
failure with a known cause also gets an entry in [troubleshooting](../troubleshooting.md), named by what shows on the
screen. Every report has the same parts, so that a reader finds the same things in the same place:

1. a heading with the cards, what is special about the machine, and the outcome;
2. **In short:** what it means for someone with the same cards or board;
3. the machine: each card with its slot, the board, the driver, who measured it and when;
4. **Result:** the numbers, each with what was checked;
5. **On the way:** what went wrong before it worked;
6. **Not tested:** what the report does not show.

Older reports stay as they were written. A change over time is a dated line in the [changelog](../../CHANGELOG.md).
