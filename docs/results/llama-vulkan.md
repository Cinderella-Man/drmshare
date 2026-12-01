# Results: llama.cpp's Vulkan backend with memory sharing

- **What you find here:** one model split across two cards in llama.cpp's
  [Vulkan](../glossary.md#cuda-and-vulkan) backend, measured twice on each set of cards: with the cards exchanging
  their results through [system RAM](../glossary.md#system-ram), as llama.cpp does it, and through shared
  [video memory](../glossary.md#vram-video-memory). Tokens per second, and a check that both give the same results.
- **In short:** the results are identical on every set, and the gain depends on the cards and their slots. On a Tesla
  V100 + RTX 3090 with the Tesla V100 in the narrow slot, a 27B model reads prompts 18 % faster and generates 3.5 %
  faster. With the slots swapped it reads prompts 18 % slower. On an RTX 2060 + RTX 3060 the speed is the same within
  1-4 %. The main limit: on the Tesla V100 + RTX 3090, llama.cpp's CUDA backend built with NCCL is faster than both
  Vulkan routes.
- **Who it is for:** you run llama.cpp's Vulkan backend across two cards, or you want to check the number behind a
  claim. For llama.cpp's CUDA backend, PyTorch and vLLM, read [nccl.md](nccl.md).

How the model is split: llama.cpp's [tensor parallel](../glossary.md#tensor-parallel-tensor-split-layer-split)
(`-sm tensor`) puts a share of every layer on each card. After each layer the cards add up their partial results, an
[all-reduce](../glossary.md#all-reduce). Every report compares that all-reduce through shared video memory
(`GGML_VK_ALLREDUCE_P2P=1`) against system RAM. Layer split is the other way to split a model: each card holds whole
layers. In the tables, "upstream" is llama.cpp as published, with the all-reduce through system RAM, and "patched
build, variable unset" is the changed llama.cpp without that variable. Perplexity is a score of the model's output on
a text: the same number means the same results.

## The reports

| Cards and their slots | Driver | Outcome | Report |
|---|---|---|---|
| Tesla V100 (x4 chipset slot) + RTX 3090 (x16 slot) | 580, closed | works: prompts +18 %, generation +3.5 % on a 27B model; the CUDA backend built with NCCL is faster | [Tesla V100 + RTX 3090](#tesla-v100--rtx-3090-v6) |
| Tesla V100 (x16 slot) + RTX 3090 (x4 chipset slot): the slots swapped | 580, closed | works, but slower: prompts -18 %, generation the same | [the slots swapped](#tesla-v100--rtx-3090-with-the-slots-swapped-slower-with-memory-sharing-works) |
| RTX 2060 (chipset slot, PCIe 3.0 x4) + RTX 3060 (CPU slot, PCIe 4.0 x16) | 580.178.04, 595.99.02 and 615.71.09, open | works, no gain: the same speed within 1-4 % | [RTX 2060 + RTX 3060](#rtx-2060--rtx-3060-on-driver-615-d4) |

<a id="tesla-v100--rtx-3090-v6"></a>
## Tesla V100 + RTX 3090, the Tesla V100 in the x4 chipset slot (works)

**In short:** with Qwen3.8-27B split across a Tesla V100 and an RTX 3090, the all-reduce through shared video memory
reads prompts 18 % faster and generates 3.5 % faster than through system RAM, with the same results. Two limits.
llama.cpp's CUDA backend built with NCCL reads prompts 74 % faster and generates 15 % faster than the Vulkan backend
with memory sharing, so use that for llama.cpp on this pair. And the gain belongs to this slot layout:
[with the slots swapped](#tesla-v100--rtx-3090-with-the-slots-swapped-slower-with-memory-sharing-works) it is a loss.
Other pages call this report V6.

| | |
|---|---|
| Cards | Tesla V100 in the x4 [chipset slot](../glossary.md#cpu-slot-cpu-lanes-chipset-slot), RTX 3090 in the x16 slot |
| Board | the B550 board of [copies.md](copies.md#test-rigs) |
| Software | NVIDIA's closed driver 580; llama.cpp's Vulkan backend with the change of [volta-dmabuf.md V6](../volta-dmabuf.md#v6-llamacpp-tensor-parallel-with-an-all-reduce-through-shared-video-memory) |
| Who, when | our test rig; the comparison with the CUDA backend on 2026-11-26 |

**Result, correctness:** Qwen3-0.6B Q8_0, perplexity over 16 chunks of 512 tokens of the P2P guide's own text:

| | Perplexity |
|---|---|
| layer split | 18.3425 +/- 0.95615 (different arithmetic) |
| tensor-parallel, upstream all-reduce | **18.3614 +/- 0.95733** |
| tensor-parallel, patched build, variable unset | **18.3614 +/- 0.95733** |
| tensor-parallel, all-reduce through shared video memory | **18.3614 +/- 0.95733** |

**Result, speed on a small model:** `llama-bench`, 5 repetitions, tokens per second:

| Qwen3-0.6B Q8_0 | Prompt, 512 | Prompt, 2048 | Generation, 128 |
|---|---|---|---|
| layer split | 12216 | 12547 | 318 |
| tensor-parallel, upstream all-reduce | 4115 | 3787 | 168 |
| tensor-parallel, all-reduce through shared video memory | 5048 (**+23 %**) | 4562 (**+20 %**) | 175 (**+4 %**) |

The all-reduce through shared video memory makes tensor-parallel 20-23 % faster on prompts. On a model this small,
splitting by layer is still faster than either: each layer is so little work that exchanging results after every layer
dominates.

**Result, speed on a 27B model:** **Qwen3.8-27B Q8_0**
([unsloth/Qwen3.8-27B-GGUF](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/blob/main/Qwen3.8-27B-Q8_0.gguf),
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

**Result, against llama.cpp's CUDA backend:** for llama.cpp on this pair, use the CUDA backend built with
[NCCL](../glossary.md#nccl), NVIDIA's library for moving data between cards; memory sharing speeds up the Vulkan
backend and other Vulkan programs. The CUDA backend with NCCL reads prompts 74 % faster and generates 15 % faster than
the Vulkan backend with memory sharing, with no memory sharing and no P2P at all. [nccl.md](nccl.md) has the CUDA
backend on this pair with VRAMShare's NCCL fork.

How it was measured: the same cards in the first layout (V100 in the x4 chipset slot), the same day as the slot
comparison below (2026-11-26), the same model and command, two rounds with the routes alternated; the CUDA routes
from the same llama.cpp commit built with CUDA 12.4 (CUDA 13 has no sm_70) and NCCL 2.32.6 for sm_70 + sm_86.
sm_70 and sm_86 are CUDA's names for the generations of the Tesla V100 and the RTX 3090. CUDA refuses
[peer access](../glossary.md#p2p-peer-to-peer-peer-access), one card reaching straight into the other's memory,
between two architectures, so every CUDA route goes through system RAM. Tokens per second:

| Route | Prompts, 512 | Prompts, 2048 | Generation, 128 |
|---|---|---|---|
| Vulkan, all-reduce through system RAM | 347 | 347 | 27.9 |
| Vulkan, all-reduce through shared video memory | 412 | 412 | 28.9 |
| CUDA, generic copies through system RAM (`GGML_CUDA_ALLREDUCE=none`) | 419 | 420 | 33.1 |
| CUDA, built-in all-reduce through pinned system RAM | 668 | 647 | **34.7** |
| **CUDA with NCCL** (NCCL's shared memory in system RAM) | **739** | **719** | 33.2 |

Perplexity over 8 chunks: 5.9896 on both Vulkan routes, 5.993-5.996 on the CUDA routes, all within the ±0.33 error bar
but not identical to each other.

**Not tested:** why the CUDA routes differ (llama.cpp's NCCL path reduces some tensors in bf16) is still to be checked.

## Tesla V100 + RTX 3090 with the slots swapped, slower with memory sharing (works)

**In short:** the slot layout decides the gain. With the Tesla V100 in the x16 slot and the RTX 3090 in the x4 chipset
slot, the all-reduce through shared video memory reads prompts 18 % slower than stock llama.cpp and generates at the
same speed. On this board the fastest setup is the V100 on x16 with the all-reduce through system RAM.

| | |
|---|---|
| Cards | Tesla V100 in x16, RTX 3090 in the x4 chipset slot; compared with the layout of the report above |
| Board | the same board |
| Software | the same binary in both layouts, the routes alternated |
| Who, when | our test rig, 2026-11-26 |

**Result:** the runs of the report above had the V100 in the x4 chipset slot and the RTX 3090 in the x16 slot.
Measured again on 2026-11-26 in both layouts, same binary, same day, routes alternated (`-p 512,2048 -n 128 -r 3`,
tokens per second at 2048 / 128):

| Layout | System RAM | Shared video memory |
|---|---|---|
| V100 in the x4 chipset slot, RTX 3090 in x16 (as above) | 347 / 27.8 | **413 / 28.9** (+19 % / +4 %) |
| V100 in x16, RTX 3090 in the x4 chipset slot | **474 / 30.1** | 388 / 30.2 (-18 % / 0 %) |

The V100 is the slower card and sets the pace. On the x4 link, reading the other card's partial results from system
RAM costs it most, and the shared all-reduce avoids those reads. On x16 they are cheap, while its write into the
RTX 3090 then has to cross the RTX 3090's x4 link, so stock llama.cpp is faster.

<a id="rtx-2060--rtx-3060-on-driver-615-d4"></a>
## RTX 2060 + RTX 3060 on drivers 580, 595 and 615, no faster with memory sharing (works)

**In short:** the results are identical and the speed is the same within 1-4 %: on this pair the shared all-reduce
does not make the model faster, unlike on a Tesla V100 + RTX 3090 (+18 % on prompts). The answer is the same on every
driver. Tensor parallel itself generates 40 % faster than layer split. Other pages call this report D4.

| | |
|---|---|
| Cards | RTX 2060 6 GB in the chipset slot (PCIe 3.0 x4), RTX 3060 12 GB in the CPU slot (PCIe 4.0 x16) |
| Board | the B550 board of the test rig; the full setup is in [benchmarks/llama](../../benchmarks/llama/README.md#test-setup) |
| Software | drivers 580.178.04, 595.99.02 and 615.71.09, all with the open modules; llama.cpp's Vulkan backend |
| Who, when | our test rig, 2026-11-25 |

**Result on driver 615:** `-ts 1/2` gives the 6 GB card a third of every layer. Qwen3.8-27B UD-Q3_K_XL (12.2 GiB) on
driver 615, tokens per second ([benchmarks/llama](../../benchmarks/llama/README.md) has 580 and 595 too, and how to
run it):

| | Prompt, 2048 | Generation, 128 | Perplexity |
|---|---|---|---|
| Layer split | 618 | 13.5 | |
| Tensor parallel, all-reduce through system RAM | 483 | 18.9 | 6.1305 |
| Tensor parallel, all-reduce through shared video memory | 466 | 19.0 | 6.1305 |

<a id="llamacpp-on-each-driver"></a>
**Result on each driver:** Qwen3.8-27B (UD-Q3_K_XL, 12.2 GiB) split across the RTX 2060 + RTX 3060 with llama.cpp's
tensor parallel, the all-reduce through system RAM vs through shared video memory, 2026-11-25
([benchmarks/llama](../../benchmarks/llama/README.md)). Tokens per second, mean of two rounds:

| Driver | Generation, system RAM / shared | Prompt 2048, system RAM / shared | Perplexity (both the same) | Driver lines in the log |
|---|---|---|---|---|
| 580.178.04, open | 19.16 / 19.37 (+1.1 %) | 475 / 467 (-1.5 %) | 6.1281 | 0 |
| 595.99.02, open | 19.19 / 19.32 (+0.7 %) | 474 / 461 (-2.8 %) | 6.1309 | 0 |
| 615.71.09, open | 18.88 / 19.01 (+0.7 %) | 483 / 466 (-3.5 %) | 6.1305 | 0 |

The same answer on every driver: identical results, no meaningful speedup on this pair. Layer split generates 13.5
tokens/s on all three.

**On the way:**

- On 615 `llama-bench` sometimes crashes at exit, inside NVIDIA's Vulkan driver
  ([benchmarks/llama](../../benchmarks/llama/README.md#llama-bench-crashes-at-exit-on-driver-615)).
- All three need `RMForceStaticBar1=0` for the RTX 3060, or the [kernel log](../glossary.md#kernel-log) fills with
  driver lines while the model loads
  ([troubleshooting](../troubleshooting.md#vulkan-the-kernel-log-fills-with-dmaallocmapping_gm107-cant-alloc-va-space)).
  The option turns off [static BAR1](../glossary.md#static-and-dynamic-bar1), the driver keeping all of a card's
  memory mapped for good.
- **On 595 the per-card form of that key (`NVreg_RegistryDwordsPerDevice`, as in
  [troubleshooting](../troubleshooting.md#vulkan-the-kernel-log-fills-with-dmaallocmapping_gm107-cant-alloc-va-space))
  never reaches the last card the driver sets up**: 595 looks each card up in its device list before adding it there.
  580 and 615 apply it to every card. On 595 give the key to all cards
  (`NVreg_RegistryDwords="RMForceStaticBar1=0"`). The 595 numbers above ran with 595's `nvidia.ko` rebuilt with 615's
  version of that lookup (three files of `kernel-open`:
  [`patches/595-per-device-registry-keys.diff`](../../patches/595-per-device-registry-keys.diff)); the same run
  without it, static BAR1 still on for the RTX 3060, gave the same speeds.

**Not tested:** why the gain does not show on this pair
([benchmarks/llama](../../benchmarks/llama/README.md#short-answer)).
