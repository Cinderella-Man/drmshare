# Results: llama.cpp's Vulkan backend with memory sharing

llama.cpp's tensor parallel (`-sm tensor`) with the all-reduce through shared video memory (`GGML_VK_ALLREDUCE_P2P=1`) against host RAM.

## Tesla V100 + RTX 3090 (V6)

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

## RTX 2060 + RTX 3060 on driver 615 (D4)

`-ts 1/2` gives the 6 GB card a third of every layer. Qwen3.8-27B UD-Q3_K_XL (12.2 GiB) on driver 615, tokens per
second ([benchmarks/llama](../../benchmarks/llama/README.md) has 580 and 595 too, and how to run it):

| | Prompt, 2048 | Generation, 128 | Perplexity |
|---|---|---|---|
| Layer split | 618 | 13.5 | |
| Tensor parallel, all-reduce through host RAM | 483 | 18.9 | 6.1305 |
| Tensor parallel, all-reduce through shared video memory | 466 | 19.0 | 6.1305 |

The results are identical and the speed is the same within 1-4 %: on this pair the shared all-reduce does not make the
model faster, unlike on a V100 + RTX 3090 (+18 % on prompts). Tensor parallel itself generates 40 % faster than layer
split.

## llama.cpp on each driver

Qwen3.8-27B (UD-Q3_K_XL, 12.2 GiB) split across the RTX 2060 + RTX 3060 with llama.cpp's tensor parallel, the
all-reduce through host RAM vs through shared video memory, 2026-11-25 ([benchmarks/llama](../../benchmarks/llama/README.md)).
Tokens per second, mean of two rounds:

| Driver | Generation, host RAM / shared | Prompt 2048, host RAM / shared | Perplexity (both the same) | Driver lines in the log |
|---|---|---|---|---|
| 580.178.04, open | 19.16 / 19.37 (+1.1 %) | 475 / 467 (-1.5 %) | 6.1281 | 0 |
| 595.99.02, open | 19.19 / 19.32 (+0.7 %) | 474 / 461 (-2.8 %) | 6.1309 | 0 |
| 615.71.09, open | 18.88 / 19.01 (+0.7 %) | 483 / 466 (-3.5 %) | 6.1305 | 0 |

The same answer on every driver: identical results, no meaningful speedup on this pair. Layer split generates 13.5
tokens/s on all three. On 615 `llama-bench` sometimes crashes at exit, inside NVIDIA's Vulkan driver
([benchmarks/llama](../../benchmarks/llama/README.md#llama-bench-crashes-at-exit-on-driver-615)).

All three need `RMForceStaticBar1=0` for the RTX 3060, or the kernel log fills with driver lines while the model loads
([troubleshooting](../troubleshooting.md#vulkan-the-kernel-log-fills-with-dmaallocmapping_gm107-cant-alloc-va-space)).
**On 595 the per-card form of that key (`NVreg_RegistryDwordsPerDevice`, as in
[troubleshooting](../troubleshooting.md#vulkan-the-kernel-log-fills-with-dmaallocmapping_gm107-cant-alloc-va-space)) never reaches the last card
the driver sets up**: 595 looks each card up in its device list before adding it there. 580 and 615 apply it to every
card. On 595 give the key to all cards (`NVreg_RegistryDwords="RMForceStaticBar1=0"`). The 595 numbers above ran with
595's `nvidia.ko` rebuilt with 615's version of that lookup (three files of `kernel-open`, not published); the same
run without it, static BAR1 still on for the RTX 3060, gave the same speeds.
