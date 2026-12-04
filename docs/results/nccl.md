<a id="results-the-nccl-fork"></a>
# The NCCL fork, measured: what it gains on which cards

- **What you find here:** every measurement of VRAMShare's [NCCL fork](../glossary.md#nccl-fork), the evidence behind
  [nccl.md](../nccl.md): tokens per second in llama.cpp and vLLM, training speed, all-reduce speed. Each report names
  its cards, their slots and the driver, says what was checked, and carries its date where one was recorded.
- **In short:** on a Tesla V100 beside an RTX 3090, a pair [CUDA](../glossary.md#cuda-and-vulkan) will not connect,
  the fork made llama.cpp 29 % faster on prompts (5 % once llama.cpp's own speed-ups are on) and vLLM 15.5 % faster.
  GPT training ran 20-26 % faster on such pairs. All of that is against the route through
  [system RAM](../glossary.md#system-ram). A single stream of generated text gained nothing, and how much you gain
  depends on the [slots](../glossary.md#pcie-slot-lanes-x4-x8-x16) your cards sit in.
- **Who it is for:** you own cards like the ones measured and want to know what you would gain, or you want to check
  the number behind a claim. To set the fork up, follow [nccl.md](../nccl.md).

<a id="summary"></a>
## In short: what the fork gains

The fork is compared with stock [NCCL](../glossary.md#nccl): the library that moves data between the cards for
llama.cpp, PyTorch and vLLM, as NVIDIA ships it. Where CUDA will not pair two cards, stock NCCL sends everything
through system RAM. The fork sends it from card to card, through VRAMShare's
[memory sharing](../glossary.md#memory-sharing-vramshare). All of it concerns one model split so that every card
works on every layer ([tensor parallel](../glossary.md#tensor-parallel-tensor-split-layer-split)).

**Cards CUDA will not pair**, such as a Tesla V100 or an RTX 2060 beside an RTX 3090:

- **llama.cpp.** With a Tesla V100 in a PCIe 3.0 x4 [chipset slot](../glossary.md#cpu-slot-cpu-lanes-chipset-slot)
  and an RTX 3090 in a PCIe 4.0 x16 slot, the fork makes plain llama.cpp **29 % faster** on prompts. It moves large
  [all-reduces](../glossary.md#all-reduce), the exchanges between the cards after every layer, **44 % faster** than
  NCCL does through system RAM.
- **llama.cpp's own speed-ups come first.** Most of llama.cpp's gain on this pair comes from llama.cpp itself, on
  stock NCCL
  ([the P2P guide's llama.cpp section](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus#llamacpp-build-it-with-nccl)).
  On top of those changes the fork adds **5 %** (974 -> 1,017-1,028 tokens/s). All of it comes from the large
  all-reduces of [prompt processing](../glossary.md#prompt-processing-and-generation). Small ones keep NCCL's own
  path, so generation stays as it was.
- **vLLM.** On a Tesla V100 + RTX 3090 on [one split CPU slot](../glossary.md#riser-oculink-bifurcation-splitter),
  prompts are 15.5 % faster and 32 streams at once are 7.4 % faster. One stream is as fast as before. On an
  RTX 2060 + RTX 3090, prompts are 17 % faster.
- **Training.** GPT training ran 20-26 % faster than stock NCCL through system RAM on pairs CUDA cannot connect
  ([training](#training-a-gpt-model-pytorch-ddp)).

**Cards CUDA can pair**, such as RTX 3090s with the driver of
[the P2P guide](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus). Take
[CUDA P2P](../glossary.md#p2p-peer-to-peer-peer-access) there, NVIDIA's own direct route between two cards. The fork
was measured against it:

- **RTX 30 cards: the fork is faster than NVIDIA's NCCL over CUDA P2P**, since release `v2.32.7-vramshare.3`, with
  nothing to set and VRAMShare's transport off. With release `.4` on two RTX 3090s: the smallest all-reduces 38-40 %
  faster, 32 KiB to 128 KiB 43-46 %, 512 KiB 22 %, large ones 6 % more bandwidth; llama.cpp generation 5 % faster and
  prompts 1 %, training 2 %. On three: the smallest all-reduces 45 % faster, 32 KiB to 128 KiB 40-45 %, generation
  8 % ([release .4](#release-4-final); [release .3](#release-3-final)).

- **[One process per card](../glossary.md#one-process-for-all-cards-or-one-process-per-card)** (PyTorch DDP, vLLM,
  `torchrun`, `mpirun`), since 2026-11-29. The fork is close to real CUDA P2P on large transfers where P2P is
  possible, and faster than stock NCCL through system RAM where it is not
  ([how to set it up](../nccl.md#one-process-per-gpu-pytorch-vllm-torchrun-mpirun)).
- **Reading or writing, chosen by the fork.** The fork chooses by itself whether the cards write into each other or
  read from each other ([write mode and read mode](../glossary.md#read-mode-write-mode-direct-mode-the-two-lanes)).
  Between two RTX 3090s on CPU lanes, reading made it faster than real CUDA P2P on vLLM's prompts (107 %) and in GPT
  training (103-104 %), with answers 2-5 % slower
  ([read or write mode](../nccl.md#read-or-write-mode-chosen-by-the-fork)).
- **With P2P on as well**, the fork keeps P2P for small calls and answers at P2P's speed. Stock NCCL reading across
  over P2P (`NCCL_P2P_READ_ENABLE=1`) is as fast on such a pair
  ([with real CUDA P2P too](../nccl.md#with-real-cuda-p2p-too-p2p-for-small-calls-read-mode-for-large-ones)).
- **vLLM where CUDA P2P works: keep vLLM's own all-reduce.** The vLLM comparisons with CUDA P2P on this page ran with
  vLLM's own all-reduce off. With it on, as vLLM sets it whenever CUDA offers P2P, vLLM generated 26-37 % faster than
  with P2P off on two RTX 3090s, and the fork under it changed nothing; carrying every sum itself, the fork was 5-21 %
  slower ([the report](#two-rtx-3090s-with-cuda-p2p-vllms-own-all-reduce-against-the-fork-keep-vllms-own-all-reduce-on)).

**On both kinds of cards**, since 2026-12-01 the small calls go card to card too (`NCCL_VRAMSHARE_DIRECT=1`, direct
mode). With the two lanes, that is the fastest route at every size on both test machines: vLLM on two RTX 3090s
faster than with CUDA P2P (prompts 107 %, token generation 100 %), small calls on a Tesla V100 + RTX 3090 18-25 %
faster than through system RAM ([direct mode](#direct-mode-and-the-combined-mode)).

**On every route**, since release `v2.32.7-vramshare.2`, the fork also makes small calls faster over CUDA P2P and
through system RAM (6.1 against 7.6 µs on two RTX 3090s over CUDA P2P), and a program no longer runs slow because the
cards were idle when it started. With VRAMShare's direct mode, calls up to 128 KiB between two RTX 3090s are now
faster than with CUDA P2P (5.8 against 7.6 µs for the smallest). Over CUDA P2P, llama.cpp and training ran as fast as
with NVIDIA's NCCL ([release .2 on every route](#every-route-release-2), [final build](#release-2-final)). Since release
`.3`, between RTX 30 cards over CUDA P2P the fork is faster than NVIDIA's NCCL ([release .3](#release-3-final)).

**Where the gain is small or none:**

- **One stream of generated text**, without direct mode. On the pairs CUDA will not pair, vLLM's single stream and
  llama.cpp's generation ran as fast with stock NCCL as with the fork.
- **A Tesla V100 in the x16 slot**, with the RTX 3090 in the chipset slot. The fork's lead over stock NCCL shrinks
  from +29 % to +5 % or less ([slots swapped](#the-v100--rtx-3090-with-the-slots-swapped)).
- **Three or more cards, each on its own CPU link.** The card-to-card route alone was slower than stock NCCL. With
  part of the traffic through system RAM the fork was 6 % ahead on four cards
  ([both routes at once](#both-routes-at-once-on-cpu-lanes)).
- **A slow card, or a card on a slow link**: a GTX 750 Ti, or a GTX 1650 SUPER on an x1 riser. It works with the
  fork, and the split model runs far slower than on the faster card alone.

**All-reduce of 256 MiB, in GB/s**, one process per card:

- Tesla V100 + RTX 3090, PCIe 3.0 x4 each: 1.85 through system RAM, 2.71 with the fork (+46 %).
- Two RTX 3090s on CPU lanes: 7.01 through system RAM, 10.94-10.99 with the fork, 8.87-8.88 with CUDA P2P.
- An RTX 3090 behind the chipset + an RTX 3090 on CPU lanes: 3.95-4.00 through system RAM, 6.17 with the fork,
  6.24-6.27 with CUDA P2P.

**What was checked:**

- The fork also ran on three RTX 3090s for four hours, and in rings over three, four and five
  [card generations](../glossary.md#card-generations) ([three-generations.md](three-generations.md)), every answer
  identical to stock NCCL.
- Since 2026-11-27 the fork checks every pair of cards before using it, and a pair that fails goes through system
  RAM. It also uses the safe `readback` ordering by default. The ordering is how the fork makes sure a copy has
  landed before the other card uses it. The faster `release` of the tables below is an opt-in for machines where
  every card's link is fast
  ([safe by default](../nccl-reference.md#safe-by-default-every-pair-checked-readback-everywhere)).

## The reports

One row per report, in the order of the page. Every report so far comes from our own test machines. A new
machine or measurement gets a new section and a new row here: to send yours, see
[Add your machine](README.md#add-your-machine).

Words the reports use:

- **Stock NCCL** goes through system RAM unless the row says CUDA P2P.
- **CPU lanes** are slots wired straight to the CPU. A chipset slot goes through the board's chipset and is narrower.
- **580 and 615** are versions of NVIDIA's driver ([which one runs your cards](../glossary.md#driver-580-595-615)).
  "Closed" is the form of it that also runs the older cards
  ([glossary](../glossary.md#closed-driver-open-kernel-modules)).
- **The patched driver** is the P2P guide's, the one that gives real CUDA P2P
  ([glossary](../glossary.md#stock-driver-patched-driver)). VRAMShare keeps the stock driver and changes one part of
  it, [`nvidia-drm`](../glossary.md#kernel-module-nvidia-drm).

| Cards and their slots | What was measured | Outcome | Report |
|---|---|---|---|
| Three RTX 3090s (two on CPU lanes at PCIe 4.0 x8, one behind the chipset at x4), patched driver 615 | release `.4` as released against NVIDIA's NCCL 2.32.7 over CUDA P2P and against release `.3`: all-reduce, llama.cpp, GPT training, vLLM, Strata | small all-reduces 38-46 % faster than NVIDIA's NCCL on two cards, 40-45 % on three; llama.cpp generation +5 % / +8 % | [Release .4 as released](#release-4-final) |
| Three RTX 3090s (two on CPU lanes at PCIe 4.0 x8, one behind the chipset at x4), patched driver 615 | release `.3` as released against NVIDIA's NCCL 2.32.7 over CUDA P2P: all-reduce, llama.cpp, GPT training, vLLM | faster than NVIDIA's NCCL over CUDA P2P: two cards' mid-sized all-reduces 22-37 %, llama.cpp generation 2-3 % | [Release .3 as released](#release-3-final) |
| Three RTX 3090s (two on CPU lanes at PCIe 4.0 x8, one behind the chipset at x4), patched driver 615 | release `.2` as released against NVIDIA's NCCL 2.32.7 through system RAM and over CUDA P2P: llama.cpp, GPT training, all-reduce; the lanes' cut on three cards | VRAMShare faster than CUDA P2P for calls up to 128 KiB on two cards (5.8 against 7.6 µs); generation level with CUDA P2P or ahead; three-card prompts as fast as CUDA P2P with the cut at 16 MiB | [Release .2 as released](#release-2-final) |
| Three RTX 3090s (two on CPU lanes at PCIe 4.0 x8, one behind the chipset at x4), patched driver 615; Tesla V100 + RTX 3090 (PCIe 3.0 x4 each, one split CPU slot) with an RTX 2060 (x4 behind the chipset), closed 580 | release `.2` against NVIDIA's NCCL 2.32.7 through system RAM and over CUDA P2P: llama.cpp, GPT training, all-reduce | Tesla V100 + RTX 3090: prompts +22 %, generation +7 %, training +19-22 %; RTX 3090s: VRAMShare within 2-8 % of CUDA P2P, the fork over CUDA P2P 17-20 % quicker on the smallest calls | [Release .2 on every route](#every-route-release-2) |
| Two RTX 3090s (PCIe 4.0 x8 each, CPU lanes); Tesla V100 + RTX 3090 (PCIe 3.0 x4 each, one split CPU slot) with an RTX 2060 (x4 behind the chipset) | vLLM, GPT training and all-reduce on every route, with direct mode | both settings together: vLLM prompts at 107 % of CUDA P2P and generation at 100 % on the RTX 3090s; small calls 18-25 % faster on the Tesla V100 + RTX 3090 | [Direct mode and the combined mode](#direct-mode-and-the-combined-mode) |
| Tesla V100 (PCIe 3.0 x4 chipset slot) + RTX 3090 (PCIe 4.0 x16) | llama.cpp prompts and generation, all-reduce | prompts +29 % with plain llama.cpp, +5 % with its speed-ups; generation the same | [Tesla V100 in a chipset slot + RTX 3090](#tesla-v100--rtx-3090-all-reduce-and-llamacpp) |
| not named | thousands of all-reduces back to back, every element checked | caught the first version's bug, which NCCL's own test missed | [The back-to-back test](#the-back-to-back-test) |
| Tesla V100 + RTX 3090 + RTX 2060; three RTX 3090s | a release of the fork before it was published | 54 and 43 runs, every result right | [Release tests](#release-tests) |
| Three RTX 3090s (one behind the chipset at PCIe 4.0 x4, two on CPU lanes at x8); RTX 3090 (behind the chipset) + Tesla V100 + RTX 2060 (one split CPU slot), PCIe 3.0 x4 each | all-reduce, PyTorch training and vLLM with one process per card | 94-99 % of CUDA P2P on large transfers; where CUDA has no P2P, vLLM prompts +15.5 to +17 % and all-reduce up to +47 % | [One process per card](#one-process-per-gpu) |
| Tesla V100 + RTX 3090 (one split CPU slot) | vLLM on the Tesla V100 through volta-forever | prompts +15.5 to +15.6 %, 32 streams +7.0 to +7.4 %, one stream the same | [vLLM through volta-forever](#vllm-on-a-tesla-v100-through-volta-forever) |
| Two and three RTX 3090s; Tesla V100, RTX 3090 and RTX 2060 in pairs and all three | vLLM and all-reduce with the fork's own choice of read or write mode | two RTX 3090s on CPU lanes: vLLM prompts at 107 % of CUDA P2P; with a chipset card every pair writes, at 98 % | [Read or write mode](#read-or-write-mode-chosen-by-the-fork) |
| Three RTX 3090s (two on CPU lanes at x8, one behind the chipset at x4), patched driver 615.71.09 | vLLM, GPT training and all-reduce with CUDA P2P and the fork together | two cards on CPU lanes: prompts at 107 % of P2P, generation at 100-101 %; with the chipset card 99.4-99.9 % | [With CUDA P2P on as well](#with-real-cuda-p2p-too-p2p-for-small-calls-read-mode-for-large-ones) |
| Tesla V100 + RTX 3090 (one split CPU slot); RTX 2060 (behind the chipset) + Tesla V100; RTX 3090s | GPT training with PyTorch DDP | +21 to +26 % where CUDA has no P2P (+11 % with gradients synced every fourth micro-batch); 103-104 % of CUDA P2P on two RTX 3090s on CPU lanes, 97-98 % with a chipset card | [GPT training](#training-a-gpt-model-pytorch-ddp) |
| GTX 750 Ti (PCIe 3.0 x4 chipset slot) + RTX 3090 (PCIe 4.0 x16) | all-reduce, the back-to-back test, llama.cpp | works; slower than the RTX 3090 alone; `release` gave wrong values, `readback` none | [GTX 750 Ti + RTX 3090](#maxwell-a-gtx-750-ti-with-an-rtx-3090) |
| Three RTX 3090s (one in a PCIe 4.0 x4 chipset slot, two on PCIe 4.0 x8 CPU lanes), stock driver 615 | llama.cpp for 4 h 12 min, every answer compared | no failure, 0 wrong; prompts +22 %, 96 % of CUDA P2P | [Three RTX 3090s, a four-hour stress](#three-rtx-3090s-on-driver-615-a-four-hour-stress) |
| Tesla V100 (PCIe 3.0 x16 CPU slot) + RTX 3090 (chipset slot) | llama.cpp on every route, with the slots swapped | the fork's lead over stock NCCL shrinks from +29 % to +5 % or less | [Slots swapped](#the-v100--rtx-3090-with-the-slots-swapped) |
| Tesla V100 + GTX 1650 SUPER (x1 riser) + RTX 3090; then all three on a splitter in the CPU slot | the fork on a pair and on all three, llama.cpp | works on the pair and on the splitter; three cards were not faster than stock NCCL | [Three generations](#three-generations-a-v100-a-gtx-1650-super-and-an-rtx-3090) |
| GTX 1070 Ti (behind the chipset) + RTX 2060 + RTX 3090 + Tesla V100 (a splitter's CPU ports), PCIe 3.0 x4 each | the fork's check of every pair, its fallback, `readback` against `release` | a refused pair goes through system RAM, 0 wrong; `readback` 0 wrong where `release` failed, for 0.5 % of speed | [The pair check and `readback`](#the-pair-check-and-readback-tests) |
| The same four cards | part of the traffic card to card, the rest through system RAM | llama.cpp prompts +6 % on four cards, +5 % on the RTX 3090 + Tesla V100 | [Both routes at once](#both-routes-at-once-on-cpu-lanes) |
| Two RTX 3090s (PCIe 4.0 x8 each, CPU lanes), patched driver 615 | vLLM with CUDA P2P: its own all-reduce on and off, the released fork under it and carrying every sum | keep vLLM's own all-reduce on: 26-37 % faster generation than P2P off; the fork under it level, instead of it 5-21 % slower | [vLLM's own all-reduce against the fork](#two-rtx-3090s-with-cuda-p2p-vllms-own-all-reduce-against-the-fork-keep-vllms-own-all-reduce-on) |

<a id="release-4-final"></a>
## Three RTX 3090s: release .4 as released, against NVIDIA's NCCL over CUDA P2P (works; small sums a third to almost half faster)

**In short:** the release `v2.32.7-vramshare.4` as published, on three RTX 3090s that the P2P guide's driver pairs,
with VRAMShare's transport off: the fork running over CUDA P2P in place of NVIDIA's NCCL. Small all-reduces, the ones
token generation makes, finish 38-46 % sooner on two cards and 40-45 % sooner on three, and llama.cpp generates 5 %
faster on two cards and 8 % faster on three. Nothing to set.

| | |
|---|---|
| Cards | three RTX 3090s 24 GB: two on CPU lanes at PCIe 4.0 x8 (GPUs 1 and 2), one behind the chipset at PCIe 4.0 x4 (GPU 0) |
| Board | X570 with a Ryzen 9 5900X |
| Software | the P2P guide's patched driver 615.71.09; the release's CUDA 13.5 archive; NVIDIA's NCCL 2.32.7 built from its tag with every collective. Both with the P2P guide's settings: `NCCL_P2P_LEVEL=SYS`, and `NCCL_P2P_READ_ENABLE=1` on GPUs 1 + 2 |
| Who, when | our test machine, 2026-12-04 |

One process per card, two rounds, the second in reverse order.

**All-reduce**, µs up to 512 KiB, bus GB/s above:

| | NVIDIA's NCCL 2.32.7 | the release | |
|---|---|---|---|
| GPUs 1 + 2, 8 B - 2 KiB | 7.5-7.7 | 4.6-4.7 | 38-40 % faster |
| GPUs 1 + 2, 32 KiB / 128 KiB / 512 KiB | 14.3 / 35.5 / 76.4 | 8.2 / 19.3 / 59.5 | 43 / 46 / 22 % faster |
| GPUs 1 + 2, 8-128 MiB | 10.2-10.5 GB/s | 10.8-11.2 GB/s | 6 % more |
| all three, 24 B - 504 B | 10.6-11.0 | 5.8-5.9 | 45 % faster |
| all three, 32 KiB / 128 KiB / 512 KiB | 22.0 / 66.4 / 142.3 | 13.2 / 36.6 / 129.7 | 40 / 45 / 9 % faster |
| all three, 2-128 MiB | 5.9-6.3 GB/s | 5.9-6.3 GB/s | the same |

**llama.cpp** (`-sm tensor`), Qwen3.8-27B UD-IQ2_XXS, tokens per second, prompt (pp512) / generation (tg128), three
repetitions per round:

| | NVIDIA's NCCL 2.32.7 | the release | |
|---|---|---|---|
| GPUs 1 + 2 | 1,854-1,863 / 72.2-73.1 | 1,882-1,886 / 76.2-76.3 | +1.4 % / +4.9 % |
| all three | 1,717-1,725 / 82.0-82.7 | 1,725-1,727 / 88.5-89.0 | the same / +7.6 % |

**GPT-125M training** (PyTorch DDP), ms per step: GPUs 1 + 2 131.6-131.9 against **129.1-129.2** (2 % faster); all
three 181.6-182.4 against 181.3-182.1 (the same).

**vLLM** (Qwen2.5-1.5B-Instruct, TP 2 on GPUs 1 + 2, vLLM's own all-reduce on, as vLLM runs whenever CUDA offers P2P),
the release under it against vLLM as installed (its bundled NCCL 2.30.7): generation level at batch 1, +0.5 % at 8,
+2.0 % at 32, +3.5 % at 64, +4.1 % at 128, +5.1 % at 256; prompts (64 x 1,024 tokens) +9.0 %. With vLLM's own
all-reduce off and the release carrying every sum, generation was 1.5-4.5 % slower than with it on: keep vLLM's own on.

**Strata** (its `nccl` branch, Qwen3.8-Flash-Next IQ3_S on all three cards), tokens per second, prefill at 8K / 32K /
128K tokens and decode: NVIDIA's NCCL over CUDA P2P 2,902 / 2,907 / 2,787 and 172.2; the release with VRAMShare's
transport 3,454 / 3,460 / 3,263 (+19 / +19 / +17 %) and 171.2. As fast as release `.3` there: Strata's sums are large.

**Against release `.3`**, the release's new kernel built from source on the same machine (2026-12-03), µs per
all-reduce of f32:
over CUDA P2P on three cards 0.5 KiB 7.7 -> 5.5, 4 KiB 10.9 -> 7.0, 32 KiB 20.4 -> 12.8, 128 KiB 43.6 -> 35.5 (19-37 %
faster); on VRAMShare's direct mode 23-45 % faster on two and three cards up to 128 KiB. No size slower except
96-128 KiB over CUDA P2P on three cards and the chipset pair (1-4 %). llama.cpp generation (Qwen3.8-27B Q8_0) on three
cards +3.8 % over CUDA P2P and +4.5 % on VRAMShare's direct mode, on two +1.9 % and +2.9 %; prompts level.

**Checked:** the release test of both archives over CUDA P2P (the CUDA 12.9 one on a short set) and of the CUDA 13.5
one on VRAMShare's routes: all-reduce sweeps to 256 MiB, CUDA graphs, re-initialisation, stale buffers, send and
receive, all-gather, reduce-scatter and broadcast, every result checked, 0 wrong; training runs with the same final
weights on every rank. Our test with NCCL's product and f16 sums on two and three cards, over CUDA P2P, system RAM and
VRAMShare: 0 wrong. One communicator called from two CUDA streams that do not wait on each other, with CUDA graphs,
on every pair and on three cards, every route: every element right (release `.3` gave wrong sums there). A 90-minute
soak (42 rounds, 1,163 runs, 295 billion elements checked): 0 failures; no driver error logged.

**Not tested:** an Intel host (LL128 over PCIe and the quickest kernel stay off there by default); four or more cards;
a real two-socket machine (the fork's new refusal of a pair on two older Intel sockets was tested on a made-up layout
of three RTX 3090s); a Tesla V100 with an RTX 3090 (the quickest kernel is off on it by default).

<a id="release-3-final"></a>
## Three RTX 3090s: release .3 as released, against NVIDIA's NCCL over CUDA P2P (works; faster with nothing to set)

**In short:** the release `v2.32.7-vramshare.3` as published, on three RTX 3090s that the P2P guide's driver pairs,
with VRAMShare's transport off: the fork running over CUDA P2P in place of NVIDIA's NCCL. Two cards' mid-sized
all-reduces finish 22-37 % sooner, the smallest 16-19 %, and llama.cpp generates 2-3 % faster. Nothing to set: the
changes turn on by themselves between RTX 30 cards.

| | |
|---|---|
| Cards | three RTX 3090s 24 GB: two on CPU lanes at PCIe 4.0 x8 (GPUs 1 and 2), one behind the chipset at PCIe 4.0 x4 (GPU 0) |
| Board | X570 with a Ryzen 9 5900X |
| Software | the P2P guide's patched driver 615.71.09; the release's CUDA 13.5 archive; NVIDIA's NCCL 2.32.7 built from its tag with every collective. Both with the P2P guide's settings: `NCCL_P2P_LEVEL=SYS`, and `NCCL_P2P_READ_ENABLE=1` on GPUs 1 + 2 |
| Who, when | our test machine, 2026-12-02 |

One process per card, two rounds, the second in reverse order.

**All-reduce**, µs up to 512 KiB, bus GB/s above:

| | NVIDIA's NCCL 2.32.7 | the release | |
|---|---|---|---|
| GPUs 1 + 2, 8 B - 2 KiB | 7.5-7.7 | 6.1-6.4 | 16-19 % faster |
| GPUs 1 + 2, 32 KiB / 128 KiB / 512 KiB | 14.3 / 35.3 / 76.2-76.4 | 11.0 / 22.1 / 59.3-59.4 | 23 / 37 / 22 % faster |
| GPUs 1 + 2, 8 MiB / 128 MiB | 10.2 / 10.5 GB/s | 10.8 / 11.2 GB/s | 6 % more |
| all three, 24 B - 504 B | 10.5-11.0 | 8.1-8.3 | 23-25 % faster |
| all three, 128 KiB / 512 KiB | 66.4-66.5 / 144.5-145.4 | 44.9-45.0 / 127.5-127.6 | 32 / 12 % faster |
| all three, 2-128 MiB | 5.8-6.3 GB/s | 5.9-6.3 GB/s | the same |

**llama.cpp** (`-sm tensor`), Qwen3.8-27B UD-IQ2_XXS, tokens per second, prompt (pp512) / generation (tg128):

| | NVIDIA's NCCL 2.32.7 | the release | |
|---|---|---|---|
| GPUs 1 + 2 | 1,849-1,855 / 72.4-72.8 | 1,882-1,888 / 74.6-74.7 | +1.8 % / +2.9 % |
| all three | 1,716-1,727 / 82.0-83.1 | 1,723-1,726 / 84.4-84.7 | the same / +2.4 % |

**GPT-125M training** (PyTorch DDP), ms per step: GPUs 1 + 2 131.8-132.0 against **129.2-129.3** (2 % faster); all
three 181.6-182.5 against 181.1-182.0 (the same).

**vLLM** (Qwen2.5-1.5B-Instruct, TP 2 on GPUs 1 + 2, vLLM's own all-reduce on, as vLLM runs whenever CUDA offers P2P),
the release under it against vLLM as installed (its bundled NCCL 2.30.7): generation +0 % at batch 1, +0.5 % at 8,
+2.1 % at 32, +3.4 % at 64, +3.9 % at 128, +4.7 % at 256; prompts (64 x 1,024 tokens) +8.9 %. With vLLM's own
all-reduce off and the release carrying every sum, generation was 2-5 % slower than with it on: keep vLLM's own on.

**Checked:** the release test of both archives over CUDA P2P (the CUDA 12.9 one on a short set) and on VRAMShare's
routes as for `.2`: all-reduce sweeps to 256 MiB, CUDA graphs, re-initialisation, stale buffers, every result
checked, 0 wrong; training runs with the same final weights on every rank; every card's all-reduce result identical.
A 90-minute soak on every route (50 rounds, 800 runs, 352 billion elements checked) and, after the fix below, a
30-minute one (17 rounds, 272 runs): 0 wrong; no driver error logged. On a Tesla V100 + RTX 3090 over VRAMShare's
direct mode (no CUDA P2P there, so the new rules stay off): the CUDA 12.9 archive's all-reduces 0 wrong, one process
and two, and llama.cpp at 890 / 47.9 tokens/s (Qwen3.8-27B UD-Q3_K_XL), the same as the same commit built from
source.

**On the way:** the first soak flagged two runs of a test of ours that compares the cards' results bit for bit. It
was the test's own upload of its inputs again, still arriving when the call started: only the release's new two-card
kernel noticed, because it reads its input twice. With the corrected test 0 of 213 runs failed, and a check of every
call on the cards found 0 wrong in 2 million calls of the size concerned.

**Not tested:** the new rules on cards other than RTX 30 (they stay off there); LL128 over PCIe on an Intel host;
four or more cards.

<a id="every-route-release-2"></a>
## Three RTX 3090s, and a Tesla V100 + RTX 3090 + RTX 2060: release .2 against NVIDIA's NCCL on every route (works; prompts +22 % on the V100 pair)

*Measured with an earlier build of release .2. The released build's numbers on the RTX 3090s, with faster small calls: [release .2 as released](#release-2-final).*

**In short:** release `v2.32.7-vramshare.2` of the fork, against NVIDIA's own NCCL 2.32.7. On a Tesla V100 + RTX 3090,
which CUDA will not pair, llama.cpp read prompts 22 % faster than with NVIDIA's NCCL through system RAM and generated
7 % faster. On three RTX 3090s, which the P2P guide's driver pairs, VRAMShare came within 2 % of CUDA P2P on two cards
and stayed 8 % behind it on three. Over CUDA P2P the fork was as fast as NVIDIA's NCCL in whole programs and 17-20 %
quicker on the smallest calls.

| | |
|---|---|
| Cards | three RTX 3090s 24 GB: two on CPU lanes at PCIe 4.0 x8 (GPUs 1 and 2), one behind the chipset at PCIe 4.0 x4 (GPU 0). On the other machine a Tesla V100 32 GB and an RTX 3090, PCIe 3.0 x4 each on one CPU slot split four ways, and an RTX 2060 at PCIe 3.0 x4 behind the chipset |
| Board | X570 with a Ryzen 9 5900X (the RTX 3090s); B550 with a Ryzen 9 3900X (the V100 machine) |
| Software | RTX 3090s: the P2P guide's patched driver 615.71.09 with VRAMShare's option in its `nvidia-drm`. V100 machine: NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm`. The release archives themselves (CUDA 13.5 on the RTX 3090s, CUDA 12.9 on the V100 machine); NVIDIA's NCCL 2.32.7 built from its tag with every collective |
| Who, when | our test machines, 2026-12-01 |

Four routes, one process per card:

- **NVIDIA's NCCL, system RAM**: NVIDIA's NCCL with CUDA P2P off (`NCCL_P2P_DISABLE=1`).
- **NVIDIA's NCCL, CUDA P2P**: `NCCL_P2P_LEVEL=SYS`, and `NCCL_P2P_READ_ENABLE=1` on the two cards on CPU lanes, as
  the P2P guide sets it.
- **The release, VRAMShare**: the combined mode (`NCCL_VRAMSHARE_TRANSPORT=1`, `NCCL_VRAMSHARE_SPLIT_BYTES=4194304`,
  `NCCL_VRAMSHARE_DIRECT=1`) with CUDA P2P off, as on cards CUDA will not pair.
- **The release, CUDA P2P**: the transport off, the same settings as NVIDIA's NCCL over CUDA P2P.

Each was run twice, the second round in reverse order. Both numbers are given where they differ.

**Result, three RTX 3090s.** llama.cpp (`llama-bench`, tensor split over NCCL: `-sm tensor`), Qwen3.8-27B
UD-IQ2_XXS, tokens per second, prompt (pp512) / generation (tg128):

| Route | GPUs 1 + 2 | all three |
|---|---|---|
| NVIDIA's NCCL, system RAM | 1,699-1,703 / 70.2-70.5 | 1,377-1,384 / 74.1-74.9 |
| NVIDIA's NCCL, CUDA P2P | 1,850-1,855 / 72.3-72.5 | 1,718-1,729 / 82.6-83.6 |
| **the release, VRAMShare** | **1,824-1,827 / 72.4-72.7** | **1,586-1,589 / 83.1-83.5** |
| the release, CUDA P2P | 1,854-1,856 / 72.7-72.8 | 1,729-1,730 / 83.8-83.9 |

GPT-125M training (PyTorch DDP, 30 steps), ms per step: GPUs 1 + 2: system RAM 151.0-151.3, CUDA P2P 131.7-131.9,
**VRAMShare 131.2-131.3**, the release over CUDA P2P 131.8-131.9. All three: system RAM 236.7-237.3, CUDA P2P
181.4-182.5, **VRAMShare 182.6**, the release over CUDA P2P 181.7-182.3.

All-reduce, µs up to 512 KiB, bus GB/s above, GPUs 1 + 2:

| Route | 8 B | 512 B | 2 KiB | 8 KiB | 32 KiB | 128 KiB | 512 KiB | 2 MiB | 8 MiB | 128 MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| NVIDIA's NCCL, system RAM | 8.73-8.80 | 8.86-8.92 | 9.09-9.21 | 11.53 | 17.9 | 46.0 | 97.7-98.7 | 6.55 | 6.90 | 7.01 |
| NVIDIA's NCCL, CUDA P2P | 7.63-7.65 | 7.56-7.66 | 7.56-7.65 | 9.34-9.37 | 14.3 | 35.4-35.6 | 76.3 | 9.22-9.24 | 10.2 | 10.53 |
| **the release, VRAMShare** | **6.54-6.68** | **6.74-6.77** | **7.34-7.67** | **9.83-10.04** | **14.5-14.7** | **35.3-35.4** | **82.0-82.4** | **8.22** | **9.5-9.6** | **10.86** |
| the release, CUDA P2P | 6.24-6.27 | 6.39 | 7.03-7.06 | 9.94 | 14.5 | 35.5 | 76.5-76.8 | 9.25 | 10.2 | 10.53 |

All three cards (24 B and 504 B instead of 8 B and 512 B, sizes that split into three):

| Route | 24 B | 504 B | 2 KiB | 8 KiB | 32 KiB | 128 KiB | 512 KiB | 2 MiB | 8 MiB | 128 MiB |
|---|---|---|---|---|---|---|---|---|---|---|
| NVIDIA's NCCL, system RAM | 14.2 | 14.8-14.9 | 15.3 | 24.8 | 35.4-36.4 | 88.0-88.2 | 205-207 | 3.81-3.82 | 3.83-3.84 | 3.91-3.92 |
| NVIDIA's NCCL, CUDA P2P | 10.6 | 10.7 | 11.0 | 13.3-13.4 | 22.1-22.2 | 66.3-66.4 | 143 | 5.81-5.83 | 6.19-6.20 | 6.34-6.36 |
| **the release, VRAMShare** | **9.3** | **9.1-9.3** | **12.2-12.4** | **14.6** | **23.4-23.5** | **70.7** | **147** | **5.81-5.83** | **5.5** | **6.14-6.15** |
| the release, CUDA P2P | 8.5 | 8.6-8.7 | 11.0-11.1 | 13.2 | 22.0-22.1 | 66.6-66.8 | 143-144 | 5.80-5.83 | 6.19-6.20 | 6.33 |

**Result, Tesla V100 + RTX 3090** (CUDA has no peer access here, so no CUDA P2P route). llama.cpp (`-sm tensor`),
Qwen3.8-27B UD-Q3_K_XL: prompts (pp512) 709-710 tokens/s through system RAM, **869-871 with the release** (+22 %);
generation (tg128) 42.2-42.3 against **45.3-45.4** (+7 %). GPT-125M training: 260.5 and 265.3 ms per step through
system RAM, **217.8 with the release**. All-reduce, µs up to 512 KiB, bus GB/s above:

| Cards | Route | 8 B | 2 KiB | 32 KiB | 128 KiB | 512 KiB | 2 MiB | 128 MiB |
|---|---|---|---|---|---|---|---|---|
| Tesla V100 + RTX 3090 | NVIDIA's NCCL, system RAM | 11.2-11.3 | 12.9-13.1 | 40.8-41.1 | 100.3 | 288-290 | 2.02-2.04 | 2.12 |
| | **the release, VRAMShare** | **8.0** | **9.2** | **33.0-33.2** | **75.8-76.0** | **233** | **2.45-2.46** | **2.75** |
| RTX 2060 + Tesla V100 | NVIDIA's NCCL, system RAM | 12.3-12.4 | 14.6-15.1 | 44.3-46.4 | 105-112 | 304-308 | 1.80-1.81 | 1.86-1.87 |
| | **the release, VRAMShare** | **9.5-9.8** | **11.1-11.4** | **33.3-33.8** | **79.6-80.0** | **219-222** | **2.63-2.65** | **2.70-2.71** |
| all three | NVIDIA's NCCL, system RAM | 15.7-16.0 (24 B) | 18.6-18.7 | 53.8-54.7 | 132-135 | 370-371 | 2.00 | 2.08-2.09 |
| | **the release, VRAMShare** | **10.6 (24 B)** | **14.7** | **47.4** | **110.4-110.5** | **369-370** | **1.98-1.99** | **2.05** |

**What changed for whole programs, and what did not:** on the Tesla V100 + RTX 3090, all of the gain over system RAM
is VRAMShare's. On the RTX 3090s, llama.cpp and training ran as fast with the release over CUDA P2P as with NVIDIA's
NCCL over CUDA P2P: the release's own changes show in the smallest calls (6.3 against 7.6 µs on two cards, 8.6
against 10.6 on three), which these programs make too few of to matter. With VRAMShare, three cards stayed 8 % behind
CUDA P2P on prompts: the third card sits behind the chipset, and VRAMShare's calls of 2 KiB and of 8 MiB were slower
there than CUDA P2P's.

**Checked:** both archives passed their release tests before any of this was published: 17 NCCL runs on the RTX
3090s and 12 on the V100 machine, every result of every size compared, 0 wrong; every card's all-reduce results bit
for bit the same on random numbers (3,931,920 values on each machine); the deterministic training run's final weights
the same as the release before. No [Xid](../glossary.md#xid) in the [kernel log](../glossary.md#kernel-log) on either
machine.

**On the way:** a first comparison on the RTX 3090s showed NVIDIA's NCCL over CUDA P2P up to 2.4 times slower for
calls of 2-128 KiB in some starts. The cause was the cards' idle link at the moment NCCL started
([nccl.md](../nccl.md#faster-on-every-route-small-calls-and-cards-that-were-idle-at-the-start)); the fork fixes it
since this release. Every all-reduce run here started right after a warm-up run, and NVIDIA's NCCL over CUDA P2P
gave its normal numbers (7.6 µs at 2 KiB, not 18.5), so it was measured at its best.

**Not tested:** vLLM in this comparison (its run was disturbed and is to be repeated); four or more cards with this
release; drivers 595 and 580's open modules with direct mode.

<a id="release-2-final"></a>
## Three RTX 3090s: release .2 as released, against NVIDIA's NCCL on every route (works; small calls faster with VRAMShare than with CUDA P2P)

**In short:** the release `v2.32.7-vramshare.2` as published, on three RTX 3090s that the P2P guide's driver pairs.
Between two cards, VRAMShare now finishes every call up to 128 KiB sooner than NVIDIA's NCCL over CUDA P2P: 5.8 µs
against 7.6 for the smallest. llama.cpp generates as fast as with CUDA P2P or a little faster on every route. With
three cards and one behind the chipset, prompts are as fast as CUDA P2P once the lanes' cut is set to 16 MiB.

| | |
|---|---|
| Cards | three RTX 3090s 24 GB: two on CPU lanes at PCIe 4.0 x8 (GPUs 1 and 2), one behind the chipset at PCIe 4.0 x4 (GPU 0) |
| Board | X570 with a Ryzen 9 5900X |
| Software | the P2P guide's patched driver 615.71.09 with VRAMShare's option in its `nvidia-drm`; the release's CUDA 13.5 archive; NVIDIA's NCCL 2.32.7 built from its tag with every collective |
| Who, when | our test machine, 2026-12-02 |

The same four routes as in [the earlier build's report](#every-route-release-2), one process per card, two rounds,
the second in reverse order.

**Result.** llama.cpp (`-sm tensor`), Qwen3.8-27B UD-IQ2_XXS, tokens per second, prompt (pp512) / generation (tg128):

| Route | GPUs 1 + 2 | all three |
|---|---|---|
| NVIDIA's NCCL, system RAM | 1,709-1,723 / 70.9-71.6 | 1,376-1,384 / 74.2-74.8 |
| NVIDIA's NCCL, CUDA P2P | 1,866-1,878 / 72.7-73.4 | 1,723-1,733 / 82.9-83.9 |
| **the release, VRAMShare** | **1,835-1,850 / 73.6-74.3** | **1,589-1,592 / 84.2-84.5** |
| the release, CUDA P2P | 1,867-1,872 / 73.6-74.1 | 1,731-1,734 / 84.6-84.7 |

With the lanes' cut at 16 MiB (`NCCL_VRAMSHARE_SPLIT_BYTES=16777216`, measured the same night on the release
candidate), VRAMShare's three-card prompts were **1,722 tokens/s** in both rounds (NVIDIA over CUDA P2P 1,709-1,725);
with every call direct 1,713-1,720. On GPUs 1 + 2 the cut at 16 MiB gave 1,814-1,820 / 73.7-74.0, the usual 4 MiB
1,824-1,828 / 73.2-73.3: there the copy engines are the faster lane from 4 MiB (8 MiB: copy engines 9.3-10.1 GB/s,
direct 8.6-8.7), while on three cards direct mode was as fast as CUDA P2P at every size and the copy engines up to
15 % slower at 6 MiB.

GPT-125M training (PyTorch DDP), ms per step: GPUs 1 + 2: system RAM 150.8, CUDA P2P 131.4, **VRAMShare 130.8-130.9**,
the release over CUDA P2P 131.4-131.6. All three: system RAM 236.8-237.0, CUDA P2P 181.1-181.8, **VRAMShare
182.4-182.6**, the release over CUDA P2P 181.4-181.5.

All-reduce, µs up to 512 KiB, bus GB/s above, GPUs 1 + 2:

| Route | 8 B | 512 B | 2 KiB | 8 KiB | 32 KiB | 128 KiB | 512 KiB | 8 MiB | 128 MiB |
|---|---|---|---|---|---|---|---|---|---|
| NVIDIA's NCCL, system RAM | 8.74-8.77 | 8.97-9.06 | 9.13-9.19 | 11.48-11.51 | 17.8-18.0 | 45.9-46.4 | 97.1-97.4 | 6.90 | 7.00-7.02 |
| NVIDIA's NCCL, CUDA P2P | 7.57-7.60 | 7.50-7.65 | 7.66-7.77 | 9.34-9.37 | 14.3 | 35.5 | 75.9-76.1 | 10.2 | 10.53-10.54 |
| **the release, VRAMShare** | **5.78-5.80** | **5.80-5.86** | **6.06-6.07** | **7.87-7.92** | **13.7** | **34.5-34.7** | **82.0-82.2** | **9.6-9.7** | **10.86-10.87** |
| the release, CUDA P2P | 6.11-6.16 | 6.15-6.16 | 6.43-6.46 | 8.39-8.40 | 14.1 | 35.0-35.1 | 75.7-75.9 | 10.2 | 10.53-10.54 |

All three cards (24 B and 504 B instead of 8 B and 512 B, sizes that split into three):

| Route | 24 B | 504 B | 2 KiB | 8 KiB | 32 KiB | 128 KiB |
|---|---|---|---|---|---|---|
| NVIDIA's NCCL, system RAM | 14.1-15.0 | 14.7-16.3 | 15.4-16.7 | 25.0-26.5 | 35.7-37.9 | 87.9-91.9 |
| NVIDIA's NCCL, CUDA P2P | 10.6 | 10.8-10.9 | 11.0 | 13.3-13.4 | 22.1-22.2 | 66.3-66.4 |
| **the release, VRAMShare** | **8.2-8.3** | **8.3-8.4** | **11.3** | **13.6-13.8** | **21.8-21.9** | **70.2** |
| the release, CUDA P2P | 7.8-8.2 | 8.2-8.3 | 10.6-10.7 | 13.1 | 21.8 | 66.2-66.3 |

Checked: the release test of both archives (every collective, one process and one process per card, CUDA graphs,
re-inits, 5,000-call soaks, direct mode's fallback) with every result checked, 0 wrong; the deterministic training
run's weights the same as with release `.1`; groups of up to four all-reduces of mixed sizes up to 4 MiB and types on
every route, two and three cards, 0 wrong of 1.2-1.8 billion elements per run; and a 90-minute soak on every route
(737 runs of those tests and NCCL's own checked soaks), 0 wrong; no driver error logged.

**What changed for whole programs, and what did not:** the release's later changes are in small calls, so llama.cpp's
prompts and training stayed where the earlier build had them. Generation gained a little on every route. The
three-card prompt gap to CUDA P2P was the lanes' cut, not the release: with 16 MiB it is gone.

**On the way:** a test of ours reported wrong results in calls of 512 KiB to 1 MiB. It was the test's own upload of
its inputs, which could still be arriving when the calls started; NVIDIA's own NCCL failed it the same way, and the
corrected test passes on every build.

**Result, Tesla V100 + RTX 3090** (the same build's CUDA 12.9 archive, NVIDIA's closed 580.178.04 with VRAMShare's
`nvidia-drm`, Qwen3.8-27B UD-Q3_K_XL, 2026-12-02): prompts (pp512) **864-867 tokens/s** against 702-707 with NVIDIA's
NCCL through system RAM (+22 %), generation (tg128) **45.7-45.8** against 42.3-42.8 (+7-8 %); GPT-125M training
**217.7-217.9 ms per step** against 260.3-265.6. All-reduce, µs: Tesla V100 + RTX 3090 8 B **7.0** (system RAM
11.1-11.2), 2 KiB **8.3** (12.8), 32 KiB **32.6** (41.1); RTX 2060 + Tesla V100 8 B **8.2** (12.1-12.2); all three
24 B **9.7** (15.9-16.0); 128 MiB 2.75 GB/s (2.08-2.09). The release test on that machine (every collective, soaks,
direct mode's fallback, three cards): 0 wrong, the deterministic training run's weights the same as with release
`.1`. Against release `.1` on the same machine and day: small calls 26-32 % quicker (8 B 7.0 against 10.3-10.4 µs),
prompts the same (864-867 against 859-869), generation 2-3 % faster, training the same.

**Not tested:** drivers 595 and 580's open modules with direct mode; four or more cards; the cut at 16 MiB on other
three-card boards.

<a id="direct-mode-and-the-combined-mode"></a>
## Two RTX 3090s, and a Tesla V100 + RTX 3090 + RTX 2060: direct mode and the combined mode (fastest route)

**In short:** with both of the fork's settings on (the combined mode), small calls and large calls both go card to
card. On two RTX 3090s, vLLM then read prompts at 107 % of CUDA P2P's speed and generated at 100 %. On a Tesla V100 +
RTX 3090, GPT training took 217.8 ms per step against 265.2 through system RAM.

| Cards and their slots | Driver | When |
|---|---|---|
| Two RTX 3090s, PCIe 4.0 x8 each, on CPU lanes | driver 615 with VRAMShare's `nvidia-drm` | 2026-12-01 |
| Tesla V100 + RTX 3090, both PCIe 3.0 x4 on one split CPU slot; an RTX 2060, PCIe 3.0 x4 behind the chipset | NVIDIA's closed 580; CUDA has no peer access here | 2026-12-01 |

Every route ran on one build, the fork's branch `2.32.7-vramshare`, and was chosen by its settings
([direct mode](../nccl.md#direct-mode-small-calls-card-to-card-too) explains them). CUDA P2P was switched off
(`NCCL_P2P_DISABLE=1`) where the driver would offer it, as on a pair CUDA cannot connect. The four routes:

- **system RAM**: NCCL's own path.
- **published**: the two lanes with [copy engines](../glossary.md#copy-engine), the part of a card that copies memory
  (`NCCL_VRAMSHARE_SPLIT_BYTES=4194304`). Large calls go card to card, small ones through system RAM.
- **direct**: `NCCL_VRAMSHARE_DIRECT=1` alone. Every call goes card to card.
- **combined**: both settings.

**Result, two RTX 3090s:** vLLM 0.34.0, Qwen2.5-1.5B-Instruct, tensor parallel 2 on the same two cards, tokens per
second:

| Workload | CUDA P2P | system RAM | published | direct | **combined** |
|---|---|---|---|---|---|
| prompts | 23,639 | 21,208 | 25,214 | 23,476 | **25,236 (107 % of P2P)** |
| generating, 32 streams | 5,139 | 4,722 | 4,848 | 5,122 | **5,140 (100 %)** |
| generating, one stream | 264.9 | 254.0 | 254.7 | 265.1 | **265.1 (100 %)** |
| mixed | 21,153 | 18,856 | 22,232 | 20,970 | **22,546 (107 %)** |

All-reduce on the two RTX 3090s (PCIe 4.0 x8 each, CPU lanes; driver 615 with VRAMShare's `nvidia-drm`). Time in µs
up to 2 MiB, bus bandwidth in GB/s above:

| Route | 8 B | 32 KiB | 128 KiB | 2 MiB | 8 MiB | 32 MiB | 128 MiB |
|---|---|---|---|---|---|---|---|
| system RAM | 8.82 | 33.25 | 45.70 | 317.99 | 6.96 | 7.04 | 7.06 |
| published | 7.79 | 17.20 | 44.90 | 315.15 | 9.67 | 10.46 | 10.86 |
| direct | 7.75 | 14.17 | 35.51 | 257.95 | 8.57 | 8.64 | 8.72 |
| **combined** | **7.71** | **14.26** | **35.43** | **258.17** | **9.53** | **10.36** | **10.84** |
| CUDA P2P (the P2P guide's driver) | 7.52 | 28.05 | 39.43 | 256.88 | 8.73 | 8.82 | 8.88 |

**Result, Tesla V100 + RTX 3090:** GPT-125M training (PyTorch DDP, 30 steps), ms per step: system RAM 265.2 / 265.5,
published 217.7 / 217.7, direct 259.8 / 258.5, **combined 217.8 / 218.0**. The deterministic final weights were
identical on every route.

All-reduce on the Tesla V100 + RTX 3090 (both PCIe 3.0 x4 on one split CPU slot; NVIDIA's closed 580; CUDA has no
peer access here), in µs for the small sizes and GB/s for the large ones:

| Route | 8 B | 32 KiB | 128 KiB | 2 MiB | 32 MiB | 128 MiB |
|---|---|---|---|---|---|---|
| system RAM | 11.12 | 40.94 | 100.66 | 2.00 | 2.07 | 2.09 |
| published | 11.16 | 41.33 | 100.76 | 1.97 | 2.70 | 2.75 |
| direct | 10.28 | 33.55 | 76.35 | 2.46 | 2.50 | 2.45 |
| **combined** | **10.38** | **33.64** | **76.35** | **2.48** | **2.70** | **2.75** |

With the RTX 2060 (PCIe 3.0 x4 behind the chipset) and the V100, combined: 32.75 against 46.82 µs at 32 KiB, 2.70
against 1.85 GB/s at 128 MiB. All three cards: 13.27 against 15.71 µs for small calls; large calls at the slowest
link's speed on every route.

**Checked:** one process per card. Every result of every size was checked. Back-to-back tests (5,000 calls per size,
8 B to 16 MiB) ran on every set of cards: 0 wrong, and no [Xid](../glossary.md#xid), the driver's error line in the
[kernel log](../glossary.md#kernel-log). In vLLM's batch-invariant mode, direct mode gave the same answers as CUDA
P2P on all four workloads.

<a id="tesla-v100--rtx-3090-all-reduce-and-llamacpp"></a>
## Tesla V100 in a chipset slot + RTX 3090: llama.cpp and all-reduce (prompts up to 29 % faster)

**In short:** with the Tesla V100 in the narrow chipset slot, plain llama.cpp read a 2048-token prompt at 932-933
tokens per second with the fork, against 720 with stock NCCL (+29 %). On top of llama.cpp's own tensor-parallel
speed-ups the fork added 5 %. Generation was the same on every route. These figures use the fork's `release`
ordering, which is now an opt-in for fast links. With `readback` and the V100 fetching its own data, plain llama.cpp
gained 16 %. Plain `readback`, the default now, was not measured in this layout.

| Cards and their slots | Driver and software | When |
|---|---|---|
| Tesla V100 (PCIe 3.0 x4, a slot wired through the board's chipset) + RTX 3090 (PCIe 4.0 x16) | NVIDIA's closed driver 580.178.04 with VRAMShare's `nvidia-drm`, NCCL 2.32.6 | 2026-11-26 |

**Result, llama.cpp:** Qwen3.8-27B Q8_0, `-sm tensor`, tokens per second on a 2048-token prompt, 2 rounds each. The
last column is generation, the same for every route:

| llama.cpp | stock NCCL | **fork (`release`)** | fork, `readback` + `NOREAD` | generation, all |
|---|---|---|---|---|
| plain (upstream as of 2026-11-24) | 720 | **932-933 (+29 %)** | 836 (+16 %) | 33.1-33.3 |
| with its tensor-parallel speed-ups, `-ts 3/1 -ub 2048` (best prompts) | 974-975 | **1,017-1,028 (+5 %)** | 931-937 (-3 %, older build) | 33.7-33.8 |
| the same at `-ts 3/2` (best generation), `readback` | 921-927 | | 909-910 (-1.6 %) | 37.4 |
| the same at `-ts 3/2`, 8k / 32k-token prompts, `readback` | 821 / 552 | | 818 / 550 | 36.0 at 8k, 34.1-34.6 at 32k |

With llama.cpp's speed-ups, moving data overlaps with computing. What counts then is how little the transfer
disturbs the cards, as well as its speed. With the V100 fetching its own data (`NOREAD`: its copy engine then works
both directions), `readback` cost more there than it saved. `release` (every card writes its own data, no read
across) came out ahead. Both links in this machine are fast, where `release` is safe.

**Result, all-reduce:** NCCL's `all_reduce_perf`, two cards:

| | 8 B | 2 MiB | 8 MiB | 128 MiB |
|---|---|---|---|---|
| NCCL (shared memory in system RAM) | 13.6 µs | 1.75 GB/s | 1.80 GB/s | 1.82 GB/s |
| this fork, `readback` with the V100 in `NCCL_VRAMSHARE_NOREAD` (it fetches its data itself) | 13.0 µs | 1.52 GB/s | 1.94 GB/s | 1.94 GB/s |
| **this fork, `release`** (an opt-in since 2026-11-27: fast links only) | 13.0 µs | **2.18 GB/s** | **2.60 GB/s** | **2.63 GB/s** |

The ceiling is the V100's PCIe 3.0 x4 slot with both directions busy, about 2.8 GB/s: these numbers measure the slot
as much as the method. Two cards in faster slots move several times more: 13.1 GB/s between two RTX 3090s on PCIe 4.0
x8 lanes, on driver 615 ([copies.md D5](copies.md#d5-three-rtx-3090s)). Small all-reduces go through NCCL's own
shared memory, which is in system RAM, either way (the fork's two lanes).

**Checked:** every NCCL result was checked. Every llama.cpp comparison gave identical perplexity, chunk for chunk.
Perplexity is llama.cpp's score over a fixed text: the same score on every chunk means the same results.

**Not tested:** `readback` without `NOREAD`, the default now, was not measured in this layout. On the same two cards
with CPU lanes it was 0.5 % behind `release`
([safe by default](../nccl-reference.md#safe-by-default-every-pair-checked-readback-everywhere)).

<a id="the-back-to-back-test"></a>
## The back-to-back test: the check that caught the first version's bug

**In short:** [step 5](../nccl.md#5-check-that-the-results-are-right) has you run thousands of all-reduces back to
back, because only that caught a bug in the fork's first version. The check that comes with NCCL's own tests did not:
0 wrong in 7000 checks.

**Result:** nccl-tests' check starts each checked all-reduce from idle, and did not catch the first version's bug.
Thousands of all-reduces back to back did. The first version gave 79 424 wrong elements at 64-512 KiB. The `readback`
and `release` orderings gave 0 in 42 000 all-reduces each (two runs, 64 KiB-4 MiB, 3000 per size).

<a id="release-tests"></a>
## Tesla V100 + RTX 3090 + RTX 2060, and three RTX 3090s: release tests (passed)

**In short:** release `v2.32.7-drmshare.2` of the fork ran on both test machines before it was published. Every
result was right, and its speed and answers matched the release before it.

**Result:** `v2.32.7-drmshare.2` is one commit more than `.1`: the line on standard error
([Check that it is used](../nccl.md#4-check-that-it-is-used)). Before release it was tested on both test machines:
the Tesla V100 + RTX 3090 + RTX 2060 (closed 580, VRAMShare's `nvidia-drm`, both builds, the CUDA 12 one on the V100:
54 runs) and the three RTX 3090s of the tables below (the P2P guide's patched 615 with VRAMShare's option, VRAMShare
alone and beside real CUDA P2P: 43 runs). Every result was right. The deterministic training weights and vLLM's
batch-invariant answers were the same as `.1`'s, and so was the speed. `.1` itself had passed 69 runs on the three
RTX 3090s.

<a id="one-process-per-gpu"></a>
## Three RTX 3090s, and an RTX 3090 + Tesla V100 + RTX 2060: one process per card (faster where CUDA has no P2P)

**In short:** PyTorch and vLLM start one process per card, and the fork works that way too. On cards CUDA will not
pair, vLLM read prompts 15.5 to 17 % faster than with stock NCCL through system RAM, and a PyTorch training step ran
1.26x to 1.42x as fast. On three RTX 3090s the fork, writing, reached 94-99 % of real CUDA P2P on large transfers,
and stayed behind it when generating. **Where CUDA P2P is possible, take it**: it needs no fork.

| Cards and their slots | Driver |
|---|---|
| Three RTX 3090s on an X570 board: one behind the chipset (PCIe 4.0 x4), two on CPU lanes (x8) | Ubuntu's driver 615 with VRAMShare's `nvidia-drm` for the fork and for stock NCCL through system RAM; the P2P guide's patched driver for real CUDA P2P |
| A B550 board: an RTX 3090 behind the chipset, and a Tesla V100 and an RTX 2060 on CPU lanes (a x16 slot split four ways), each PCIe 3.0 x4 | NVIDIA's closed driver 580: the Tesla V100 runs only on it, and CUDA refuses peer access between generations |

**Result where CUDA P2P is possible** (the three RTX 3090s). CUDA P2P is the fastest there for decode, vLLM's word
for generating. The fork comes close to it in write mode, and between two cards on CPU lanes its read mode passes it
on large transfers ([read or write mode](#read-or-write-mode-chosen-by-the-fork)). In this table the fork is in
write mode on every pair, as before its choice of read or write mode:

| | stock NCCL + CUDA P2P (patched driver) | **this fork, write mode** | stock NCCL through system RAM |
|---|---|---|---|
| all-reduce 256 MiB, chipset card + CPU card | 6.25 GB/s | **6.17 GB/s** | 3.95 GB/s |
| all-reduce 256 MiB, two CPU-lane cards | 8.9 GB/s | **8.3 GB/s** | 7.0 GB/s |
| all-reduce 256 MiB, all three (P2P with `NCCL_P2P_LEVEL=SYS`) | 6.36 GB/s | **6.13 GB/s** | 3.9 GB/s |
| PyTorch DDP, 101 M-parameter MLP, ms per step, two / three cards | 73.6 / 94.5 | **74.8 / 95.2** | 111.1 / 144.7 |
| vLLM, Qwen2.5-1.5B, tensor parallel 2, chipset card + CPU card: prefill, tokens/s | 19,740 | **19,370** | 15,030 |
| the same, decode at batch 32 / one stream, tokens/s | 4,300 / 258 | **3,725 / 232** | 3,484 / 234 |
| the same on the two CPU-lane cards: prefill / decode at batch 32 / one stream | 23,630 / 5,137 / 263 | **22,730 / 4,738 / 254** | 21,180 / 4,710 / 255 |

- **Large transfers**: in write mode, all-reduce, training and vLLM's prefill (reading the prompt) reach 94-99 % of
  real P2P.
- **Two cards on CPU lanes**: the fork now reads across instead, and passes P2P there: all-reduce 10.97 GB/s,
  prefill 25,325 tokens/s ([read or write mode](../nccl.md#read-or-write-mode-chosen-by-the-fork)).
- **Decode is the weak part** (87-97 % of P2P, 95-98 % in read mode). Its all-reduces are a few KiB to 100 KiB, below
  the cut between the two lanes. So they go through system RAM, as with stock NCCL without P2P, while NCCL over real
  P2P moves them with direct loads and stores. Direct mode came after these runs, and with it decode matched P2P
  ([direct mode](#direct-mode-and-the-combined-mode)).

**Result where CUDA P2P is not possible** (the B550's cards), the fork against stock NCCL through system RAM:

| | stock NCCL through system RAM | **this fork** |
|---|---|---|
| all-reduce 256 MiB, V100 + RTX 3090 | 1.85 GB/s | **2.71 GB/s (+46 %)** |
| PyTorch DDP, 25 M-parameter MLP, V100 + RTX 3090, ms per step | 57.3 | **45.5 (1.26x); 40.3 (1.42x) with `CUDA_DEVICE_MAX_CONNECTIONS=1`** |
| all-reduce 256 MiB, RTX 2060 + RTX 3090 | 1.84 GB/s | **2.71 GB/s (+47 %)** |
| PyTorch DDP, the same MLP, RTX 2060 + RTX 3090, ms per step | 59.7 | **42.3 (1.41x)** |
| vLLM, Qwen2.5-1.5B, tensor parallel 2, RTX 2060 + RTX 3090: prefill / decode at batch 32 / one stream, tokens/s | 3,575 / 1,484 / 139 | **4,194 (+17 %) / 1,550 / 139** |
| the same, V100 + RTX 3090 on one split slot, the V100 through volta-forever ([how](../nccl.md#vllm-on-a-tesla-v100-through-volta-forever), [details below](#vllm-on-a-tesla-v100-through-volta-forever)) | 7,048 / 2,210 / 199 | **8,138 (+15.5 %) / 2,372 (+7.4 %) / 199** |
| all-reduce 256 MiB, V100 + RTX 2060 (both on the split slot) | 2.10 GB/s | 2.10 GB/s in write mode; **2.74 (+30 %) with both cards reading**, which the fork now chooses on such a pair |

**Checked:** every result.

- NCCL's results were checked element by element.
- DDP, PyTorch's training across cards, ended on weights bit-identical to stock NCCL with the same buffer size.
- vLLM gave the same answers as stock NCCL (and as real P2P), in its deterministic mode (`VLLM_BATCH_INVARIANT=1`) on
  the RTX 3090s and in matching runs on the RTX 2060 + RTX 3090.
- One process per card and one process for all cards give the same speed.

**On the way:** two cards on CPU ports of one split slot gained nothing in write mode: writes from one port to the
other ran at system RAM's speed there. Reading across did not have that limit, and since the fork chooses it by
itself it gains there too ([read or write mode](../nccl.md#read-or-write-mode-chosen-by-the-fork)).

<a id="vllm-on-a-tesla-v100-through-volta-forever"></a>
## Tesla V100 + RTX 3090: vLLM through volta-forever (prompts 15.5 % faster)

**In short:** vLLM's own builds have no code for a Tesla V100; [volta-forever](../glossary.md#volta-forever) runs
them on one. On a Tesla V100 + RTX 3090, vLLM with the fork then read prompts 15.5 to 15.6 % faster than with stock
NCCL through system RAM, and generated 7.0 to 7.4 % faster with 32 streams at once. One stream stayed at 198-199
tokens per second. The answers were the same.

| Cards and their slots | Driver and software | When |
|---|---|---|
| The Tesla V100 + RTX 3090 of [the B550 above](#one-process-per-gpu), both on CPU ports of the split slot | NVIDIA's closed 580.178.04; volta-forever v0.1.6 (`3acad54`, built from source), one process per card; vLLM 0.34 with its CUDA 13 PyTorch | 2026-11-29 |
| The same machine, driver, model and vLLM | volta-forever's `main` at `2cd5e9b`, the fix of [nbald/volta-forever#27](https://github.com/nbald/volta-forever/issues/27), one process tree ([how](../nccl.md#with-volta-forevers-main-one-process)) | 2026-12-01 |

**Result with volta-forever's `main`, one process tree (2026-12-01).** vLLM's own start with every card through `vf`,
the NCCL given by `VF_AUDIT_MAP` alone, `CUDA_DEVICE_MAX_CONNECTIONS=1`. It is compared with one process per card
(`tools/vllm-volta run`, the V100's through the same build) in the same session. Stock NCCL 2.32.6 and the fork were
both built with CUDA 12 for sm_70 and sm_86. Tokens per second:

| | prefill | decode, batch 32 | decode, one stream | mixed |
|---|---|---|---|---|
| stock NCCL, one process tree, RTX 3090 first (two runs) | 7,115-7,119 | 2,205-2,206 | 199 | 6,726-6,731 |
| stock NCCL, one process tree, the V100 first | 7,118 | 2,197 | 198 | 6,731 |
| stock NCCL, one process per card (two runs) | 7,049-7,058 | 2,202-2,207 | 198-199 | 6,676-6,680 |
| **the fork, one process tree** (two runs) | **8,229-8,232 (+15.6 %)** | **2,358-2,361 (+7.0 %)** | 198 | **7,722-7,723 (+14.8 %)** |
| the fork, one process per card | 8,155 | 2,375 | 198 | 7,657 |

- **What the percentages compare:** the fork against stock NCCL in the same layout.
- **Power:** the fork's runs had VRAMShare's `nvidia-drm` in, which caps the RTX 3090 at 250 W here, as in every fork
  run on this page. Stock NCCL ran at 350 W. One process per card gave stock NCCL the same speed at 250 W on
  2026-11-29.
- **Read mode:** the fork read across in both directions ("reading across 5.50 GB/s: read mode", every rank pulling).
  Its answers were identical to stock NCCL's in the same layout, on all four workloads.
- **No errors:** no kernel refused, no Xid.
- **Answers:** prefill and one-stream answers were the same in all five rows. At batch 32 and in the mixed workload,
  vLLM's own start answers differently from one process per card, and differently again with the V100 first, as it
  did with our patch of v0.1.6. That is its scheduler, not the layer: one process per card with every rank through
  the layer gave the per-card answers.
- **As a server**, `vf vllm serve --tensor-parallel-size 2`: ready in 75 seconds, the same answers as
  `tools/vllm-volta serve`, 2,171 tokens/s for 32 requests at once (`tools/vllm-volta serve`: 2,179).
- **With `VF_AUDIT_MAP` alone** (no `LD_PRELOAD`, no `VLLM_NCCL_SO_PATH`) both ranks loaded the CUDA 12 NCCL: ready
  in 78 seconds, 2,152 tokens/s.
- **With no NCCL setting at all** vLLM loaded its own CUDA 13 NCCL 2.30.7, which volta-forever handed to the driver
  as PTX. The server answered after 870 seconds (the driver compiling), then at the same speed.
- **With the fork**: ready in 51 seconds, the same answers, **2,326 tokens/s for 32 requests at once (+7.1 %)**.

**Result with volta-forever v0.1.6, one process per card (2026-11-29):**

- **Results** (Qwen2.5-1.5B-Instruct, float16, `--attention-backend TRITON_ATTN`, two runs each): the row for this
  pair in [the table above](#one-process-per-gpu), stock NCCL through system RAM against the fork in read mode.
  Prefill +15.5 %, decode at batch 32 +7.4 %, one stream level. The answers of all four workloads were identical.
- **Started by `tools/vllm-volta run`**: the same answers and speed as the processes started by hand (prefill
  7,039-7,052 against 8,157-8,159 tokens/s, decode at batch 32 2,208 against 2,366-2,371).
- **As a server**, `tools/vllm-volta serve`: ready in under a minute and a half, the same answers with both NCCLs. 32
  requests at once generated 2,179 tokens/s with stock NCCL and 2,347 with the fork (+7.7 %).
- **The layer costs nothing in training**: GPT 350M ([training](#training-a-gpt-model-pytorch-ddp)) with the V100's
  rank through volta-forever (PyTorch 2.14.0+cu130) ran within 0.2 % of both ranks native (PyTorch 2.14.1+cu126),
  with stock NCCL (10,541-10,567 against 10,550 tokens/s) and with the fork (12,837-12,839 against 12,833-12,846). A
  deterministic run gave the same weights in all four.

<a id="read-or-write-mode-chosen-by-the-fork"></a>
## RTX 3090s, and a Tesla V100 + RTX 3090 + RTX 2060: read or write mode, chosen by the fork (107 % of P2P on prompts)

**In short:** the fork times both directions and picks one. Either each card writes into the other's memory (write
mode), or each reads what it needs from the other's (read mode). Between two RTX 3090s on CPU lanes it chose read
mode, and vLLM read prompts at 25,320-25,330 tokens per second, 107 % of real CUDA P2P. Generation stayed at 95 to
98 % of P2P. With a card behind the chipset every pair writes, and prompts ran at 98 % of P2P.

| Cards and their slots | Driver |
|---|---|
| X570: three RTX 3090s, two on CPU lanes (x8 + x8) and one behind the chipset (x4) | Ubuntu's 615; the real-P2P runs with the P2P guide's patched driver |
| B550: an RTX 3090 and a Tesla V100 on one split CPU slot (x4 each), an RTX 2060 behind the chipset | NVIDIA's closed 580 |

**Result, vLLM:** vLLM 0.34, Qwen2.5-1.5B-Instruct, tensor parallel 2 on the X570's RTX 3090s, tokens/s, two rounds
each (the real-P2P runs with the P2P guide's patched driver, the same day):

| | real CUDA P2P | stock NCCL through system RAM | the fork, write mode | **the fork, its own choice** | its own choice against P2P |
|---|---|---|---|---|---|
| two cards on CPU lanes (read mode): prefill | 23,615-23,642 | 21,150-21,203 | 22,732-22,990 | **25,320-25,330** | **107 %** |
| the same: decode at batch 32 / one stream | 5,136-5,140 / 262-263 | 4,704-4,717 / 254-256 | 4,738-4,745 / 254-255 | 4,858 / 257-258 | 95 % / 98 % |
| the same: mixed (48 long prompts, 64 tokens out) | 21,138-21,272 | 19,209-19,219 | 20,553-20,604 | **22,526-22,679** | **107 %** |
| one card behind the chipset (write mode): prefill | 19,730-19,756 | 15,028-15,038 | 19,364-19,374 | 19,405-19,440 | 98 % |
| the same: decode at batch 32 / one stream | 4,294-4,303 / 257-258 | 3,482-3,486 / 232-236 | 3,725-3,726 / 232-233 | 3,741-3,746 / 233-235 | 87 % / 91 % |

**Result, all-reduce:** one process per card. All-reduce 256 MiB, GB/s (busbw, nccl-tests' bus bandwidth):

| Machine, cards | stock NCCL through system RAM | the fork, write mode | **the fork, its own choice** | stock NCCL + real CUDA P2P |
|---|---|---|---|---|
| X570, Ubuntu's 615: two RTX 3090s on CPU lanes (x8 + x8) | 7.01 | 8.32 | **10.94-10.99 (read mode)** | 8.87-8.88 |
| X570: an RTX 3090 behind the chipset (x4) + one on CPU lanes | 3.95-4.00 | 6.17 | 6.17 (write mode) | 6.24-6.27 |
| B550, NVIDIA's closed 580: an RTX 3090 and a Tesla V100 on one split CPU slot (x4 each) | 2.13-2.14 | 2.11 | **2.76 (read mode)** | not possible (V100) |
| B550: an RTX 2060 behind the chipset + the RTX 3090 | 1.86-1.89 | 2.70 | 2.70 (write mode) | not possible in this machine |
| B550: the RTX 2060 behind the chipset + the V100 | 1.89-1.92 | 2.69 | 2.69 (write mode) | not possible (V100) |
| X570: all three RTX 3090s | 3.92-3.94 | 6.14-6.15 | 6.16 (write mode; the per-pair choice before: 4.76) | 6.36 (`NCCL_P2P_LEVEL=SYS`) |
| B550: all three cards | 2.11 | 2.05 | 2.05 (write mode; the per-pair choice before: 2.03, at 16 MiB 1.88 against 2.01) | not possible (V100) |

- **Decode stays behind P2P**: its small all-reduces go through system RAM either way; read mode changes only the
  large lane. With P2P on as well, the small lane takes P2P and decode runs at P2P's speed
  ([with real CUDA P2P too](../nccl.md#with-real-cuda-p2p-too-p2p-for-small-calls-read-mode-for-large-ones)).
- **Three cards**: with one card behind a chipset, every pair writes
  ([one mode for all](../nccl.md#read-or-write-mode-chosen-by-the-fork)). GPT 350M training on the X570's three
  RTX 3090s ran at 22,992-23,083 tokens/s, against 20,485-20,682 with the earlier per-pair choice (+12 %) and
  17,558-17,560 with stock NCCL through system RAM (+31 %). On the B550's three cards, GPT 125M ran +2.3 % over the
  per-pair choice.

**Checked:** every result, with one process per card.

- **Answers identical**: in vLLM's batch-invariant mode the fork's answers, on both pairs, were the same as stock
  NCCL's and real P2P's, answer by answer.
- Tested in 59 runs over both machines (one process and one per card, mixed layouts, two and three cards, every
  collective, training), 0 wrong, and in the vLLM and training runs of this page. The one mode for all was tested in
  169 more (both machines, the same layouts and settings), 0 wrong. A collective is NCCL's word for an all-reduce and
  its relatives.

<a id="with-real-cuda-p2p-too-p2p-for-small-calls-read-mode-for-large-ones"></a>
## Three RTX 3090s with CUDA P2P on as well: P2P for small calls, read mode for large ones (level with P2P or faster)

**In short:** with CUDA P2P and the fork both on, two RTX 3090s on CPU lanes read prompts in vLLM at 25,200-25,248
tokens per second, 107 % of stock NCCL over P2P. Generation matched P2P (100-101 %), and GPT training ran at 104 to
106 %. Stock NCCL with `NCCL_P2P_READ_ENABLE=1` was as fast on that pair. With one card behind the chipset the fork
matched P2P (99.4-99.9 %).

| Cards and their slots | Driver and software | When |
|---|---|---|
| Three RTX 3090s on an X570 with a Ryzen 9 5900X: two on CPU lanes (x8 + x8), one behind the chipset (x4) | Ubuntu's kernel, the patched 615.71.09 with VRAMShare's `nvidia-drm`; vLLM 0.34 with Qwen2.5-1.5B (tensor parallel 2, vLLM's custom all-reduce off) | 2026-11-29 |

**Result:** one process per card, the same driver load for every row. vLLM and its model as in the table above,
[train_gpt.py](../../tools/nccl-bench/train_gpt.py) as in [training](#training-a-gpt-model-pytorch-ddp). Two to four
runs each:

| Two cards on CPU lanes (x8 + x8) | stock NCCL, P2P | **the fork: P2P + read mode** | against P2P | stock NCCL, P2P, `NCCL_P2P_READ_ENABLE=1` |
|---|---|---|---|---|
| vLLM prefill, prompt tokens/s | 23,555-23,641 | **25,200-25,248** | **107 %** | 25,124-25,162 |
| vLLM decode at batch 32 / one stream | 5,114-5,152 / 262.8-264.1 | **5,152-5,176 / 263.9-267.2** | **100-101 %** | 5,156-5,168 / 263.3-266.5 |
| vLLM mixed (48 long prompts, 64 tokens out) | 21,025-21,092 | **22,344-22,379** | **106 %** | 22,289-22,291 |
| GPT training 350M / 760M, tokens/s | 20,781-20,891 / 10,318-10,342 | **21,340-21,876 / 10,631-10,964** | **104-106 %** | 21,980-22,035 / 10,955-10,956 |
| all-reduce 1 MiB, µs | 140.7-142.1 | 140.6-141.2 | 100 % | 122.5-123.0 |
| all-reduce 64 / 256 MiB, GB/s (busbw) | 8.86-8.88 / 8.86-8.89 | **10.76-10.77 / 10.98-10.99** | **+21 / +24 %** | 10.49-10.52 / 10.54-10.55 |

| One card behind the chipset (x4) + one on CPU lanes (write mode: P2P in both lanes) | stock NCCL, P2P | the fork | against P2P |
|---|---|---|---|
| vLLM prefill / decode at batch 32 / one stream / mixed | 19,726-19,791 / 4,288-4,317 / 257.2-259.1 / 17,784-17,882 | 19,677-19,743 / 4,282-4,308 / 257.0-258.3 / 17,679-17,767 | 99.4-99.8 % |
| GPT training 350M / 760M | 17,812-17,903 / 8,708-8,793 | 17,728-17,810 / 8,709-8,731 | 99.5-99.9 % |

- **Stock NCCL can read across too**: with `NCCL_P2P_READ_ENABLE=1` the receiving card loads from the sender's
  buffer. NCCL does that by itself only over NVLink. It was level with the fork on the two CPU-lane cards in every
  workload above (within 1 %): on this board the gain over P2P comes from reading instead of writing.
- **But through the chipset** that setting made large all-reduces 43 % slower (3.6 against 6.3 GB/s), and it applies
  to every pair of a job. The fork reads only where its check measured reading faster, and keeps P2P's writes
  elsewhere.

**Checked:**

- **Answers identical** in vLLM's batch-invariant mode, and **weights bit-identical** in the deterministic 125M run
  (stock NCCL over P2P and the fork, both pairs). 104 runs, every result checked (`stale` back to back over both
  lanes, 64 KiB-16 MiB; one process per card and one process; two and three cards; CUDA graphs; all-gather,
  reduce-scatter): 0 wrong.
- Tested on this one machine (an X570 with a Ryzen 9 5900X, three RTX 3090s), for two hours. The tables are from the
  change on the per-pair choice. Commit `3695c41` itself (on the one mode for all) was run again before release: 15
  runs, the same transports, speeds and answers (vLLM prefill 25,155, training 350M 21,857 against P2P's 20,837), 0
  wrong.
- The prebuilt `v2.32.6-drmshare.3` (CUDA 13.5) on the same machine and driver: 17 runs, 0 wrong, all-reduce at
  256 MiB 11.00 GB/s against P2P's 8.87, vLLM prefill 25,208 with the same batch-invariant answers, training 350M
  21,328 against P2P's 20,890, the same deterministic weights.

**Not tested:** any other machine. All of this ran on the one X570.

<a id="training-a-gpt-model-pytorch-ddp"></a>
## Tesla V100 + RTX 3090, RTX 2060 + Tesla V100, RTX 3090s: GPT training with PyTorch DDP (+21 to +26 % without P2P)

**In short:** on pairs CUDA will not connect, a GPT model trained 21 to 26 % faster with the fork than with stock
NCCL through system RAM: +21 % and +23 % on a Tesla V100 + RTX 3090, +26 % on an RTX 2060 + Tesla V100. On two
RTX 3090s on CPU lanes the fork trained at 103-104 % of real CUDA P2P's speed, and at 97-98 % with one card behind
the chipset. Syncing the gradients only every fourth micro-batch shrinks the gain to +11 %.

| Cards and their slots | Driver and software |
|---|---|
| The B550, where CUDA P2P is not possible: a Tesla V100 + RTX 3090 on one split CPU slot, and an RTX 2060 behind the chipset + the V100 | NVIDIA's closed 580, PyTorch 2.14, `CUDA_DEVICE_MAX_CONNECTIONS=1` for every run, stock NCCL's included (it sped stock up by 6 % on the V100 + RTX 3090) |
| The X570's RTX 3090s, where CUDA P2P is possible: two on CPU lanes, or one of them with the card behind the chipset | Ubuntu's 615, PyTorch 2.15; real P2P with the P2P guide's patched driver |

**The benchmark:** [tools/nccl-bench/train_gpt.py](../../tools/nccl-bench/train_gpt.py) trains a GPT-2-style decoder
in plain PyTorch (125M parameters: 12 layers of width 768; 350M: 24 x 1024; 760M: 24 x 1536). It uses 1,024-token
sequences, 4 per card, float16 mixed precision with a GradScaler (the V100 and the RTX 2060 have no bf16), AdamW, DDP
with 25 MiB buckets and synthetic tokens. The figures are training tokens per second over 30 steps after a warm-up,
two runs each. Training moves the most data: every step all-reduces every gradient. The command behind each table:
[tools/nccl-bench](../../tools/nccl-bench/README.md) (`train.sh`).

**Result where CUDA P2P is not possible** (the B550), training tokens per second:

| Cards, model | stock NCCL through system RAM | the fork, write mode | **the fork, read mode** | gain |
|---|---|---|---|---|
| Tesla V100 + RTX 3090 on one split CPU slot, 350M | 10,557-10,662 | 10,664-10,667 | **12,837-12,851** (its own choice: 12,849) | **+21 %** |
| the same, 760M | 4,945-4,946 | 4,990-4,994 | **6,100-6,101** | **+23 %** |
| the same, 350M, 4 micro-batches per step (gradients synced every fourth) | 23,341 | 23,478 | 25,809 | +11 % |
| RTX 2060 behind the chipset + V100, 125M (write mode: a chipset card) | 21,172-21,196 | **26,688-26,698** | | **+26 %** |

**Result where CUDA P2P is possible** (the X570's RTX 3090s), training tokens per second:

| Cards, model | real CUDA P2P | stock NCCL through system RAM | the fork, write mode | **the fork, its own choice** | against P2P |
|---|---|---|---|---|---|
| two cards on CPU lanes (read mode), 350M | 20,839-20,873 | 19,003-19,050 | 19,314-20,058 | **21,190-21,912** | **103 %** |
| the same, 760M | 10,334-10,341 | 9,366-9,375 | 9,626-9,990 | **10,630-10,963** | **104 %** |
| one card behind the chipset (write mode), 350M | 17,831-17,880 | 13,940-14,101 | 17,331-17,469 | 17,335-17,418 | 97 % |
| the same, 760M | 8,737-8,750 | 6,739-6,743 | 8,562-8,568 | 8,543-8,581 | 98 % |

- **Gradient accumulation shrinks the gain**: syncing every fourth micro-batch, the gradients' share of each step
  falls, and so does what any faster transport can win (+11 % instead of +21 %).

**Checked:** **weights bit-identical**. With `--deterministic` (exact attention, deterministic kernels), 125M, every
rank and every route ended on the same weights: stock NCCL, the fork reading and the fork writing on the B550; stock
NCCL, the fork reading and real P2P on the X570.

**On the way:** **with a Tesla V100, set `CUDA_DEVICE_MAX_CONNECTIONS=1`**. Without it the fork in write mode was
slower than stock NCCL on the V100 + RTX 3090 (9,049-9,073 against 9,946-9,954), with it ahead
([what it needs](../nccl.md#what-it-needs-beyond-the-one-process-setup)).

<a id="maxwell-a-gtx-750-ti-with-an-rtx-3090"></a>
## GTX 750 Ti + RTX 3090, a Maxwell card (works, not faster than the RTX 3090 alone)

**In short:** a GTX 750 Ti works with the fork beside an RTX 3090, and the answers are right. It does not make the
RTX 3090 faster: llama.cpp read prompts at 280 tokens per second across the pair, against 1,533 on the RTX 3090
alone. Against stock NCCL the fork was ahead on prompts (280 against 260) and level on generation (16.7). On this
card the `release` ordering gave wrong values twice. `readback`, the default now, gave none.

| Cards and their slots | Driver and software | When |
|---|---|---|
| GTX 750 Ti (GM107, Maxwell, 2 GB, 256 MB [window](../glossary.md#bar1-the-memory-window)) in a PCIe 3.0 x4 chipset slot + RTX 3090 (PCIe 4.0 x16) | NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm` ([copies.md](copies.md#gtx-750-ti--rtx-3090-maxwell--ampere-no-v100)); the fork built with Ubuntu's CUDA 12.4 for `compute_50` + `sm_86` | 2026-11-27 |

**Result, llama.cpp:** llama.cpp's CUDA backend runs across the pair (llama.cpp-vramshare, `-sm tensor`). It is
slow, though: the 750 Ti's compute holds every step back.

| Qwen3.8-27B UD-Q3_K_XL, tokens/s | RTX 3090 alone | 750 Ti + 3090, NCCL | 750 Ti + 3090, this fork |
|---|---|---|---|
| llama-bench, prompt 512 / generation | 1,533 / 47.2 | 260 / 16.7 | 280 / 16.7 |
| llama-server, MTP 3 | 79.3 | 19.0 | 19.0 |
| llama-server, DFlash2 draft | 98.3 | 22.5 | 22.5 |

A coverage result: a Maxwell card works with the fork, it does not make a 3090 faster.

**Result, all-reduce:** the transport comes up on the Maxwell card
(`VRAMShare: CUDA device 0 = Vulkan NVIDIA GeForce GTX 750 Ti`, connections `via VRAM`). `all_reduce_perf`, every
result checked, 0 wrong:

| | 8 B | 2 MiB | 8 MiB | 128 MiB |
|---|---|---|---|---|
| NCCL (shared memory in system RAM) | 13.7 µs | 1.75 GB/s | 1.82 GB/s | 1.85 GB/s |
| **this fork, two lanes** | 13.5 µs | **2.24 GB/s** | **2.62 GB/s** | **2.66 GB/s** |
| this fork, every all-reduce card to card | 122.7 µs | 2.37 GB/s | 2.62 GB/s | 2.66 GB/s |

The same as the V100 + RTX 3090 in that slot: the slot is the ceiling.

**Checked:**

- Qwen3-0.6B: perplexity identical through the fork and through stock NCCL, chunk for chunk.
- Qwen3.8-27B UD-Q3_K_XL split 1:23 with MTP and DFlash2 drafting: every answer identical through the fork and
  through stock NCCL.

**On the way:**

- **`release` (the default then) was not safe on this card.** The back-to-back test with every all-reduce card to
  card (`stale_test`, fresh process each run, 3000 per size) gave, with `release`, **wrong values twice in about 50
  runs**: 64 and 1,152 elements, each time at 64 KiB, the first all-reduces of a fresh connection, in the 750 Ti's
  results. With **`readback`, 0 wrong in 48 runs** (over 480,000 all-reduces, 59 billion elements checked).
- The cause is not known (the 750 Ti's writes through its window seen out of order?). The V100 + RTX 3090 never
  showed it ([above](#tesla-v100--rtx-3090-all-reduce-and-llamacpp)). This and the slow-link failures made
  `readback` the default
  ([safe by default](../nccl-reference.md#safe-by-default-every-pair-checked-readback-everywhere)).
- **Use `-ub 512`**: at 2048 the 750 Ti's 2 GB runs out.
- **Building the test**: NCCL builds for sm_50. nccl-tests' all-to-all test needs sm_60 and up, so build
  `all_reduce_perf` alone: `make -C src MPI=0 ... ../build/all_reduce_perf`.

<a id="three-rtx-3090s-on-driver-615-a-four-hour-stress"></a>
## Three RTX 3090s on driver 615: a four-hour stress (no failure, prompts 22 % faster)

**In short:** three RTX 3090s ran llama.cpp through the fork for 4 h 12 min without a failure. With the two lanes,
every answer matched stock NCCL's byte for byte. Prompts on the 27B model ran at 1,814 tokens per second against
1,492 with stock NCCL (+22 %), which is 96 % of real CUDA P2P on the same cards. Generation was the same as with
stock NCCL.

| Cards and their slots | Driver | When |
|---|---|---|
| Three RTX 3090s: one in a PCIe 4.0 x4 chipset slot, two on PCIe 4.0 x8 CPU lanes, 250 W caps | Ubuntu's stock `nvidia.ko` 615.71.09 with VRAMShare's 615 `nvidia-drm` ([dmabuf-615.md](../dmabuf-615.md)), no CUDA P2P | 2026-11-27 |

This was the fork's first run beyond two cards, and its first on driver 615.

**Result:** NCCL builds a ring 0 -> 1 -> 2 -> 0 `via VRAM`, the chipset card included. llama.cpp-vramshare ran with
Qwen3.8-27B Q8_0 and Qwen3.8-Flash-Next IQ3_S: `llama-server` sessions of six requests (one of them an 8,000-token
prompt), temperature 0, every answer compared byte for byte, for 4 h 12 min:

| Setting | Sessions | Generation, tokens/s | Answers vs stock NCCL |
|---|---|---|---|
| 27B, MTP 3 (its own nextn layer), two lanes | 11 | 85.1-85.5 | **132 of 132 identical** |
| 27B, plain, two lanes | 11 | 49.8-50.0 | **132 of 132 identical** |
| 27B, DFlash2 draft (7 tokens), tensor split, two lanes | 10 | 89.4-89.6 | identical (control) |
| Flash-Next, plain, two lanes | 12 | 70.1-70.2 | **144 of 144 identical** |
| Flash-Next, DFlash2 draft (3), tensor split, two lanes | 12 | 114.0-114.2 | **144 of 144 identical** |
| every all-reduce card to card (both models) | 23 | 43.8-46.5 | differ (see below) |

- **Speed**: 27B prompts (`llama-bench -sm tensor -ub 2048`) ran at **1,814 tokens/s against 1,492 with stock NCCL
  (+22 %)**. That is 96 % of real CUDA P2P on the same cards (1,880-1,891). Generation was the same as stock (51.3:
  the shared-memory lane). Long prompts in the server ran +16-18 % on the 27B and +6-7 % on Flash-Next, a mixture of
  experts with less all-reduce per token of compute.
- **Every all-reduce card to card** (`NCCL_SHM_DISABLE=1 NCCL_NET_DISABLE_INTRA=1 NCCL_PROTO=Simple`) costs 37-46 %
  of generation (the copy engine's latency per small transfer), so keep the two lanes on three cards too. Its answers
  differ from stock NCCL's default, yet are identical to stock NCCL forced to the same Simple protocol (6 of 6 on each
  model). The protocol sums in another order; the data arrives intact.

**Checked:**

- **No failure** in 95 sessions (the 96th was the DFlash2 attempt before the draft fix below), no hang, nothing in
  the kernel log (Xid, PCIe errors, `nvidia-drm` errors, GSP timeouts). Every session repeated its setting's first
  answers byte for byte (1,140 answers).
- **The back-to-back test** (`stale_test` for N cards, every element of every all-reduce checked on the card, card to
  card 64 KiB-4 MiB and the two lanes 1-16 MiB, f32 and bf16): about 1.66 million all-reduces, 6.37 trillion
  elements, **0 wrong**. Perplexity over 16 chunks identical to stock NCCL chunk for chunk, both models.

**On the way:** **DFlash2 with `-sm tensor`** needs a draft with its own token embeddings and output head. A draft
without them borrows the target's, which tensor split cuts by vocabulary across the cards, and llama.cpp aborts
(`ggml-backend-meta.cpp:578`). [`scripts/dflash_add_head.py`](../../scripts/dflash_add_head.py) copies the two
tensors from the target into the draft (pure Python, byte for byte). Then run the draft on one card (`-devd CUDA1`)
with `LLAMA_DFLASH_DEV=0` (the target's hidden states reach the draft by copies through system RAM).

<a id="the-v100--rtx-3090-with-the-slots-swapped"></a>
## Tesla V100 + RTX 3090 with the slots swapped: the V100 in the x16 slot (the fork's lead shrinks to 5 % or less)

**In short:** with a Tesla V100 and a GeForce card, put the V100 in the x16 slot if you can, and use stock NCCL. With
the V100 there, every route through system RAM got 22 to 37 % faster on prompts, and the fork's lead over stock NCCL
shrank from +29 % to +5 % or less. The fork pays off when the slower card has to sit behind the narrow link.

The numbers [above](#tesla-v100--rtx-3090-all-reduce-and-llamacpp) for this pair are with the V100 in the PCIe 3.0 x4
chipset slot and the RTX 3090 in the x16 CPU slot. A reader asked for the other way round:

| Cards and their slots | Software |
|---|---|
| The RTX 3090 in the chipset slot, the Tesla V100 in the CPU slot (PCIe 3.0 x16) | the same scripts, builds and settings |

**Result:** Qwen3.8-27B Q8_0, tokens/s, prompt 2048 / generation, in both layouts:

![Tesla V100 + RTX 3090, llama.cpp routes in both slot layouts (prompt 2048 / generation, tokens/s). V100 x4 and RTX 3090 x16 against RTX 3090 x4 and V100 x16: 1 Vulkan through host RAM 347 / 27.9 against 474 / 30.2; 2 Vulkan + VRAMShare 412 / 28.9 against 388 / 30.3; 3 CUDA, llama.cpp's own all-reduce 647 / 34.7 against 787 / 36.2; 4 CUDA + NCCL 720 / 33.2 against 878 / 35.2; 5 CUDA + this fork 932 / 33.1 against 926 / 35.2; 6 llama.cpp-vramshare's changes with NCCL, -ts 3/1, 974-984 / 33.8 against 992-1,037 / 31.6; 7 the same with this fork 1,017-1,028 / 33.7 against 1,033-1,040 / 31.6; 8 the changes at -ts 3/2 925 / 37.3 against 1,035-1,040 / 36.2](../assets/llama-routes-v100-3090-swapped.png)

- **Every route through system RAM gains** (+22-37 % on prompts): the V100, the slower card, now moves its data over
  x16. Routes that copy card to card still cross the RTX 3090's x4 link, so they gain nothing, and **this fork's lead
  over stock NCCL shrinks from +29 % to +5 % or less**.
- **Best in this layout: llama.cpp-vramshare's changes with stock NCCL at `-ts 3/2`, about 1,038 / 36.2**, one
  setting for prompts and chat.

**Checked:** perplexity: the fork identical to stock NCCL chunk for chunk, in both layouts.

<a id="three-generations-a-v100-a-gtx-1650-super-and-an-rtx-3090"></a>
## Tesla V100 + GTX 1650 SUPER + RTX 3090: three generations in one machine (works, not faster)

**In short:** three cards of three generations ran one model together, with the right answers, but the third card
only cost speed. With two of the cards behind the chipset the fork cannot run all three: use stock NCCL there. On the
Tesla V100 + GTX 1650 SUPER pair the fork read prompts 32 % faster than stock NCCL (105 against 80 tokens per
second), and far slower than the V100 alone (715). With every card on its own CPU link the fork ran one ring over all
three, and was slower than stock NCCL (405 against 460).

| Cards and their slots | Driver and software | When |
|---|---|---|
| A Tesla V100 (Volta) in the CPU slot (PCIe 3.0 x16), an RTX 3090 (Ampere) in the chipset's x16-size slot (PCIe 3.0 x4), and a GTX 1650 SUPER (Turing, TU116, 4 GB) on a USB-cable x1 riser in a chipset x1 slot, held at 2.5 GT/s ([troubleshooting](../troubleshooting.md#a-card-on-a-pcie-x1-riser-falls-off-the-bus-xid-79-when-the-driver-starts-it)), so about 0.25 GB/s each way | NVIDIA's closed 580.178.04 with VRAMShare's `nvidia-drm`; built with Ubuntu's CUDA 12.4 for `sm_70;75;86` | 2026-11-27 |
| The same three cards on a bifurcation splitter in the CPU slot (x16 -> 4 x x4, Gen 3; the board's lane setting x4x4x4x4 and its speed Gen3): each card on its own CPU port at PCIe 3.0 x4, nothing behind the chipset | the same | the same day |

**The first layout: the fork cannot run all three.** NCCL's ring on three cards uses every pair, and the RTX 3090
and the GTX 1650 SUPER, both behind the chipset, cannot reach each other at all
([troubleshooting](../troubleshooting.md#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives)). With
all three cards, use stock NCCL (shared memory in system RAM), which never needs one card to reach another.

**Result on the Tesla V100 + GTX 1650 SUPER pair** (both reached through the CPU; `CUDA_VISIBLE_DEVICES` hiding the
3090). llama.cpp-vramshare, Qwen3.8-27B UD-Q3_K_XL split 1:11 (the 1650 SUPER's 4 GB):

| Tokens/s, prompt 2048 / generation | V100 alone | V100 + 1650 SUPER, NCCL | V100 + 1650 SUPER, this fork |
|---|---|---|---|
| llama-bench | 715 / 33.9 | 80 / 21.5 | **105 / 21.5** |
| llama-server, MTP 3 | | 19.9 | 19.9 |
| llama-server, DFlash2 draft | | 23.5 | 23.4 |

The fork is 32 % ahead of stock NCCL on prompts, but any split over a 0.25 GB/s riser is far slower than the V100
alone: like the GTX 750 Ti, a coverage result.

**Checked on the pair:**

- The transport comes up (`VRAMShare: CUDA device 0 = Vulkan NVIDIA GeForce GTX 1650 SUPER`, connections `via VRAM`).
- With `NCCL_VRAMSHARE_ORDER=readback` and `NCCL_VRAMSHARE_SPLIT_BYTES=4194304`: the back-to-back test card to card
  (64 KiB-4 MiB x 3,000) and through the two lanes (4-16 MiB x 300), f32 and bf16, **0 wrong**.
- `all_reduce_perf` with every result checked, 0 wrong (0.13 GB/s for stock NCCL, 0.18-0.19 GB/s for the fork: the
  riser's limit).
- Perplexity **identical** to stock NCCL chunk for chunk. `llama-server` with MTP 3 and with a DFlash2 draft,
  **every answer identical** to stock NCCL (5 of 5 each, with the same drafted and accepted counts).

**On the way, on the pair:** **`release` ordering let wrong values through on every run**: up to 6.5 % of the
elements at 64-256 KiB, on both cards. **`readback`: 0 wrong** in every check above. A likely reason is the slow link,
which widens the gap between the data landing and the "data ready" mark; the V100 + RTX 3090 at x4 never showed it.

**Result with all three generations in one llama.cpp process** (stock NCCL through system RAM for CUDA, system RAM
for Vulkan; the RTX 3090 at its stock 350 W), Qwen3.8-27B Q8_0, tokens/s, prompt 2048 / generation:

| Route | RTX 3090 + V100 | RTX 3090 + GTX 1650 SUPER + V100 |
|---|---|---|
| CUDA + NCCL, tensor split (`-ts 12/15`, `12/1/15`) | 844 / 33.1 | 75 / 19.1 |
| CUDA, layer split | 1,268 / 25.3 | 558 / 22.9 |
| Vulkan through system RAM, tensor split | 441 / 29.0 | 47 / 13.2 |
| Vulkan, layer split | | 468 / 9.0 |

It runs, and the answers hold: perplexity over 8 chunks 5.9998 on three cards against 5.9984 on two (CUDA; another
order of summing), 6.0008 on Vulkan. Nothing in the kernel log. The third card only costs speed here, because every
all-reduce waits for its 0.25 GB/s riser. An outside report on an Intel board found three cards slower than two as
well.

**Result with the same three cards on CPU lanes: one ring across three generations** (with the other sets, GTX 1070
Ti or GTX 750 Ti + RTX 3090 + V100, and a ring over four generations, in
[three-generations.md](three-generations.md)). The same day the board was rebuilt with the splitter of the second row
above. Now every pair reaches every other (memory sharing 3.30 GB/s each way, all six directions at once 196 GB
checked, 0 wrong), and the fork builds one ring over Turing, Ampere and Volta
(`VRAMShare: CUDA device 0 = Vulkan NVIDIA GeForce GTX 1650 SUPER`, `1 = ... RTX 3090`, `2 = Tesla V100`, six
connections `via VRAM`):

- **Correct**: the back-to-back test card to card and through the two lanes, f32 and bf16, 0 wrong.
  `all_reduce_perf` over three cards, every result checked, 0 wrong. Perplexity identical to stock NCCL chunk for
  chunk. `llama-server` with MTP 3 and with the DFlash2 draft, every answer identical (5 of 5 each).
- **`release` held here too** (0 wrong, 3,000 all-reduces per size): on the slow riser it failed, at x4 it did not.
- **But not faster**: with every card on its own CPU link, NCCL's route through system RAM is the better one.

  | Qwen3.8-27B Q8_0, tokens/s, prompt 2048 / generation | stock NCCL | this fork |
  |---|---|---|
  | `all_reduce_perf`, three cards, 8-128 MiB | 2.33-2.38 GB/s | 1.51-1.54 GB/s (`readback` or `release`) |
  | RTX 3090 + V100 | 838 / 32.2 | 857 / 32.1 |
  | all three | **460 / 30.8** | 405 / 30.8 |

  One pair alone copies at 3.30 GB/s, but in a ring every card sends and receives at once, and all the card-to-card
  traffic turns at the CPU (about 1.5 GB/s per card here), while each card's own x4 link to system RAM carries the
  shared-memory route at 2.4. **The fork pays off where a card's path to system RAM is the bottleneck** (a card in a
  chipset slot: +29 % on the V100 + RTX 3090), **not when every card has CPU lanes**: measure both on your machine.

**Since then:** two later changes moved that last line. The fork can read across instead of writing, and two cards on
CPU lanes gained that way ([read or write mode](#read-or-write-mode-chosen-by-the-fork)). A mix of both routes put
the fork ahead on four cards ([both routes at once](#both-routes-at-once-on-cpu-lanes)). This page has no later run
of this three-card ring.

<a id="the-pair-check-and-readback-tests"></a>
## GTX 1070 Ti + RTX 2060 + RTX 3090 + Tesla V100: the pair check and `readback`, tested (0 wrong)

**In short:** the fork checks every pair of cards before it uses it. A pair that cannot reach each other now goes
through system RAM, with right results, where it used to give an error or wrong results. With one slow link in the
machine the `release` ordering gave up to 175,296 wrong elements, and the default `readback` gave 0. `readback` costs
little: llama.cpp read prompts at 856-857 tokens per second with it, against 861-862 with `release` (0.5 % less).

| Cards and their slots | Driver |
|---|---|
| Four cards in one machine: a GTX 1070 Ti (Pascal) behind the B550 chipset (PCIe 3.0 x4), and an RTX 2060 (Turing), an RTX 3090 (Ampere) and a Tesla V100 (Volta) on a bifurcation splitter's CPU ports (PCIe 3.0 x4 each) | NVIDIA's closed 580.178.04 |

**Result:**

- **The check** ran on the four pairs NCCL's ring connects, writes and read-backs both ways. All passed. It adds
  about 0.15 s per pair to the start.
- **The fallback**, with one pair refused on purpose (`NCCL_VRAMSHARE_TEST_REFUSE`, a test setting): that pair's two
  connections went `via SHM/direct`, the other six `via VRAM`, 0 wrong. With every pair refused for real (VRAMShare's
  option switched off, so no card can import another's memory): the warning names the cause, everything goes through
  system RAM at stock NCCL's speed, 0 wrong. Before this change the first was a hard error at the first large
  all-reduce, and a pair behind one chipset gave wrong results without any error.
- **Why `readback` for every pair.** `release` goes wrong whenever any link that carries peer writes is slow, also on
  pairs whose own links are fast. With the RTX 2060's port held at 2.5 GT/s and every other link at 8 GT/s, all
  card to card, 64 KiB-4 MiB x 3,000, f32:

  | Orderings | Wrong elements |
  |---|---|
  | four cards, `readback` on the 2060's two pairs, `release` on the other two | 175,296 / 90,144 / 114,204 (3 runs) |
  | four cards, `readback` on every pair | **0 / 0 / 0** |
  | RTX 3090 + V100 (both at 8 GT/s), `release`, while another program sends through the slow port | **25,376** |
  | the same RTX 3090 + V100, `release`, alone | 0 |
  | RTX 2060 + RTX 3090 (the slow pair), `release` / `readback` | 10 of 10 short runs wrong / 0 |

  A program cannot see what other programs send through the machine, so no check inside the fork can make `release`
  safe. Use it only where every card's link runs at 8 GT/s and x4 or wider and nothing sends through a slower one;
  with `release` set on a pair whose own link is slow, the fork warns.
- **What `readback` costs**: little. RTX 3090 + V100 on CPU lanes (x4 each), Qwen3.8-27B Q8_0, prompt 2048, tokens/s,
  2 rounds: stock NCCL 819-831, the fork with `release` 861-862, with `readback` 856-857 (0.5 % less); generation 32.2
  with every route. `all_reduce_perf` was the same for both orderings (2.07-2.08 GB/s at 128 MiB). The 4 bytes read
  back per step are far from what stopped a V100 behind a chipset (bursts of 1 MiB:
  [troubleshooting](../troubleshooting.md#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory)).
- **Links between bursts**: a GeForce card runs its link at 2.5 GT/s when idle. With a program running, the links in
  use stayed at 8 GT/s through 3-second pauses (sampled four times a second), and `release` held across them
  (0 wrong): an idle card's slow link only matters once it carries traffic.

<a id="both-routes-at-once-on-cpu-lanes"></a>
## GTX 1070 Ti + RTX 2060 + RTX 3090 + Tesla V100: both routes at once on CPU lanes (prompts 5-6 % faster)

**In short:** on these four cards the card-to-card route alone was slower than stock NCCL: llama.cpp read prompts at
544-545 tokens per second against 621-624. Sending one channel in four card to card and three through system RAM put
the fork ahead, at 657-658 (+6 %). On the RTX 3090 + Tesla V100 pair the same mix gave 869-872 against 821-831
(+5 %). Generation was the same on every route.

**The machine:** the same four cards as [above](#the-pair-check-and-readback-tests) (GTX 1070 Ti, RTX 2060, RTX 3090,
V100, PCIe 3.0 x4 each).

**Result:**

- llama.cpp-vramshare, Qwen3.8-27B Q8_0, `-sm tensor -ub 2048`, prompt 2048 tokens/s (2 rounds); generation was the
  same on every route (20.1-20.6 on four power-capped cards, 32.1-32.3 on the pair):

  | | four cards (`-ts 4/3/16/23`, power-capped) | RTX 3090 + V100 (`-ts 12/15`) |
  |---|---|---|
  | stock NCCL | 621-624 | 821-831 |
  | stock NCCL, four channels | 644 | 824 |
  | the fork, card to card only | 544-545 | 856-861 |
  | **the fork, mix `1:3`, four channels** | **657-658 (+6 % over stock)** | **869-872 (+5 %)** |

- `all_reduce_perf` at 128 MiB, GB/s (busbw):

  | | four cards | RTX 3090 + V100 |
  |---|---|---|
  | stock NCCL | 2.10 | 2.07-2.14 |
  | stock NCCL, `NCCL_MIN_NCHANNELS=4 NCCL_MAX_NCHANNELS=4` | 2.14 | 2.21 |
  | the fork, card to card only | 1.43 | 2.08 |
  | the fork, mix `1:1` (two channels) | 1.92 | 2.17 |
  | **the fork, mix `1:3` with four channels** | **2.15** | **2.24** |
  | the fork, mix `3:1` with four channels | 1.64 | 2.06 |

- **The card-to-card route is bandwidth-bound here, not latency-bound**: NCCL's buffer size (4-16 MiB, so fewer
  copies and fewer start costs) and channel count (1-4) changed nothing (four cards 1.42-1.45 GB/s, two 2.06-2.11).

**Checked:** every result.

- **Correct**: the back-to-back test through the mix on four cards, 4-32 MiB x 300, f32 and bf16, 0 wrong; perplexity
  identical chunk for chunk to stock NCCL **with four channels** (6.0012; with two channels both give 5.9937: four
  channels sum in another order, in stock NCCL too).

<a id="two-rtx-3090s-with-cuda-p2p-vllms-own-all-reduce-against-the-fork-keep-vllms-own-all-reduce-on"></a>
## Two RTX 3090s with CUDA P2P: vLLM's own all-reduce against the fork (keep vLLM's own all-reduce on)

**In short:** on two identical cards with CUDA P2P, vLLM's own all-reduce is what makes vLLM fast: 26-37 % faster
generation than with P2P off, where NCCL's P2P alone gave 5-13 %. The released fork under it changed nothing, and in
its place, carrying every sum, the fork was 5-21 % slower. Leave vLLM's default on such a pair; the fork is for cards
CUDA will not pair, where vLLM's own all-reduce cannot run.

| | |
|---|---|
| Cards | two RTX 3090 24 GB, each on the CPU's lanes at PCIe 4.0 x8; a third RTX 3090 behind the chipset not used |
| Board | X570, Ryzen 9 5900X |
| Software | the P2P guide's patched driver 615.71.09 (CUDA P2P on), vLLM 0.34.0 with its own NCCL 2.30.7, release `v2.32.7-vramshare.2` (the CUDA 13.5 archive), Qwen2.5-1.5B-Instruct in bfloat16, tensor parallel 2, CUDA graphs, prefix caching off |
| Who, when | our second test machine, 2026-12-02 |

**Result:** tokens per second, the median of three starts with four timed rounds each, the order rotated between
starts ([the script](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/benchmarks/vllm/batched.py)).
Generating: 256 tokens for each of 1 to 256 chats at once; reading prompts: 64 different prompts of 1,024 tokens.

| | P2P off | NCCL's P2P | vLLM's own all-reduce (vLLM's default) | the fork under it | the fork instead of it |
|---|---|---|---|---|---|
| Generating, 1 chat | 219 | 230 | **299** | 298 | 286 |
| 8 chats | 1,288 | 1,371 | **1,750** | 1,749 | 1,594 |
| 32 chats | 4,405 | 4,894 | **6,050** | 6,057 | 5,049 |
| 64 chats | 7,175 | 7,797 | **9,795** | 9,787 | 7,747 |
| 128 chats | 9,101 | 10,272 | **11,835** | 11,859 | 10,216 |
| 256 chats | 10,808 | 12,162 | **13,610** | 13,600 | 12,108 |
| Reading prompts | 21,166 | 23,677 | **23,750** | 23,778 | 23,719 |

- P2P off, NCCL's P2P and vLLM's own all-reduce come from one run of three starts each, the fork's two columns from
  a second run with vLLM's own all-reduce again. Its column is the mean of both runs' medians, which agreed within
  0.1 %.
  "P2P off" is `NCCL_P2P_DISABLE=1` with vLLM's own all-reduce off: what a stock driver gives.
- **The fork under vLLM's own all-reduce: level** (within 0.3 % at every size). vLLM's kernel carries the sums the
  fork would speed up.
- **The fork instead of it: 4.5 % slower for one chat, 9-21 % at 8-256 chats**, prompts level. The fork's
  [direct mode](../nccl.md#direct-mode-small-calls-card-to-card-too) and read mode were not set; they are for cards
  CUDA will not pair.
- No [Xid](../glossary.md#xid) in the kernel log. vLLM's own all-reduce ran clean in every start, about 30 on this pair
  that day, prompts of 1,024 tokens included (on the P2P guide's test rig, a different board with a card behind the
  chipset, this kernel reset the machine:
  [troubleshooting](../troubleshooting.md#the-machine-resets-data-fabric-sync-flood)).

**On the way:** nothing failed.

**Not tested:** the RTX 3090 behind the chipset with vLLM's own all-reduce; a larger model; `vllm serve` with its web
server; the fork's direct mode on this pair under vLLM; other boards.

## Two Tesla P40s on two CPU sockets of an X99 server (works, slower than system RAM)

**In short:** VRAMShare works between two cards on different CPUs of a dual-socket X99, and every result is right. But
it is much slower there than NCCL through [system RAM](../glossary.md#system-ram): llama.cpp read prompts at less than a
third of the speed. These older Intel server CPUs pass data between a card on one CPU and a card on the other very
slowly, so the fork now keeps such a pair on system RAM by itself
([troubleshooting](../troubleshooting.md#two-cards-on-two-cpu-sockets-slower-than-system-ram)).

| | |
|---|---|
| Cards | two Tesla P40 24 GB, each in a CPU-wired PCIe 3.0 x16 slot of a different CPU |
| Board | a dual-socket X99 board, two Xeon E5 v3 / v4 |
| Software | driver 580.178.04 (NVIDIA's closed modules), Ubuntu 26.04, kernel 7.0; VRAMShare's `nvidia-drm` loaded by hand, the stock one put back afterwards; the NCCL fork |
| Who, when | an outside report, [issue 2](https://github.com/Cinderella-Man/vramshare/issues/2), 2026-12-03 |

**Result** (two runs per setup):

| | stock NCCL (through system RAM) | the NCCL fork (VRAMShare) | |
|---|---|---|---|
| copy between the cards, 64 MiB | 11.4 GB/s | 0.30 GB/s written into the other card, 0.95 GB/s read from it | 12-38 times slower |
| copy of 4 bytes | 6.9-7.4 µs | 0.73-0.78 µs | 9 times faster |
| NCCL all-reduce, average bus bandwidth | 1.84 GB/s (4.4 at 256 MiB) | 0.19 GB/s in direct mode, 0.47 with the copy engine only (0.30 at 256 MiB) | 4-10 times slower |
| llama.cpp, Qwen3 8B Q4_K_M, `-sm tensor`, prompt of 2,048 tokens | 1,320 tokens/s | 384 tokens/s | **-71 %** |
| the same, generation of 128 tokens | 71.0 tokens/s | 46.8 tokens/s | **-34 %** |

Every copy and every all-reduce was checked, and the perplexity was identical (9.3823, every chunk). The dma-buf
import worked both ways, and a stale-buffer soak passed. No machine-check error, no Xid.

**Why:** CUDA P2P forced across four Xeon E7 v4 CPUs of an HP DL580, with the P2P guide's patched driver, measured the
same: 0.24 GB/s writing into the other card, 1.3 GB/s reading. NVIDIA's own driver refuses CUDA P2P between cards
under two different CPUs of these generations (`TNS` in `nvidia-smi topo -p2p r`). The fork's pair check now refuses
such a pair with the same test and names both cards' root ports in its log (release `.4`).
`NCCL_VRAMSHARE_CROSS_SOCKET=1` takes the pair anyway.

**On the way:** nothing failed; the slowness is the finding.

**Not tested:** both cards on the same CPU of this board (where VRAMShare should help, as on one-CPU boards), the
fork's refusal on a real two-socket machine (it was checked on a made-up two-socket layout around three RTX 3090s),
newer Xeons (Xeon Scalable, linked by UPI) and two-socket AMD EPYC boards.
