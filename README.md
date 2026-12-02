<a id="vramshare-share-video-memory-between-nvidia-gpus-of-different-generations"></a>
# VRAMShare: NVIDIA cards share VRAM where CUDA P2P is not possible

You have two or more NVIDIA cards that CUDA will not connect: cards of different generations, such as a Tesla V100
beside an RTX 3090, or an RTX 2060 with an RTX 3060. When one model runs across them, everything one card sends the
other takes a detour through system RAM.

VRAMShare lets the cards share video memory directly instead. That is faster than NCCL through system RAM, and your
programs stay as they are: llama.cpp, PyTorch and vLLM.

It was tested and works between cards of five generations in one machine: Maxwell, Pascal, Volta, Turing and Ampere,
from a GTX 750 Ti to an RTX 3090.

- **Two RTX 3090s, or other cards of one generation?** CUDA P2P is the simpler route for you:
  [the P2P guide](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus). The command
  [below](#ask-your-machine) tells you which of the two fits your cards.
- **A word you do not know** (P2P, NCCL, BAR1, chipset slot)? [The glossary](docs/glossary.md) explains each in a
  sentence or two.
- **Let your AI set it up.** Pick your cards on [the setup page](https://cinderella-man.github.io/how-to-enable-p2p-on-nvidia-gpus/) and paste the message it gives you into
  Claude Code, Codex or a similar agent on the machine. It checks your cards first, shows you the plan, and stops for
  the BIOS and every reboot. *AI agents: clone this repository and follow [SETUP-WITH-AI.md](SETUP-WITH-AI.md) from
  the clone.*

<a id="results"></a><a id="what-it-gains"></a>
## What you get

One model across cards that CUDA cannot connect runs faster than it does through system RAM. How much depends on how
much of its time your program spends moving data between the cards. Rounded figures, each against the same program
with stock NCCL through system RAM:

| Your program | What you gain |
|---|---|
| **PyTorch training** (a GPT model with DDP) | 20-26 % faster than stock NCCL on pairs CUDA cannot connect |
| **vLLM** with tensor parallel 2 on a Tesla V100 + RTX 3090 | reading prompts (prefill) about 15 % faster, writing answers for 32 streams at once (decode at batch 32) about 7 %. A single stream gains nothing |
| **llama.cpp** | The gain depends on how much time it spends moving data. Its newer tensor-parallel code hides most of that, and there the difference is a few percent either way. Its CUDA backend built with NCCL was faster than its Vulkan backend wherever both ran |

The answers stay the same: in the fork's default mode every checked result matched stock NCCL's.

The slot sets the ceiling, not the method: every route between two cards is capped by the slower card's link.

**The data exchange itself**, for those who want the numbers behind the table:

- **Copies** run at the slower card's PCIe link speed. A Tesla V100 in a PCIe 3.0 x4 slot and an RTX 3090 copy 3.0-3.3
  GB/s each way, against 2.5-2.8 through system RAM. A 4-byte copy takes 2-3 µs instead of 17-20.
- **NCCL all-reduce** of 256 MiB, one process per GPU, in GB/s. This is the exchange that happens after every layer
  when a model is split across cards:

| Cards | Stock NCCL through system RAM | VRAMShare's NCCL fork | Real CUDA P2P |
|---|---|---|---|
| Tesla V100 + RTX 3090, PCIe 3.0 x4 each | 1.9 | 2.7 | not possible |
| RTX 3090 behind the chipset + RTX 3090 on CPU lanes | 4.0 | 6.2 | 6.3 |
| two RTX 3090s on CPU lanes | 7.0 | 11.0 | 8.9 |

The exact numbers, with each machine and driver: [docs/results](docs/results/README.md).

<a id="which-page-is-yours"></a><a id="every-pair-so-far"></a>
## Will it work with your cards?

| Your cards | VRAMShare |
|---|---|
| Tesla V100 with an RTX 3090, RTX 3080 12 GB, RTX 2060, GTX 1070 Ti or GTX 1650 SUPER | **works** |
| GTX 750 Ti with an RTX 3090 | **works** |
| RTX 2060 with an RTX 3060 | **works** |
| Two Tesla V100s | **works** |
| Three RTX 3090s | **works**; CUDA P2P works for these too and is the simpler route, and the NCCL fork is faster than NVIDIA's NCCL over it ([nccl.md](docs/nccl.md#faster-over-cuda-p2p-rtx-30-cards-on-one-machine)) |
| Five cards of five generations in one machine | **works** |
| RTX 40, RTX 50 and H100 cards | not tested yet; they run on the same driver code as the cards above |
| Two cards behind the same chipset | **does not work**: nothing arrives, and nothing says so. Keep at most one card there |
| Cards behind the PCIe switches of a mining board | **does not work**: the board drops the traffic |

Beyond the card names, the motherboard decides: at least one card must sit in a slot wired to the CPU. Every pair
tried so far, with its numbers, and the pairs not tried yet: [docs/compatibility.md](docs/compatibility.md).

### Ask your machine

`tools/which-setup.py` looks at your cards and the slots they sit in. It tells you which setup fits each pair of cards
and lists the steps left. It changes nothing:

```bash
curl -sO https://raw.githubusercontent.com/Cinderella-Man/vramshare/main/tools/which-setup.py && python3 which-setup.py
```

<a id="which-setup-for-your-cards"></a>
### Which setup for your cards, as a picture

The same questions as a picture, with each setup's results at the bottom. The first YES names the fastest setup.

[![Running or training LLMs on two or more NVIDIA GPUs: which setup?](docs/assets/which-setup/which-setup.png)](docs/assets/which-setup/which-setup.png)

## What it takes

- **Ubuntu 26.04 and a console or SSH.** The setup is ten steps on one page, with a check after each. It needs a few
  reboots, and the desktop stops once while a module is swapped by hand.
- **Nothing of NVIDIA's driver is patched.** VRAMShare replaces one module of the driver, `nvidia-drm`, with a build
  that has one more option. The driver itself and `libcuda` stay as NVIDIA ships them.
- **There is a way back.** Loaded by hand, the module is gone after a reboot. Installed for every boot, one command
  removes it again.
- **It is experimental.** See [Status](#status) for the two known problems before you start.

<a id="contents"></a><a id="bios"></a>
## Set it up

[docs/guide.md](docs/guide.md) takes you from the BIOS to llama.cpp, PyTorch or vLLM running across your cards, on one
page. It covers every card VRAMShare runs on: where a step differs by card, it says so.

If the script or the picture names CUDA P2P for your cards (two RTX 3090s, say), follow
[the P2P guide](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus) instead.

## Status

- **The whole project is experimental.** It was tested on three machines and three driver versions, with every copied
  word checked.
- **Two known problems** ([troubleshooting](docs/troubleshooting.md)). A Tesla V100 in a chipset slot can freeze when
  another card reads its memory while a program starts or stops on it. Two cards behind the same AMD chipset cannot
  share at all, and nothing says so; the NCCL fork checks every pair and sends such a pair through system RAM.
- The changed module loads by hand until the next reboot, or at every boot through `scripts/vramshare-boot`.
- Every pair tested so far, and the ones not tested yet: [docs/compatibility.md](docs/compatibility.md).

## More documentation

- **Before you start**: [will it work with my cards](docs/compatibility.md), [the words used here](docs/glossary.md).
- **At the machine**: [the guide](docs/guide.md). Every detail of a step, for a machine that differs:
  [machine setup](docs/machine-setup.md), [driver 580](docs/volta-dmabuf.md) (Tesla V100, Pascal, Maxwell),
  [driver 615](docs/dmabuf-615.md) (Turing and newer), [other drivers](docs/dmabuf-drivers.md),
  [every boot](docs/boot-install.md), [the NCCL fork](docs/nccl.md) and [its settings](docs/nccl-reference.md).
- **When something goes wrong**: [troubleshooting](docs/troubleshooting.md), by what you see on the screen.
- **Machines like yours**: [every measurement](docs/results/README.md), successes and failures, with the files in
  [tools](tools/README.md) and [scripts](scripts/README.md) that made them.
- **For the curious**: [how it works](docs/how-it-works.md), [what changed when](CHANGELOG.md).

## How it works, in short

You do not need this to use it. VRAMShare is one opt-in option in `nvidia-drm`, the part of NVIDIA's Linux driver
that ships as source. With it, Vulkan on one card can import the other card's video memory as a dma-buf. The change
adds 110 to 144 lines to three files. It runs on NVIDIA's own drivers 580, 595 and 615, with no patched driver and no
patched `libcuda`.

- **Vulkan programs** use it directly, such as llama.cpp's Vulkan backend with a small change.
- **CUDA programs that talk through NCCL** use it through an NCCL fork, a drop-in `libnccl.so.2`: llama.cpp's CUDA
  backend, PyTorch DDP and vLLM, unchanged.

It is memory sharing, not CUDA P2P: CUDA itself still sees no peer access ([how it works](docs/how-it-works.md)).

## Problems and reports

**Tell us how it went on your cards, working or not.** Every report goes into the compatibility table, and a failure
saves the next owner of the same board an evening. Include the output of `python3 tools/which-setup.py`.

VRAMShare, the NCCL fork (it has no tracker of its own) and llama.cpp-vramshare:
[this repository's issues](https://github.com/Cinderella-Man/vramshare/issues). CUDA P2P, the patched driver and the
patched `libcuda`: [the P2P guide's issues](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/issues).

## Credits

- Christian König and the [amdgpu](https://sources.debian.org/src/linux/6.19.6-2/drivers/gpu/drm/amd/amdgpu/amdgpu_dma_buf.c)
  developers: the dma-buf technique for sharing video memory between devices.
- [NVIDIA open-gpu-kernel-modules](https://github.com/NVIDIA/open-gpu-kernel-modules): `nvidia-drm` and the driver's
  kernel interface as source, dual MIT/GPLv2.
- [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp): tensor parallelism, and the Vulkan all-reduce by pwilkin
  ([PR #25051](https://github.com/ggml-org/llama.cpp/pull/25051)) that the shared-memory all-reduce builds on.
- [TheBlueMatt](https://github.com/TheBlueMatt/llama.cpp/commit/5eb904aaad6cc865bed2b30aad2559ef90558563): the first
  direct GPU-to-GPU Vulkan all-reduce for llama.cpp, on Intel Xe.
- [noon-at-cgn/geforce-bar1-resize](https://github.com/noon-at-cgn/geforce-bar1-resize): the larger memory window of the
  Turing cards (used now through [the fork](https://github.com/Cinderella-Man/geforce-bar1-resize)).
