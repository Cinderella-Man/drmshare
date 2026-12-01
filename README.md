# VRAMShare: share video memory between NVIDIA GPUs of different generations

VRAMShare lets one NVIDIA GPU copy straight into another GPU's memory over PCIe. CUDA refuses that between cards of
different generations, so their data goes through host RAM. VRAMShare was tested and works between cards of five
generations in one machine: Maxwell, Pascal, Volta, Turing and Ampere.

It is memory sharing, not CUDA P2P: CUDA itself still sees no peer access ([how it works](docs/how-it-works.md)).
Formerly DRMShare: [the name](docs/how-it-works.md#the-name).

## Which setup for your cards

`tools/which-setup.py` looks at your cards and the slots they sit in. It tells you which setup fits each pair of cards
and lists the steps left. It changes nothing:

```bash
curl -sO https://raw.githubusercontent.com/Cinderella-Man/vramshare/main/tools/which-setup.py && python3 which-setup.py
```

The same questions as a picture, with each setup's results at the bottom. The first YES names the fastest setup.

[![Running or training LLMs on two or more NVIDIA GPUs: which setup?](docs/assets/which-setup/which-setup.png)](docs/assets/which-setup/which-setup.png)

<a id="contents"></a><a id="bios"></a>
## Set it up

[docs/guide.md](docs/guide.md) takes you from the BIOS to llama.cpp, PyTorch or vLLM running across your cards, on one
page. It covers every card VRAMShare runs on: where a step differs by card, it says so.

If the script or the picture names CUDA P2P for your cards (two RTX 3090s, say), follow
[the P2P guide](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus) instead.

<a id="results"></a>
## What it gains

Rounded figures. The exact numbers, with each machine and driver, are in [docs/results](docs/results/README.md).

- **Copies** run at the slower card's PCIe link speed. A Tesla V100 in a PCIe 3.0 x4 slot and an RTX 3090 copy 3.0-3.3
  GB/s each way, against 2.5-2.8 through host RAM. A 4-byte copy takes 2-3 µs instead of 17-20.
- **NCCL all-reduce** of 256 MiB, one process per GPU, in GB/s:

| Cards | Stock NCCL through host RAM | NCCL fork | Real CUDA P2P |
|---|---|---|---|
| Tesla V100 + RTX 3090, PCIe 3.0 x4 each | 1.9 | 2.7 | not possible |
| RTX 3090 behind the chipset + RTX 3090 on CPU lanes | 4.0 | 6.2 | 6.3 |
| two RTX 3090s on CPU lanes | 7.0 | 11.0 | 8.9 |

- **vLLM** with tensor parallel 2 on the V100 + RTX 3090: prefill about 15 % faster, decode at batch 32 about 7 %. A
  single stream gains nothing.
- **GPT training** with PyTorch DDP: 20-26 % faster than stock NCCL on pairs CUDA cannot connect.
- **llama.cpp**: the gain depends on how much time it spends moving data. Its newer tensor-parallel code hides most of
  that, and there the difference is a few percent either way. Its CUDA backend built with NCCL was faster than its
  Vulkan backend wherever both ran.

## Status

- **The whole project is experimental.** It was tested on three machines and three driver versions, with every copied
  word checked.
- **Two known problems** ([troubleshooting](docs/troubleshooting.md)). A Tesla V100 in a chipset slot can freeze when
  another card reads its memory while a program starts or stops on it. Two cards behind the same AMD chipset cannot
  share at all, and nothing says so; the NCCL fork checks every pair and sends such a pair through host RAM.
- The changed module loads by hand until the next reboot, or at every boot through `scripts/vramshare-boot`.
- <a id="which-page-is-yours"></a><a id="every-pair-so-far"></a>Every pair tested so far, and the ones not tested
  yet: [docs/compatibility.md](docs/compatibility.md).

## More documentation

- **Every detail of a step**: [machine setup](docs/machine-setup.md), [driver 580](docs/volta-dmabuf.md) (Tesla V100,
  Pascal, Maxwell), [driver 615](docs/dmabuf-615.md) (Turing and newer), [other drivers](docs/dmabuf-drivers.md),
  [every boot](docs/boot-install.md), [the NCCL fork](docs/nccl.md).
- **Look up**: [troubleshooting](docs/troubleshooting.md), [compatibility](docs/compatibility.md),
  [NCCL settings](docs/nccl-reference.md), [how it works](docs/how-it-works.md).
- **Evidence**: [every measurement](docs/results/README.md), [what changed when](CHANGELOG.md), the files in
  [tools](tools/README.md) and [scripts](scripts/README.md).

## How it works, in short

VRAMShare is one opt-in option in `nvidia-drm`, the part of NVIDIA's Linux driver that ships as source. With it, Vulkan
on one card can import the other card's video memory as a dma-buf. The change adds 110 to 144 lines to three files. It
runs on NVIDIA's own drivers 580, 595 and 615, with no patched driver and no patched `libcuda`.

- **Vulkan programs** use it directly, such as llama.cpp's Vulkan backend with a small change.
- **CUDA programs that talk through NCCL** use it through an NCCL fork, a drop-in `libnccl.so.2`: llama.cpp's CUDA
  backend, PyTorch DDP and vLLM, unchanged.

## Problems and reports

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
