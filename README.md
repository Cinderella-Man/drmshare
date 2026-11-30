# DRMShare: share video memory between NVIDIA GPUs of different generations

*Formerly Hidden GEM. DRM as in Linux's Direct Rendering Manager, the kernel's graphics subsystem it is built on.*

One opt-in option in `nvidia-drm`, the part of NVIDIA's Linux driver that ships as source, lets **Vulkan** on one GPU
import another GPU's video memory through a Linux **dma-buf**. Each card then copies straight into the other's memory
over PCIe, instead of through host RAM. It works on pairs CUDA refuses, because they are of different generations: a
Tesla V100 with an RTX 3090, an RTX 2060, a GTX 1650 SUPER or a GTX 1070 Ti, a GTX 750 Ti (Maxwell) with an RTX 3090,
and an RTX 2060 with an RTX 3060, and up to four generations in one machine at once, every pair sharing with every
other ([docs/three-generations.md](docs/results/three-generations.md)). It runs on NVIDIA's own
drivers 580, 595 and 615, without a patched driver and without a patched `libcuda`. Vulkan programs use it directly,
and CUDA programs that exchange data through **NCCL**, such as llama.cpp's CUDA backend, PyTorch (DDP) and vLLM, use it
through an NCCL fork, a drop-in `libnccl.so.2` ([docs/nccl.md](docs/nccl.md); one process per GPU since
2026-11-29).

The name: the sharing comes from `nvidia-drm`, NVIDIA's part of Linux's **DRM**, and the buffers it shares are DRM's
GEM objects; the ability was already there, hidden in NVIDIA's own open-source code (hence the old name). The change
adds 110 lines (580) or 144 lines (615) to three `nvidia-drm` files, and the option is off by default.

**This is memory sharing, not CUDA P2P.** CUDA itself, PyTorch and vLLM see no peer access, as before: only Vulkan
programs, and NCCL through the fork (and so PyTorch and vLLM through NCCL), use the shared memory. llama.cpp can use it both ways: its CUDA backend built with
NCCL through the fork, with no change to llama.cpp, and its Vulkan backend with a second small change, where its
tensor-parallel mode adds up each layer's results through the shared memory
([what this is, and what it is not](docs/how-it-works.md#what-this-is-and-what-it-is-not)).

**Use CUDA P2P where you can.** If your pair has a P2P route in the companion guide,
[how-to-enable-p2p-on-nvidia-gpus](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus), use that: it works for every CUDA program (NCCL, PyTorch, vLLM). For llama.cpp, its CUDA backend built with NCCL
was faster than the Vulkan backend with memory sharing even without P2P, on both setups where both were measured: three
RTX 3090s ([D5](docs/results/copies.md#d5-three-rtx-3090s)) and the Tesla V100 + RTX 3090, where CUDA has no peer access at
all (719 against 412 tokens/s on prompts, [V6](docs/volta-dmabuf.md#v6-llamacpp-tensor-parallel-with-an-all-reduce-through-shared-video-memory)); there the NCCL fork
brings memory sharing to the CUDA backend too (932 tokens/s, [docs/nccl.md](docs/nccl.md)).
DRMShare is for the cases where P2P is not possible or does not fit:

- a **Tesla V100 or a Pascal card with a card of another generation**: these cards run only on NVIDIA's closed driver
  580 (the guide's patched driver cannot run them), and CUDA refuses peer access between two architectures;
- **two generations of Turing or newer on NVIDIA's stock driver** (the guide's routes for them need its patched driver,
  plus a patched copy of `libcuda` or root);
- **programs that use Vulkan rather than CUDA**, like llama.cpp's Vulkan backend.

The guide keeps the same list: [When P2P is not possible](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus#when-p2p-is-not-possible-drmshare).

**The whole project is experimental.** Tested on three machines, three driver versions and eight setups (seven pairs, and three RTX 3090s
together), every word of every copy checked: about 21 hours of tests, plus a four-hour stress of the NCCL fork on three
RTX 3090s with every answer identical to stock NCCL ([nccl.md](docs/results/nccl.md#three-rtx-3090s-on-driver-615-a-four-hour-stress)).
Two known limits: a Tesla V100 in a chipset slot can freeze when another card reads its memory while a program starts or
stops on it ([troubleshooting](docs/troubleshooting.md#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory)),
and two cards behind the same AMD chipset cannot share memory at all: nothing arrives and nothing says so
([troubleshooting](docs/troubleshooting.md#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives)).
The changed module is loaded by hand (gone after a reboot) or installed for every boot by `scripts/drmshare-boot`, which
also rebuilds it after kernel and driver updates ([docs/boot-install.md](docs/boot-install.md)); with the P2P guide's
patched driver, DRMShare's change goes into that build and its own boot install places it
([boot-install.md](docs/boot-install.md#with-the-p2p-guides-patched-driver-one-build-one-install)).

**Problems and field reports** about DRMShare, the NCCL fork (its repository has no issue tracker) or llama.cpp-drmshare:
[issues here](https://github.com/Cinderella-Man/drmshare/issues). About CUDA P2P (the patched driver, the patched copy
of `libcuda`): [the P2P guide's issues](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/issues).

## Which setup for your cards

One picture for running one LLM across several cards (llama.cpp, vLLM) and for training (PyTorch DDP): the same
questions, the results of each side by side at the bottom. Answer the questions from the top; the first YES names the
fastest setup. CUDA P2P where it is possible, DRMShare with the
NCCL fork where it is not, plain NCCL through system RAM where neither works. With P2P and every card on CPU lanes,
stock NCCL gets faster with `NCCL_P2P_READ_ENABLE=1` (each card reads from the other instead of writing: about 6 % on
two RTX 3090s; with a card behind the chipset leave it off,
[with real CUDA P2P too](docs/nccl.md#with-real-cuda-p2p-too-p2p-for-small-calls-read-mode-for-large-ones)). Source and numbers:
[docs/assets/which-setup](docs/assets/which-setup) (`gen.py`) and [docs/nccl.md](docs/nccl.md).

[![Running or training LLMs on two or more NVIDIA GPUs: which setup?](docs/assets/which-setup/which-setup.png)](docs/assets/which-setup/which-setup.png)

**Or let your machine answer.** [tools/which-setup.py](tools/which-setup.py) asks the same questions of the machine it
runs on: each card's generation, where it sits (CPU lanes, the chipset, a switch), BAR1, the IOMMU, whether CUDA offers
P2P between each pair now, whether DRMShare's option is loaded (by hand or at every boot). It names the setup for each
pair and lists the steps, each marked done or to do. It also checks the software against your cards: cards the driver
does not run (a Tesla V100 under the open modules), the driver branch (the closed 580 for Volta, Pascal and Maxwell),
every CUDA toolkit installed (CUDA 13 cannot build for those cards) and PyTorch (`--python <venv>/bin/python`: does it
have kernels for every card?). For what is left it prints Ubuntu's commands, to run yourself. It changes nothing;
Python 3 is all it needs.

```bash
curl -sO https://raw.githubusercontent.com/Cinderella-Man/drmshare/main/tools/which-setup.py && python3 which-setup.py
```

`python3 which-setup.py --test` also copies 64 MiB each way between every pair CUDA offers P2P for and checks every
byte: CUDA saying "OK" does not prove the data arrives.

## Which page is yours

| Your cards | Driver | Follow | Tested |
|---|---|---|---|
| Tesla V100 + a GeForce card (Volta + Ampere, Turing or Pascal), or two V100s; a Maxwell or Pascal card with a newer one | NVIDIA's driver 580 (the closed package: the open modules do not run Volta, Pascal or Maxwell) | [docs/volta-dmabuf.md](docs/volta-dmabuf.md) | **works**: V100 + RTX 3090, V100 + RTX 2060, V100 + GTX 1070 Ti, V100 + GTX 1650 SUPER ([three cards](docs/results/copies.md#v100--gtx-1650-super-volta--turing-tu116-three-cards-in-one-machine)); two V100s; GTX 750 Ti + RTX 3090 ([Maxwell](docs/results/copies.md#gtx-750-ti--rtx-3090-maxwell--ampere-no-v100)) |
| Two or more cards of Turing or newer, any generations | Ubuntu's driver 615 (or 595) | [docs/dmabuf-615.md](docs/dmabuf-615.md) | **works**: RTX 2060 + RTX 3060; three RTX 3090s ([D5](docs/results/copies.md#d5-three-rtx-3090s)) |
| Another driver version (580 open modules, 590, 610, 620) | | [docs/dmabuf-drivers.md](docs/dmabuf-drivers.md) | 580 open modules **works**; 590, 610, 620: the change applies, not run |
| Any of the above, for CUDA programs that exchange data through NCCL: llama.cpp's CUDA backend, PyTorch DDP, vLLM | the same as your cards' row | [docs/nccl.md](docs/nccl.md): the NCCL fork, a drop-in `libnccl.so.2` | **works**: GPT training 20-26 % faster than stock NCCL through host RAM (V100 + RTX 3090, RTX 2060 + V100), vLLM prompts +15-17 % (RTX 2060 + RTX 3090; V100 + RTX 3090 through volta-forever), three RTX 3090s for four hours with every answer identical to stock NCCL; where real CUDA P2P works too, as fast as P2P or faster ([with real CUDA P2P too](docs/nccl.md#with-real-cuda-p2p-too-p2p-for-small-calls-read-mode-for-large-ones)) |
| One model across both cards with llama.cpp | any of the above | [benchmarks/llama](benchmarks/llama/README.md), [volta-dmabuf.md V6](docs/volta-dmabuf.md#v6-llamacpp-tensor-parallel-with-an-all-reduce-through-shared-video-memory) | **works**: Qwen3.8-27B on V100 + RTX 3090, on RTX 2060 + RTX 3060 and on three RTX 3090s |

Four things decide whether it works on your machine:

- **The board must carry peer traffic**, as for CUDA P2P. On a mining board with PCIe switches nothing arrived, and
  nothing said so ([volta-dmabuf.md](docs/troubleshooting.md#on-a-board-that-does-not-carry-peer-traffic); what is known
  per board: the P2P guide's [boards page](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/boards.md)).
  The same between two cards behind one AMD chipset: keep at most one card there, the others on CPU lanes
  ([troubleshooting](docs/troubleshooting.md#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives)).
- **A card shares only what fits its memory window** (BAR1), and that needs **Above 4G Decoding** on in the BIOS
  ([BIOS](#bios)). RTX 30 cards and newer show all their memory with *Re-Size BAR Support* on; a
  card left at 256 MB (Turing, or a vBIOS or BIOS without Resizable BAR) shares buffers up to 224 MiB, and the P2P
  [machine-setup.md](docs/machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory) enlarges it with
  geforce-bar1-resize. Pascal and Maxwell cards (a GTX 1070 Ti, a GTX 750 Ti) keep a fixed 256 MB window: buffers of up to about
  192-224 MiB.
- **Programs that map a lot of video memory** (llama.cpp with Resizable BAR) need the driver's static BAR1 off,
  `RMForceStaticBar1=0`, for every card ([troubleshooting](docs/troubleshooting.md)).
- **Where a Tesla V100 sits, if other cards read its memory.** In a slot wired through the board's chipset, a V100
  whose memory another card reads in large pieces can freeze when a program starts or stops on it. In a CPU slot it
  passed every run, and writing into it is safe in either slot: that is all llama.cpp does
  ([troubleshooting](docs/troubleshooting.md#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory)).
## BIOS

Memory sharing moves data through each card's memory window (BAR1), so the BIOS decides how much a card can share.
Every step of the machine's setup, with these settings, the IOMMU and the window size, is in
[docs/machine-setup.md](docs/machine-setup.md). The names differ between board makers; the test rig's MSI names are given
where they differ.

- **Above 4G Decoding: on. Without it nothing larger than 256 MB can be shared.** (MSI: *Above 4G memory/Crypto Currency
  mining*; ASUS, Gigabyte and ASRock: *Above 4G Decoding*.) It lets the firmware place memory windows above 4 GB.
  Without it no card gets a window larger than 256 MB, and a card with a large window of its own, such as a Tesla V100
  (32 GB), cannot get its window at all. **Check it again after changing Resizable BAR:** on the test rig's MSI B550,
  the boot after Re-Size BAR Support was switched off never reached the network, and the machine came up normally once
  Above 4G memory was enabled again.
- **Resizable BAR: on, if the BIOS has it.** (MSI, ASUS, Gigabyte: *Re-Size BAR Support*; on ASRock's AMD boards also
  *C.A.M. (Clever Access Memory)*.) RTX 30 cards and newer then show all their memory. It needs UEFI boot (CSM off). If
  the BIOS has no such option, or the card's vBIOS offers only 256 MB (every Turing card, many RTX 30 cards),
  geforce-bar1-resize enlarges the window at every boot without flashing anything
  ([machine-setup.md step 3](docs/machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory)). Pascal and
  Maxwell cards keep a fixed 256 MB window.
- **IOMMU / AMD-Vi (or VT-d): on or auto**, then passthrough mode in Linux (`iommu=pt`,
  [machine-setup.md step 2](docs/machine-setup.md#2-iommu-in-passthrough-mode)). Every DRMShare test ran that way; with the IOMMU
  translating, CUDA P2P lost data silently on the same machines, and DRMShare was not tested so.
- **Secure Boot: off.** DRMShare's `nvidia-drm` is built on your machine and loaded with `insmod` (or at every boot);
  with Secure Boot on the kernel refuses an unsigned module (or sign it with a key the machine trusts, a MOK; the boot
  install signs with Ubuntu's MOK when one is enrolled, untested).
- **A bifurcation splitter** (several cards in one x16 slot, as in [three-generations.md](docs/results/three-generations.md)):
  set that slot's lane split first (MSI: *PCI_E1 Lanes Configuration*, for example x4x4x4x4) and its speed (MSI:
  *PCI_E1 Gen Switch*, Gen3 for a Gen 3 splitter); with the defaults the board finds no card behind it.

## Contents

| | |
|---|---|
| [docs/machine-setup.md](docs/machine-setup.md) | **First, for any machine:** the BIOS settings by name (Above 4G Decoding, Resizable BAR, CSM, IOMMU, Secure Boot, a splitter's lanes), the IOMMU in passthrough mode, and a memory window at least as large as each card's memory with geforce-bar1-resize (every Turing card, RTX 30 cards without Resizable BAR). |
| [docs/volta-dmabuf.md](docs/volta-dmabuf.md) | Where it started: a Tesla V100 with an RTX 3090 (also an RTX 2060 and a GTX 1070 Ti) on NVIDIA's driver 580. Why nothing else works for a V100, the change, how to build and load it, tests, the llama.cpp all-reduce (V6), a board that does not carry peer traffic. |
| [docs/dmabuf-615.md](docs/dmabuf-615.md) | The same on Ubuntu's driver 615 for Turing and newer, tested on an RTX 2060 + RTX 3060; llama.cpp on that pair (D4); three RTX 3090s at once (D5). |
| [docs/dmabuf-drivers.md](docs/dmabuf-drivers.md) | Every NVIDIA branch from 580 to 620: which version of the change it takes, what was tested, all results in one table, llama.cpp on each driver, how to build for another version. |
| [docs/boot-install.md](docs/boot-install.md) | DRMShare's `nvidia-drm` at every boot instead of loaded by hand: `scripts/drmshare-boot` builds it for the installed driver (closed 580, open 595 and 615) and every kernel, installs it next to the stock module, rebuilds it after kernel and driver updates, and goes back to the stock module by itself when it would not fit; check and uninstall. |
| [docs/three-generations.md](docs/results/three-generations.md) | Mixed generations in one machine on a bifurcation splitter: three sets of three (Turing, Pascal or Maxwell + Ampere + Volta) and four at once (Turing + Maxwell + Ampere + Volta): memory sharing on every pair (about 200 GB checked per set, 0 wrong), the NCCL fork's ring over all of them, Qwen3.8-27B across them with answers identical to stock NCCL; `release` ordering needs a fast link. |
| [docs/nccl.md](docs/nccl.md) | An NCCL fork with a transport through the shared memory, for CUDA programs on pairs CUDA cannot connect: download (prebuilt for CUDA 12 and 13) or build, settings, checks, results on the V100 + RTX 3090 (llama.cpp +29 % on prompts, +5 % on top of llama.cpp's own speed-ups; the slots swapped), a GTX 750 Ti, three RTX 3090s on 615 (a four-hour stress) and three generations at once; when to use `readback`; one process per GPU (PyTorch DDP, vLLM) against real CUDA P2P and against host memory; read or write mode chosen by the fork (one for all the cards of a job); GPT training. |
| [docs/troubleshooting.md](docs/troubleshooting.md) | A Tesla V100 in a chipset slot that freezes while another card reads its memory; two cards behind one chipset that cannot reach each other; the machine reset when two cards read each other's memory at once through the chipset; a card on an x1 riser that falls off the bus; the kernel log filling with `dmaAllocMapping_GM107` lines (static BAR1); driver 595's per-card option that misses one card, with a fix; the boot install back on the stock `nvidia-drm` after a reboot. |
| [docs/test-rig-log.md](docs/results/test-rig-log.md) | What was run on the test rig on 2026-11-25, in order: what worked, what did not, the dead ends and false alarms, and what the tests do not show. |
| [benchmarks/llama](benchmarks/llama/README.md) | llama.cpp tensor parallel on the RTX 2060 + RTX 3060: scripts, results on three drivers, and a crash at exit on driver 615. |
| [tools/](tools) | `which-setup.py` (which setup fits the cards in this machine: the pictures above as one command), `vllm-volta` (vLLM tensor parallelism with a Tesla V100 beside newer cards: a process per card, the V100's through volta-forever, `vllm serve` or your own program: [nccl.md](docs/nccl.md#vllm-on-a-tesla-v100-through-volta-forever)), `p2p_dmabuf.cpp` (the Vulkan test: share, copy both ways, check every word), `staged_baseline.cu` (CUDA through host RAM, the baseline), `keep_busy.cu` (keeps a receiving card out of its idle state), `bar1_probe.cpp` (how much host-visible video memory Vulkan can map), `p2p_iomem.cu` (the P2P guide's I/O-memory route, compared in volta-dmabuf.md), `stale_test.cu` (thousands of NCCL all-reduces back to back, every element checked: [nccl.md](docs/nccl.md)); the changed `nvidia-drm` for 580 and 615, the changed llama.cpp and the NCCL fork as pinned submodules. |
| [scripts/](scripts) | `drmshare-boot` with `boot/` (DRMShare's `nvidia-drm` at every boot: [boot-install.md](docs/boot-install.md)). `gpu-usbc-off` (Turing cards: removes the USB-C functions that block the BAR1 resize, [machine-setup.md](docs/machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory)). The steps as scripts, for a test machine: `drv-test.sh` (build DRMShare's `nvidia-drm` for the running driver and run every test: D1-D3 in one go), `switch-driver.sh` (another Ubuntu driver branch), `run-driver.sh` (NVIDIA's `.run` installer for branches Ubuntu does not package), `reload-nvidia.sh` (reload with driver keys, without a reboot), `x1-riser-gen1.sh` with its service (keeps cards on x1 risers at a link speed the riser carries), `dflash_add_head.py` (gives a DFlash draft its own embeddings and head, for llama.cpp's tensor split). |
| [patches/](patches) | `595-per-device-registry-keys.diff`: 615's per-card option lookup for driver 595 ([troubleshooting](docs/troubleshooting.md)). |
| [tools/nccl-bench](tools/nccl-bench/README.md) | The tools behind the NCCL fork's numbers with one process per GPU: `ncclmp` (NCCL speed and correctness without MPI), PyTorch DDP and GPT training benchmarks, vLLM tensor parallelism with answer hashes, the wrappers that log each run, the suites, and the scripts that make the tables; with the command behind each published table. |
| [tools/nccl-release](tools/nccl-release/build.sh) | How the NCCL fork's prebuilt libraries on its releases are made: `build.sh` builds both (CUDA 12.9 for Maxwell to Ada, CUDA 13.5 for Turing to Blackwell, every collective) in NVIDIA's CUDA images on Ubuntu 22.04 (pinned by digest) and packs each with its headers, licenses, a README, BUILDINFO and SHA256SUMS. |
| [docs/assets](docs/assets) | Which setup for your cards, for inference and for training (`which-setup/`, the picture above); infographics: V100 + RTX 3090, and five generations on driver 580 (`make_infographic.py`); every llama.cpp route on the V100 + RTX 3090 (`llama-routes-v100-3090.html`, the table above), and in both slot layouts (`llama-routes-v100-3090-swapped.png`). |

The code lives in three forks, pinned here as submodules:
[Cinderella-Man/open-gpu-kernel-modules](https://github.com/Cinderella-Man/open-gpu-kernel-modules), branches
`580-peer-vidmem-dmabuf` and `615-peer-vidmem-dmabuf` (the `nvidia-drm` option `peer_vidmem_dmabuf`), and
[Cinderella-Man/llama.cpp-drmshare](https://github.com/Cinderella-Man/llama.cpp-drmshare), branch `vk-allreduce-shared-vram` (llama.cpp
with `GGML_VK_ALLREDUCE_P2P=1`), and [Cinderella-Man/nccl-drmshare](https://github.com/Cinderella-Man/nccl-drmshare),
branch `2.32.7-drmshare` (NCCL 2.32.7 with the transport of [docs/nccl.md](docs/nccl.md)). Code, option and log names still say P2P after the hardware path; the text says memory
sharing.

These pages started in the P2P guide and moved here on 2026-11-25, with their history.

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

## Moved from this page

Sections that were on this page, for older links:

| Section | Now in |
|---|---|
| <a id="results"></a>Results | [docs/results/README.md](docs/results/README.md#results-1) |
| <a id="every-pair-so-far"></a>Every pair so far | [docs/compatibility.md](docs/compatibility.md#every-pair-so-far) |
