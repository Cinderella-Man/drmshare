# Changelog

- **What you get:** what changed when, newest first: VRAMShare's `nvidia-drm` change, the NCCL fork,
  llama.cpp-vramshare, the boot install and these pages.
- **Who it is for:** you set VRAMShare up a while ago and want to know what is new, or you want the date of a change.
- **How to use it:** the guides describe the current state only; the dates live here.

## 2026-12-04

- **NCCL fork v2.32.7-vramshare.4** (`8189a36`, branch `2.32.7-vramshare`): **small all-reduces a third to almost
  half faster on RTX 30 cards**, over CUDA P2P and on VRAMShare's direct mode, with nothing to set
  ([nccl.md](docs/nccl.md#faster-over-cuda-p2p-rtx-30-cards-on-one-machine)). Two or three cards add sums of up to
  384 KiB with a new kernel of the fork's own (`NCCL_VRAMSHARE_ONESHOTN`). Against NVIDIA's NCCL 2.32.7 on two RTX
  3090s: the smallest sums 38-40 % faster, 32-128 KiB 43-46 %, llama.cpp generation 5 % faster; on three, 40-45 % and
  8 % ([results](docs/results/nccl.md#release-4-final)). vLLM: keep its own all-reduce on (the fork under it, up to 5 %
  faster generation than vLLM as installed, as with `.3`).
- **Fixed in `.4`: release `.3` gave wrong sums or hung** when one two-card communicator was called from two CUDA
  streams that do not wait on each other (its one-shot all-reduce ran outside NCCL's order). With `.3`,
  `NCCL_VRAMSHARE_ONESHOT=0` avoids it.
- **Fixed in `.4`: two cards on two CPUs of an older Intel server** (X58, Xeon E5 / E7 up to v4) now stay on system
  RAM, which is ten or more times faster there; the fork's log says why, and `NCCL_VRAMSHARE_CROSS_SOCKET=1` takes
  such a pair anyway ([troubleshooting](docs/troubleshooting.md#two-cards-on-two-cpu-sockets-slower-than-system-ram),
  [the report](docs/results/nccl.md#two-tesla-p40s-on-two-cpu-sockets-of-an-x99-server-works-slower-than-system-ram)).
- **Fixed in `.4`: a file-descriptor leak in NVIDIA's NCCL** when a buffer registration fails: a process could run out
  of open files within a second. The fork releases everything on every failure.
- **`tools/which-setup.py` names release `.4` first** for a set of RTX 30 cards that CUDA pairs.

## 2026-12-03

- **NCCL fork v2.32.7-vramshare.3** (`00dfcb4`, branch `2.32.7-vramshare`): **faster over CUDA P2P between RTX 30
  cards**, with nothing to set ([nccl.md](docs/nccl.md#faster-over-cuda-p2p-rtx-30-cards-on-one-machine)). Two cards
  add mid-sized all-reduces (12 KiB to 1 MiB) with a one-shot kernel of the fork's own (`NCCL_VRAMSHARE_ONESHOT`): up
  to 29 % faster than NVIDIA's NCCL. Two cards also run on 8 channels and send Simple calls in one message
  (`NCCL_VRAMSHARE_P2P_CHANNELS`, `NCCL_VRAMSHARE_ONE_MSG_BIG`); every RTX 30 job runs NCCL's ring on fewer threads
  (`NCCL_VRAMSHARE_P2P_THREADS`) and LL128 over PCIe on an AMD CPU (`NCCL_VRAMSHARE_LL128`); the cards read instead
  of write where every pair qualifies (`NCCL_VRAMSHARE_P2P_READ`: the P2P guide's `NCCL_P2P_READ_ENABLE=1` tip,
  automatic). Against NVIDIA's NCCL 2.32.7 on two RTX 3090s: llama.cpp generation 3 % faster, prompts 2 %, training
  2 %; on three, generation 2 %; vLLM with its own all-reduce on: up to 5 % faster generation than vLLM as installed
  ([results](docs/results/nccl.md#release-3-final)). Other cards and VRAMShare's routes run as with `.2`. New:
  `NCCL_VRAMSHARE_SPLIT_BYTES=auto` times both lanes at start and sets the cut for the machine (opt-in).
- **`tools/which-setup.py` names the fork's release `.3` first for a set of RTX 30 cards that CUDA pairs**; its
  `NCCL_P2P_READ_ENABLE=1` tip stays for stock NCCL, and for other cards or an Intel board it now says the tip was
  measured on RTX 3090s on an AMD board.

## 2026-12-02

- **vLLM where CUDA P2P works too: keep vLLM's own all-reduce.** On two RTX 3090s with the P2P guide's patched driver,
  vLLM's own all-reduce made it generate 26-37 % faster than with P2P off; the released fork under it changed
  nothing, and carrying every sum instead it was 5-21 % slower
  ([nccl.md](docs/nccl.md#vllm-where-cuda-p2p-works-too-keep-vllms-own-all-reduce), [the report](docs/results/nccl.md#two-rtx-3090s-with-cuda-p2p-vllms-own-all-reduce-against-the-fork-keep-vllms-own-all-reduce-on)).
  `--disable-custom-all-reduce` stays the advice with a card behind the chipset or two different chips.
- **Let your AI set it up.** [SETUP-WITH-AI.md](SETUP-WITH-AI.md) tells an AI agent (Claude Code, Codex and the like)
  how to set VRAMShare up on your machine: it checks your cards first, shows you the plan and waits for your yes, stops
  for the BIOS and every reboot, and times your own model before and after. [The setup page](https://cinderella-man.github.io/how-to-enable-p2p-on-nvidia-gpus/) picks the setup from
  your cards and gives you the message to paste. `AGENTS.md` and `CLAUDE.md` send agents to the file.

## 2026-12-01

- **These pages rewritten for a reader who knows their cards and little else.** Every page opens with what it gets
  you, who it is for and what you need first. New: [the glossary](docs/glossary.md), a section per pair in
  [compatibility.md](docs/compatibility.md), and one shape for every report in [docs/results](docs/results/README.md),
  with how to add your own machine. Nothing was removed; every old link still lands.
- **Every name says `vramshare` now.** This repository is `Cinderella-Man/vramshare`, the NCCL fork
  `Cinderella-Man/nccl-vramshare` (branch `2.32.7-vramshare`), llama.cpp's `Cinderella-Man/llama.cpp-vramshare`. The
  fork's settings are `NCCL_VRAMSHARE_*` and its log says `via VRAM`. The boot install is `scripts/vramshare-boot`
  (`vramshare=off` on the kernel command line). **A setup made before this day keeps working:** GitHub forwards the
  earlier addresses, settings named `NCCL_DRMSHARE_*` are still read, `drmshare=off` still works, and
  `vramshare-boot install` replaces an install made by `drmshare-boot`. The published `-drmshare` branches and release
  tags stay as they were. The `nvidia-drm` option is unchanged: `peer_vidmem_dmabuf`.
- **NCCL fork v2.32.7-vramshare.2** (`6092ec1`, branch `2.32.7-vramshare`): **faster on every route**
  ([nccl.md](docs/nccl.md#faster-on-every-route-small-calls-and-cards-that-were-idle-at-the-start)). Small
  all-reduces between two cards go as one message instead of two, the smallest between three cards as two instead of
  four (`NCCL_VRAMSHARE_ONE_MSG`, `NCCL_VRAMSHARE_ONE_MSG3`), on a short kernel of their own
  (`NCCL_VRAMSHARE_SMALL_KERNEL`), and two-card calls a little over the limit over two or more channels
  (`NCCL_VRAMSHARE_ONE_MSG_CHANNELS`); small calls through system RAM and with direct mode no longer wait for a read
  across the slot before they start (`NCCL_VRAMSHARE_HEAD_CACHE`); fewer CPU calls and less CPU work per call
  (`NCCL_VRAMSHARE_FAST_ORDER`, `NCCL_VRAMSHARE_TUNING_CACHE`); and a card that was idle when the program started no
  longer makes NCCL plan for its lowest link speed (`NCCL_VRAMSHARE_CURRENT_LINK_SPEED`; NVIDIA's NCCL 2.32.6 and
  2.32.7 do this, up to 2.4 times slower for calls of 2-128 KiB). All on by default, with VRAMShare, over CUDA P2P and
  through system RAM, each with a switch to turn it off. Direct mode now falls back to system RAM, with a warning, for
  a pair whose memory CUDA cannot map, instead of stopping. The docs now say to set `NCCL_VRAMSHARE_SPLIT_BYTES` to
  `16777216` with three cards and one behind the chipset: llama.cpp's prompts there as fast as with CUDA P2P. Against NVIDIA's NCCL 2.32.7 on a Tesla V100 + RTX 3090: llama.cpp prompts +22 %,
  generation +7 %; on three RTX 3090s over CUDA P2P the smallest calls 17-20 % quicker and whole programs level
  ([results](docs/results/nccl.md#every-route-release-2)).
- **NCCL fork v2.32.7-vramshare.1** (`8007f23`, branch `2.32.7-vramshare`): **direct mode**
  ([nccl.md](docs/nccl.md#direct-mode-small-calls-card-to-card-too)). With `NCCL_VRAMSHARE_DIRECT=1` NCCL's own kernels
  write straight into the other card's memory, through VRAMShare's import handed to CUDA, so small calls go card to card
  too instead of through system RAM. Together with `NCCL_VRAMSHARE_SPLIT_BYTES` (small calls direct, large ones by
  copy engine) it was the fastest route at every size on both test machines: on two RTX 3090s vLLM's prompts 7 %
  faster than with CUDA P2P and token generation as fast; on a V100 + RTX 3090 small calls 18-25 % faster than through
  system RAM ([results](docs/results/nccl.md#direct-mode-and-the-combined-mode)). Off by default; tested on drivers
  580 (closed) and 615. The same release carries the new names above.
- **vLLM on a Tesla V100 beside a newer card, in one process, with volta-forever's `main`**
  ([nccl.md](docs/nccl.md#vllm-on-a-tesla-v100-through-volta-forever)): volta-forever fixed on its `main` (since
  `c37caa2`) the bug we reported, [nbald/volta-forever#27](https://github.com/nbald/volta-forever/issues/27) (v0.1.6
  broke cuBLAS on the newer card), so vLLM's own start runs every card through `vf`, with the NCCL given by
  `VF_AUDIT_MAP` alone. Tested at `2cd5e9b` on the V100 + RTX 3090 with stock NCCL: as fast as one process per card,
  prefill about 1 % faster, `vf vllm serve --tensor-parallel-size 2` too
  ([results](docs/results/nccl.md#vllm-on-a-tesla-v100-through-volta-forever)). The fork in one process tree, the
  same day: +15.6 % on prompts, +7 % at batch-32 decode and in `vllm serve` against stock NCCL, the same answers.
  `tools/vllm-volta` stays for the release v0.1.6; it says so, and so do `which-setup.py` and the which-setup picture.

## 2026-11-30

- **These pages reorganised by reader**: a short README, one [setup guide](docs/guide.md) from the BIOS to the program
  running, the detail pages, reference pages, and every measurement in [docs/results](docs/results/README.md). Every old link still lands: moved sections
  are listed at the end of the page they left, with their old anchors.
- **NCCL fork on NVIDIA's NCCL 2.32.7**: branch `2.32.7-drmshare`, the same commits replayed onto NVIDIA's `v2.32.7-1`
  tag. Release [v2.32.7-drmshare.1](https://github.com/Cinderella-Man/nccl-vramshare/releases/tag/v2.32.7-drmshare.1)
  (`d7ad28e`). The older 2.32.6 branch and its releases stay as they were.
- **NCCL fork v2.32.7-drmshare.2** (`44bb010`): the first pair without VRAMShare is also said on standard error when
  `NCCL_DEBUG` is off. Before, only a WARN line said so, which NCCL prints only when `NCCL_DEBUG` asks for it. Seen on
  three RTX 3090s: a model server running as a systemd service, whose user was in no `render` group, sent every pair
  through system RAM without a word. Tested before release on both test machines.
- **The render group for every program that uses the fork**, services included:
  [nccl.md](docs/nccl.md#what-you-need) and [troubleshooting](docs/troubleshooting.md#nccl-every-pair-goes-through-host-memory-only-in-a-service).
- **The P2P guide's patched driver with VRAMShare's change, at every boot**: one build, one boot install
  ([boot-install.md](docs/boot-install.md#with-the-p2p-guides-patched-driver-one-build-one-install)). Tested over a
  reboot on three RTX 3090s, then with a new kernel, the rebuild and a kernel not yet booted, using a second installed
  kernel.

## 2026-11-29

- **The NCCL fork works with one process per GPU**: PyTorch DDP, vLLM, `torchrun`, `mpirun`
  ([nccl.md](docs/nccl.md#one-process-per-gpu-pytorch-vllm-torchrun-mpirun)). Before, it needed one process for all
  GPUs, as llama.cpp runs.
- **Prebuilt downloads** of the fork, for CUDA 12.9 and 13.5, from
  [v2.32.6-drmshare.1](https://github.com/Cinderella-Man/nccl-vramshare/releases/tag/v2.32.6-drmshare.1) (`88ae22c`) on.
  Before, it had to be built.
- **16 MiB buffers for the fork's large lane** (`NCCL_VRAMSHARE_BUFFSIZE`), 4-10 % faster at large sizes than NCCL's
  4 MiB.
- **Every collective uses the two lanes** (`NCCL_VRAMSHARE_SPLIT_BYTES`): all-gather and reduce-scatter by their total
  size, broadcast, reduce, send/receive. Until then all-reduces only.
- **The fork chooses read or write mode** (`NCCL_VRAMSHARE_AUTO_PULL`, on by default). Before, every card wrote into the
  other. In the evening: **one mode for all the cards of a job**
  ([v2.32.6-drmshare.2](https://github.com/Cinderella-Man/nccl-vramshare/releases/tag/v2.32.6-drmshare.2), `ca307b7`).
  The per-pair rule before that is `NCCL_VRAMSHARE_AUTO_PULL=2` now.
- **With real CUDA P2P too**: P2P for the small lane, VRAMShare in read mode for the large one
  (`NCCL_VRAMSHARE_OVER_P2P=auto`, fork commit `3695c41`,
  [v2.32.6-drmshare.3](https://github.com/Cinderella-Man/nccl-vramshare/releases/tag/v2.32.6-drmshare.3)). Before, P2P
  came first everywhere, as `NCCL_VRAMSHARE_OVER_P2P=0` still does.
- **`NCCL_P2P_READ_ENABLE=1`** recommended for stock NCCL with real P2P and every card on CPU lanes.
- **vLLM on a Tesla V100** through volta-forever, with `tools/vllm-volta`.
- **Boot install**: [`scripts/vramshare-boot`](docs/boot-install.md), tested with four reboots on the closed 580 and on
  615 without a reboot.
- **The machine reset** with both cards of a pair named in `NCCL_VRAMSHARE_NOREAD`, one behind a B550's chipset
  ([troubleshooting](docs/troubleshooting.md#the-machine-resets-data-fabric-sync-flood)).
- `tools/which-setup.py` and the which-setup picture; the benchmark tools in `tools/nccl-bench/`.
- "Experimental" said once, in the README, instead of on every page.

## 2026-11-28

- Tesla V100 + RTX 3080 12 GB on 580, the RTX 3080's window enlarged from 256 MB to 16 GB.
- [dmabuf-615.md](docs/dmabuf-615.md)'s D0 to D3 run again as written, from a fresh clone, on three RTX 3090s.
- Reports about VRAMShare, the NCCL fork and llama.cpp-vramshare go to this repository's issues; reports about CUDA P2P to
  the P2P guide's.

## 2026-11-27

- **The fork checks every pair before using it**: a pair that fails goes through system RAM.
- **`readback` became the fork's default ordering.** `release`, the default until then, is an opt-in for machines where
  every card's link is fast: a slow link breaks it, even on other pairs and in other programs.
- **`NCCL_VRAMSHARE_CHANNEL_MIX`**: part of the large lane's channels card to card, the rest through system RAM.
- The fork on a GTX 750 Ti (Maxwell), on three RTX 3090s for four hours on driver 615, and in rings over three, four and
  five GPU generations ([results](docs/results/README.md)).
- NVIDIA's `ForceP2P` key tried in the swapped slot layout and with a GTX 750 Ti
  ([how-it-works.md](docs/how-it-works.md#nvidias-forcep2p-key-the-kernel-says-yes-cuda-still-says-no)).

## 2026-11-26

- **The NCCL fork** (on NCCL 2.32.6) with its VRAMShare transport, and its first results on the Tesla V100 + RTX 3090.
- **Four commits in llama.cpp-vramshare for llama.cpp's CUDA backend**: the tensor-parallel changes of
  [nccl.md](docs/nccl.md#faster-llamacpp-vramshares-tensor-parallel-changes).
- The V100 + RTX 3090 measured in both slot layouts; NVIDIA's `ForceP2P` key tried with the V100.

## 2026-11-25

- **These pages moved here from the P2P guide**, with their history, into their own repository.
- llama.cpp across an RTX 2060 + RTX 3060 on drivers 580, 595 and 615
  ([test-rig log](docs/results/test-rig-log.md)).
- llama.cpp-vramshare commit `4edab03`: ggml-vulkan's devices released at exit, against a crash at exit on driver 615.

## 2026-11-24

- **The `nvidia-drm` change**: the Tesla V100 pairs on NVIDIA's closed 580.178.04, verified on
  two machines.
- The port to driver 615 (Ubuntu's 615.71.09 open packages), verified on an RTX 2060 + RTX 3060; the same pair on 580
  (open modules) and 595.
