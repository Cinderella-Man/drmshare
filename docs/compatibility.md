<a id="compatibility"></a>
# Will VRAMShare work with your cards?

- **What you get:** a yes, a no or a "not tried yet" for your pair of cards, with what was measured on it.
- **Who it is for:** anyone deciding whether to set VRAMShare up. Find your cards in the first table. If they are
  not there, the second section tells you what decides it.
- **How to use it:** search this page for your card's name, such as `RTX 3060` or `V100`. At the machine,
  `python3 tools/which-setup.py` answers the same question for the cards and slots you really have.

Each pair is a short row here and a section [further down](#each-pair-in-detail) with its numbers. This table only
grows: a new pair, ours or a reader's, working or not, gets a row and a section. To add yours, see
[the results page](results/README.md#add-your-machine).

## Every pair so far

The goal is for VRAMShare to work on every pair, including those where [CUDA P2P](glossary.md#p2p-peer-to-peer-peer-access)
already works, so this table lists every pair from this repository and from the P2P guide, side by side. The
`not tested` cells are the to-do list.

| Cards | Generations | CUDA P2P | VRAMShare |
|---|---|---|---|
| [Tesla V100 + RTX 3090](#tesla-v100--rtx-3090) | Volta + Ampere | not possible | **works** |
| [Tesla V100 + RTX 3080 12 GB](#tesla-v100--rtx-3080-12-gb) | Volta + Ampere | not possible | **works** |
| [Tesla V100 + RTX 2060](#tesla-v100--rtx-2060) | Volta + Turing | not possible | **works** |
| [Tesla V100 + GTX 1070 Ti](#tesla-v100--gtx-1070-ti) | Volta + Pascal | not possible | **works**, buffers up to 224 MiB |
| [Tesla V100 + GTX 1650 SUPER](#tesla-v100--gtx-1650-super) | Volta + Turing | not possible | **works**, on an x1 riser |
| [GTX 750 Ti + RTX 3090](#gtx-750-ti--rtx-3090) | Maxwell + Ampere | not possible | **works**, buffers up to about 192 MiB |
| [Two Tesla V100s](#two-tesla-v100s) | Volta | works | **works** |
| [Two Tesla P40s on two CPU sockets](#two-tesla-p40s-on-two-cpu-sockets) | Pascal | not possible (two CPUs) | works, **slower than system RAM** |
| [RTX 2060 + RTX 3060](#rtx-2060--rtx-3060) | Turing + Ampere | works with workarounds | **works** |
| [Three RTX 3090s](#three-rtx-3090s) | Ampere | works | **works** |
| [RTX 3080 12 GB + RTX 3080 10 GB](#pairs-vramshare-has-not-run-on) | Ampere | works | not tested |
| [RTX 2060 + GTX 1650 SUPER](#pairs-vramshare-has-not-run-on) | Turing | works | not tested |
| [Two P106-090s](#pairs-vramshare-has-not-run-on) | Pascal | works | not tested |
| [GTX 1070 Ti + RTX 2060](#pairs-vramshare-has-not-run-on) | Pascal + Turing | not possible | not tested |
| [RTX 3090 + GTX 1650 SUPER, both behind one chipset](#rtx-3090--gtx-1650-super-both-behind-one-amd-b550-chipset) | Ampere + Turing | not tested here | **does not work** there; works on CPU lanes |
| [P106-090s on a mining board](#p106-090s-behind-the-pcie-switches-of-a-mining-board) | Pascal | does not work | **does not work** |
| [RTX 40, H100, RTX 50](#pairs-vramshare-has-not-run-on) | Ada, Hopper, Blackwell | not tested | not tested |

The P2P guide keeps the same list:
[When P2P is not possible](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus#when-p2p-is-not-possible-vramshare).

## What decides whether it works on your machine

Four things, beyond the names of the cards:

- **The board must carry traffic between the two slots**, as for CUDA P2P. On a mining board with PCIe switches
  nothing arrived, and nothing said so ([troubleshooting](troubleshooting.md#on-a-board-that-does-not-carry-peer-traffic);
  what is known per board: the P2P guide's
  [boards page](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/boards.md)).
  The same between two cards behind one AMD [chipset](glossary.md#cpu-slot-cpu-lanes-chipset-slot): keep at most one
  card there, the others on CPU lanes
  ([troubleshooting](troubleshooting.md#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives)).
- **A card shares only what fits its [memory window](glossary.md#bar1-the-memory-window)** (BAR1), and that needs
  **Above 4G Decoding** on in the BIOS ([BIOS](machine-setup.md#1-bios)). RTX 30 cards and newer show all their memory
  with *Re-Size BAR Support* on; a card left at 256 MB (Turing, or a vBIOS or BIOS without Resizable BAR) shares
  buffers up to 224 MiB, and [machine-setup.md](machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory)
  enlarges it with geforce-bar1-resize. Pascal and Maxwell cards (a GTX 1070 Ti, a GTX 750 Ti) keep a fixed 256 MB
  window: buffers of up to about 192-224 MiB.
- **Programs that map a lot of video memory** (llama.cpp with Resizable BAR) need the driver's static BAR1 off,
  `RMForceStaticBar1=0`, for every card ([troubleshooting](troubleshooting.md)).
- **Where a Tesla V100 sits, if other cards read its memory.** In a slot wired through the board's chipset, a V100
  whose memory another card reads in large pieces can freeze when a program starts or stops on it. In a CPU slot it
  passed every run, and writing into it is safe in either slot: that is all llama.cpp does
  ([troubleshooting](troubleshooting.md#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory)).

## Each pair in detail

Speeds are copies into the first card's memory / into the second card's, every word checked. "Soak 20/20" means
twenty runs in a row, each ending with `ALL OK`. The slots of each pair and every table: [results](results/README.md).

### Tesla V100 + RTX 3090

Volta + Ampere, on NVIDIA's closed driver 580.

- **VRAMShare: works.**
  - With llama.cpp's Vulkan backend, Qwen3.8-27B gives identical results, and prompts run +19 % with the V100 in the x4
    chipset slot (with it in x16, system RAM is faster). llama.cpp's CUDA backend is faster than both even through
    system RAM (719 against 412 tokens/s) ([volta-dmabuf.md](volta-dmabuf.md)).
  - NCCL through the fork: large all-reduces +44 %, llama.cpp's CUDA backend +29 % on prompts, 1,017-1,028 tokens/s
    with llama.cpp-vramshare's changes ([nccl.md](nccl.md)).
  - Copies: 2.96 / 3.26 GB/s, 5.62 GB/s both ways, soak 20/20.
  - Limit: a V100 in a chipset slot can freeze when read while a program starts or stops on it
    ([troubleshooting](troubleshooting.md#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory)).
- **CUDA P2P: not possible.** The V100 needs the closed driver 580, and CUDA refuses peer access between two
  architectures. NVIDIA's `ForceP2P` key makes the kernel driver agree, but CUDA still offers no peer access, also with
  a patched copy of `libcuda` for 580. Allowing P2P reads as well froze the machine with the V100 in a chipset slot
  ([how-it-works.md](how-it-works.md#nvidias-forcep2p-key-the-kernel-says-yes-cuda-still-says-no)).

### Tesla V100 + RTX 3080 12 GB

Volta + Ampere, a Zotac RTX 3080 12 GB, on driver 580 (2026-11-28).

- **VRAMShare: works.** 2.96 / 3.26 GB/s, both ways at once 2.77 + 2.87 GB/s, soak 10/10, 0 wrong words. The RTX
  3080 sat behind the chipset, its window enlarged from 256 MB to 16 GB with geforce-bar1-resize (Resizable BAR off in
  the BIOS, [machine-setup.md](machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory)).
- **CUDA P2P: not possible**, as for the [Tesla V100 + RTX 3090](#tesla-v100--rtx-3090).

### Tesla V100 + RTX 2060

Volta + Turing, on driver 580.

- **VRAMShare: works.** 2.91 / 3.28 GB/s, soak 20/20, with an 8 GB window on the RTX 2060. With its stock 256 MB
  window it shares buffers up to 224 MiB.
- **CUDA P2P: not possible**, as for the [Tesla V100 + RTX 3090](#tesla-v100--rtx-3090).

### Tesla V100 + GTX 1070 Ti

Volta + Pascal, on driver 580.

- **VRAMShare: works.** 2.96 / 3.28 GB/s, soak 20/20. The 1070 Ti shares up to 224 MiB (256 MB window).
- **CUDA P2P: not possible**, as for the [Tesla V100 + RTX 3090](#tesla-v100--rtx-3090).

### Tesla V100 + GTX 1650 SUPER

Volta + Turing (TU116), on driver 580, the GTX 1650 SUPER on a USB-cable x1 riser held at 2.5 GT/s.

- **VRAMShare: works.** 0.21 / 0.21 GB/s (the riser's limit), 0 wrong, also with a V100 + RTX 3090 pair busy at the
  same time. NCCL through the fork runs with `readback`, its default ordering (the faster `release` let wrong data through
  here). llama.cpp's answers were identical to stock NCCL's
  ([copies](results/copies.md#v100--gtx-1650-super-volta--turing-tu116-three-cards-in-one-machine),
  [NCCL](results/nccl.md#three-generations-a-v100-a-gtx-1650-super-and-an-rtx-3090)).
- **CUDA P2P: not possible**, as for the [Tesla V100 + RTX 3090](#tesla-v100--rtx-3090).

### GTX 750 Ti + RTX 3090

Maxwell + Ampere, on driver 580.

- **VRAMShare: works.** 2.95 / 3.28 GB/s, 5.63 GB/s both ways, soak 20/20. The 750 Ti shares up to about 192 MiB
  (256 MB window). llama.cpp's Vulkan perplexity was identical. NCCL through the fork runs with `readback`, its default ordering (the
  faster `release` let wrong data through twice in about 50 runs)
  ([copies](results/copies.md#gtx-750-ti--rtx-3090-maxwell--ampere-no-v100),
  [NCCL](results/nccl.md#maxwell-a-gtx-750-ti-with-an-rtx-3090)).
- **CUDA P2P: not possible** on 580. With NVIDIA's `ForceP2P` key allowing reads and a patched `libcuda`, CUDA says
  it can, but enabling peer access fails in the driver both ways (no freeze with this card)
  ([how-it-works.md](how-it-works.md#nvidias-forcep2p-key-the-kernel-says-yes-cuda-still-says-no)).

### Two Tesla V100s

Volta, on driver 580.

- **VRAMShare: works.** 1.67 / 1.63 GB/s, the same as CUDA P2P in that PCIe 2.0 x4 slot.
- **CUDA P2P: works** on the stock 580 with the IOMMU in passthrough
  ([P2P guide](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/pascal-and-volta.md)).

### Two Tesla P40s on two CPU sockets

Pascal, on driver 580 (closed modules), a dual-socket X99 with one card on each CPU.

- **VRAMShare: works, but slower than system RAM.** Copies 0.30 GB/s written and 0.95 GB/s read, against 11.4 GB/s
  through system RAM; llama.cpp's prompts 71 % slower. The fork keeps such a pair on system RAM by itself from release
  `.4` ([troubleshooting](troubleshooting.md#two-cards-on-two-cpu-sockets-slower-than-system-ram),
  [the report](results/nccl.md#two-tesla-p40s-on-two-cpu-sockets-of-an-x99-server-works-slower-than-system-ram)).
- **CUDA P2P: not possible.** NVIDIA's driver refuses cards on two CPUs of this generation (`TNS`).
- Both cards on one CPU of the same board: not tested.

### RTX 2060 + RTX 3060

Turing + Ampere, on driver 580 (open modules), 595 and 615.

- **VRAMShare: works** on all three drivers. 2.93-2.97 / 3.18-3.28 GB/s, 5.6 GB/s both ways, soaks 10/10 and 20/20.
  llama.cpp with Qwen3.8-27B gives identical results at the same speed
  ([benchmarks/llama](../benchmarks/llama/README.md)).
- **CUDA P2P: works with workarounds.** It needs the P2P guide's patched driver plus a patched copy of `libcuda`, or
  writes through the memory window as root
  ([P2P guide](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/mixed-generations.md)).

### Three RTX 3090s

Ampere, on driver 615 (open modules).

- **VRAMShare: works.**
  - llama.cpp with Qwen3.8-27B gives identical results, prompts +45 %
    ([D5](results/copies.md#d5-three-rtx-3090s)).
  - The NCCL fork ran on all three for four hours, every answer identical to stock NCCL, 6.37 trillion all-reduce
    elements checked, 0 wrong ([results](results/nccl.md#three-rtx-3090s-on-driver-615-a-four-hour-stress)).
  - Copies: 6.60 GB/s through a x4 chipset link, 13.1-13.2 GB/s between two x8 cards, all six directions at once for
    over an hour, 56 TB checked, 0 wrong.
- **CUDA P2P: works** with the patched driver 615. Also in an outside report on an EPYC 7302, every card on CPU
  lanes: 26.4 GB/s each way
  ([geforce-dynbar1-p2p#1](https://github.com/Cinderella-Man/geforce-dynbar1-p2p/issues/1)).

### RTX 3090 + GTX 1650 SUPER, both behind one AMD B550 chipset

Ampere + Turing.

- **VRAMShare: does not work behind one chipset.** Every word is lost both ways, with no error; the chipset answers
  with "Unsupported Request". Each card works with a card on CPU lanes
  ([troubleshooting](troubleshooting.md#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives)).
- **The same two cards on CPU lanes** (a bifurcation splitter): 3.30 GB/s both ways, 0 wrong, and the NCCL fork's
  ring over all three generations runs
  ([copies](results/copies.md#v100--gtx-1650-super-volta--turing-tu116-three-cards-in-one-machine)).
- **CUDA P2P: not tested here.** On an Intel Z390, CUDA P2P between two chipset cards lost every write (outside
  report, [P2P guide issue #5](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/issues/5)).

### P106-090s behind the PCIe switches of a mining board

Pascal.

- **VRAMShare: does not work.** Nothing arrives, and there is no error
  ([troubleshooting](troubleshooting.md#on-a-board-that-does-not-carry-peer-traffic)).
- **CUDA P2P: does not work.** The board drops the traffic.

### Pairs VRAMShare has not run on

These are the to-do list. A report from a reader with one of them is welcome.

| Cards | Generations | CUDA P2P | VRAMShare |
|---|---|---|---|
| RTX 3080 12 GB + RTX 3080 10 GB | Ampere (one chip) | **works** with the patched driver 615 | not tested |
| RTX 2060 + GTX 1650 SUPER | Turing (two chips) | **works** with the patched driver and a chip-ID shim for CUDA | not tested |
| Two P106-090s, in the test rig | Pascal | **works** on the stock 580 | not tested |
| GTX 1070 Ti + RTX 2060 | Pascal + Turing | **not possible**: two architectures, and Pascal needs 580 | not tested (the V100 works with each of them) |
| Ada, Hopper, Blackwell cards | | not tested | not tested (595 and 615 run Ada, Hopper and Blackwell on the same driver code as the cards above) |

## Not tested yet

Driver 580 (Tesla V100, Pascal, Maxwell):

- Other GPU pairs on a board that carries peer traffic: any two NVIDIA GPUs with Vulkan on driver 580 should behave the
  same. Data crossed between two V100s, a V100 and an RTX 3090, a V100 and an RTX 2060, a V100 and a GTX 1070 Ti,
  a V100 and a GTX 1650 SUPER, and a GTX 750 Ti (Maxwell) and an RTX 3090 (and, on driver 615, an RTX 2060 and an RTX 3060:
  [dmabuf-615.md](dmabuf-615.md)); two P106-090s (Pascal) imported each other's memory, but on a board that carried
  nothing.

Driver 615:

- Ada, Hopper and Blackwell cards. 615 runs them on the same driver code, so they should behave the same.
- The boot install's reboot on 615 (the reload through `modprobe` was tested, [boot-install.md](boot-install.md)).

Other driver versions:

- The 580 version on 590.
- 610 and 620: NVIDIA's own installers, which do not carry Ubuntu's kernel 7.0 fixes.
- Ada, Hopper and Blackwell cards.

<a id="which-page-is-yours"></a>
## Which driver and which page for your cards

[The guide](guide.md) covers every card on one page. These are the pages with every detail of a step, by card:

| Your cards | Driver | Follow | Tested |
|---|---|---|---|
| Tesla V100 + a GeForce card (Volta + Ampere, Turing or Pascal), or two V100s; a Maxwell or Pascal card with a newer one | NVIDIA's driver 580 (the closed package: the open modules do not run Volta, Pascal or Maxwell) | [volta-dmabuf.md](volta-dmabuf.md) | **works**: V100 + RTX 3090, V100 + RTX 2060, V100 + GTX 1070 Ti, V100 + GTX 1650 SUPER ([three cards](results/copies.md#v100--gtx-1650-super-volta--turing-tu116-three-cards-in-one-machine)); two V100s; GTX 750 Ti + RTX 3090 ([Maxwell](results/copies.md#gtx-750-ti--rtx-3090-maxwell--ampere-no-v100)) |
| Two or more cards of Turing or newer, any generations | Ubuntu's driver 615 (or 595) | [dmabuf-615.md](dmabuf-615.md) | **works**: RTX 2060 + RTX 3060; three RTX 3090s ([D5](results/copies.md#d5-three-rtx-3090s)) |
| Another driver version (580 open modules, 590, 610, 620) | | [dmabuf-drivers.md](dmabuf-drivers.md) | 580 open modules **works**; 590, 610, 620: the change applies, not run |
| Any of the above, for CUDA programs that exchange data through NCCL: llama.cpp's CUDA backend, PyTorch DDP, vLLM | the same as your cards' row | [nccl.md](nccl.md): the NCCL fork, a drop-in `libnccl.so.2` | **works**: GPT training 20-26 % faster than stock NCCL through system RAM (V100 + RTX 3090, RTX 2060 + V100), vLLM prompts +15-17 % (RTX 2060 + RTX 3090; V100 + RTX 3090 through volta-forever), three RTX 3090s for four hours with every answer identical to stock NCCL; where real CUDA P2P works too, as fast as P2P or faster ([with real CUDA P2P too](nccl.md#with-real-cuda-p2p-too-p2p-for-small-calls-read-mode-for-large-ones)) |
| One model across both cards with llama.cpp | any of the above | [benchmarks/llama](../benchmarks/llama/README.md), [volta-dmabuf.md V6](volta-dmabuf.md#v6-llamacpp-tensor-parallel-with-an-all-reduce-through-shared-video-memory) | **works**: Qwen3.8-27B on V100 + RTX 3090, on RTX 2060 + RTX 3060 and on three RTX 3090s |
