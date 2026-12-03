# Troubleshooting

- **What you get:** every problem met so far with VRAMShare and the programs that use it. Each entry says what you
  see, what it means and what to do, then the cause where it is known and how it was found.
- **Who it is for:** you have an error line on the screen, a card or a machine that froze, a copy that did not
  arrive, or a setup that is not faster.
- **How to use it:** search this page for the line you see, or find it in the table. Words you do not know are in the
  [glossary](glossary.md).

| You see | Entry |
|---|---|
| A Tesla V100 stops answering and `nvidia-smi` hangs: `Xid 62`, in the kernel log `NVRM: Xid (PCI:...): 62` | [A Tesla V100 in a chipset slot freezes](#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory) |
| A card reads wrong data for a moment (`0xffffffff`), or a Tesla V100 logs `Xid 32` | [A Tesla V100 in a chipset slot freezes](#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory) |
| A copy finishes without an error, but nothing arrived | [Two cards behind one AMD chipset](#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives), [a board that does not carry traffic between cards](#a-board-that-does-not-carry-traffic-between-cards-the-copy-finishes-nothing-arrives) |
| A card stops answering: `Xid 119`, `Timeout after 45s of waiting for RPC response from GPU GSP`, then `Xid 154`, `GPU Reset Required` | [Two cards behind one AMD chipset](#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives) |
| Two cards on two CPU sockets of a server (an X99, X79 or ProLiant with two Xeons): slower with VRAMShare than without it | [Two cards on two CPU sockets](#two-cards-on-two-cpu-sockets-slower-than-system-ram) |
| The whole machine freezes and resets; the next boot logs `data fabric sync flood` | [The machine resets](#the-machine-resets-data-fabric-sync-flood) |
| A card on an x1 riser falls off the bus when the driver starts: `Xid 79`, `GPU has fallen off the bus`, `RmInitAdapter failed` | [A card on a PCIe x1 riser](#a-card-on-a-pcie-x1-riser-falls-off-the-bus-xid-79-when-the-driver-starts-it) |
| The kernel log fills with `dmaAllocMapping_GM107` lines while a model loads, or `VK_ERROR_OUT_OF_DEVICE_MEMORY` | [Static BAR1](#vulkan-the-kernel-log-fills-with-dmaallocmapping_gm107-cant-alloc-va-space) |
| `peer_vidmem_dmabuf` is missing after a reboot with the boot install: `No such file or directory`, `unknown parameter 'peer_vidmem_dmabuf' ignored`, `no common memory type` | [Boot install](#boot-install-after-a-reboot-peer_vidmem_dmabuf-is-missing) |
| `nvidia-drm is already loaded (from the initramfs?)` | [Boot install](#boot-install-after-a-reboot-peer_vidmem_dmabuf-is-missing) |
| The NCCL fork goes through system RAM only when run as a service or in a container: not faster, and no message | [NCCL in a service](#nccl-every-pair-goes-through-system-ram-only-in-a-service) |
| vLLM or PyTorch is fast in one start and slower in the next, with nothing changed; small NCCL calls two to three times slower than in another run | [NCCL slower in some starts](#nccl-slower-in-some-starts-than-in-others-the-cards-were-idle-when-it-started) |
| Three cards: llama.cpp's prompts slower with VRAMShare than with CUDA P2P (about 8 %), generation as fast | [Three cards: prompts behind CUDA P2P](#three-cards-prompts-behind-cuda-p2p-the-lanes-cut) |

The problems on the hardware side are the same as for [CUDA P2P](glossary.md#p2p-peer-to-peer-peer-access), NVIDIA's
own way for one card to reach another card's memory: a board that does not carry traffic between cards, a chipset
that drops one card's reads of another, the machine reset under heavy reads in both directions. The P2P guide's
[troubleshooting](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/troubleshooting.md)
has the CUDA side.

## A Tesla V100 in a chipset slot freezes (Xid 62) while another card reads its memory

**You see:** the Tesla V100 stops answering. The [kernel log](glossary.md#kernel-log) shows
`NVRM: Xid (PCI:...): 62`, an internal micro-controller halt. An [Xid](glossary.md#xid) is a numbered error line of
NVIDIA's driver. `nvidia-smi` hangs, and programs on the V100 hang inside the driver. The milder form: the reading
card gets wrong data for a moment (every wrong word `0xffffffff`, or data from other places in the same buffer), and
the V100 may log `Xid 32`.

**What it means:** another card was reading the V100's memory through the board's chipset at the moment a program
started or stopped on the V100, and the V100 halted. The V100's memory itself stays correct: a second read straight
after is right.

**What to do:** put a V100 whose memory other cards read in a
[CPU slot](glossary.md#cpu-slot-cpu-lanes-chipset-slot), or only write across. With the
[NCCL fork](glossary.md#nccl-fork), VRAMShare's own build of [NCCL](glossary.md#nccl), `NCCL_VRAMSHARE_NOREAD` names
a card whose memory must not be read
([nccl-reference.md](nccl-reference.md#nccl_vramshare_noread-a-card-that-must-not-be-read)).

After a freeze a normal reboot can hang in the driver's shutdown. A power cycle brings the card back whole. So does
Linux's emergency reboot, which skips that shutdown: `sync`, then `echo b | sudo tee /proc/sysrq-trigger`. It restarts
at once, so save your work first.

**When it happens:** it takes three things at once.

1. The V100 sits in a slot wired through the board's chipset, not in one wired to the CPU.
2. Another card reads the V100's memory in large pieces (1 MiB per copy or more).
3. A program starts or stops on the V100 at that moment: a [Vulkan](glossary.md#cuda-and-vulkan) device or CUDA
   context created or destroyed, or a process ending, whether normally, by a crash or killed.

A loop that keeps starting programs on the V100 during such reads freezes it within seconds. A single program ending
at the wrong moment mostly gives the milder form, sometimes the freeze (7 of 20 killed programs did one or the other in
one test).

**Not affected**, tested:

- writes into the V100's memory: more than 300 runs, every write checked on the V100 during program starts, ends and
  kills. llama.cpp's [all-reduce](glossary.md#all-reduce), the exchange between the cards after every layer, only
  writes into the other card, so it is not affected;
- reads in pieces of 64 KiB or less, each copy on its own (10 runs each);
- the same V100 in a CPU slot (160 runs on two boards);
- RTX 3090s being read, in a CPU slot or behind a chipset (about 380 runs);
- CUDA P2P between two V100s with one of them in the chipset slot (60 runs).

**Cause:** not proven. In the test where it was measured, the frozen V100 logged a PCIe Completion Timeout of its own:
while it sets up or tears down a device it needs answers from [system RAM](glossary.md#system-ram), and the likely
explanation is that these queue behind the other card's read requests in the chipset's PCIe switch until the V100's
micro-controller gives up. It happens inside NVIDIA's closed driver and the card's firmware, so the
[`nvidia-drm`](glossary.md#kernel-module-nvidia-drm) change cannot fix it. Without
[memory sharing](glossary.md#memory-sharing-vramshare) nothing reads the V100's memory this way: CUDA P2P on these
cards did not trigger it.

**How it was found:** seen on [driver 580](glossary.md#driver-580-595-615)
([closed](glossary.md#closed-driver-open-kernel-modules)) with a Tesla V100 in the chipset slot of two AMD desktop
boards (B550 and B450), with an RTX 3090 or another V100 reading its memory through memory sharing.

## Two cards behind one AMD chipset: the copy finishes, nothing arrives

**You see:** the import works and the [copy engine](glossary.md#copy-engine), the part of a card that does the
copying, reports the copy done. But nothing lands, with nothing in the kernel log. With the driver's GSP firmware on,
the card waiting for the reads can stop answering instead: `Xid 119`
(`Timeout after 45s of waiting for RPC response from GPU GSP`) three times, then `Xid 154` (`GPU Reset Required`); it
needs a reboot. GSP firmware runs on a processor on the card. It is the default for the RTX 20 series, the GTX 16
series and newer cards ([Turing](glossary.md#card-generations) and newer).

**What it means:** both cards sit in slots of the board's chipset, and the chipset does not pass data from one of its
slots to another. Every pair that goes through the CPU works.

**What to do:** at most one card behind an AMD chipset; the others on CPU lanes, in slots wired to the CPU. For more
cards than one CPU slot takes, use a [bifurcation splitter](glossary.md#riser-oculink-bifurcation-splitter) in the
CPU slot (one slot divided into several narrower ones), with the board's lane setting to match. Test every new pair with
[V4](volta-dmabuf.md#v4-test-each-card-writes-and-reads-the-others-memory)'s test, which checks every word: a program
that does not check would compute with wrong data.

**Cause:** the chipset's own ports refuse requests from one of its slots to another. The header of the logged packet
(`ECAP_AER+0x1c`) is a completion with status Unsupported Request, sent by the copying card's own chipset port. Reads
get that answer; writes, which get no answer, are dropped the same way. Requests that leave the chipset toward the CPU
are passed on, which is why every pair through the CPU works. The chipset's ports have no ACS (the PCIe feature that
controls how a port forwards traffic between devices), so there is no switch to turn this on. With the
[IOMMU](glossary.md#iommu-passthrough-iommupt) translating instead of in passthrough mode (`iommu=pt` dropped) the
request does leave the chipset, and the CPU sends it back down: the chipset then jammed for 2.5 minutes (network
included) until the RTX 3090 halted (`Xid 62`), and in the other direction the machine hung until a power cycle. Not
a route either.

**How it was found:** seen on the test rig's B550 board (driver 580, closed) with an RTX 3090 in the chipset's x16
slot (PCIe 3.0 x4) and a GTX 1650 SUPER in one of its x1 slots, a Tesla V100 in the CPU slot. V4's test, 1 MiB, every
word checked:

| Pair | Path between the cards | Writes | Reads |
|---|---|---|---|
| Tesla V100 and GTX 1650 SUPER, both ways | through the CPU | 0 wrong (0.21 GB/s, the x1 link's limit) | 0 wrong |
| Tesla V100 and RTX 3090, both ways | through the CPU | 0 wrong (2.9-3.4 GB/s) | 0 wrong |
| RTX 3090 and GTX 1650 SUPER, both ways | **both behind the chipset** | **every word wrong** | **every word wrong** (0.00 GB/s) |

On this AMD board the card that does the copying logs a PCIe Completion Timeout and a Malformed TLP in its error
registers (`lspci -vvv`, `UESta`). On an Intel Z390 (outside report, below) nothing is recorded at all: the firmware
keeps [AER](glossary.md#aer) (the reporting of PCIe errors) from Linux, and even the raw registers of the chipset's
ports and the cards latch nothing. Only a check of the data shows it.

CUDA P2P fails the same way: an outside report on an Intel Z390 with three RTX A2000s (CUDA P2P on the
[stock](glossary.md#stock-driver-patched-driver) driver) lost every write between the two cards on the chipset's root
ports. `nvidia-smi topo -p2p r` said `OK` there, so P2P was [offered](glossary.md#offered-and-verified), and every
pair with the CPU-port card was byte-exact
([the P2P guide's issue #5](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/issues/5)).

<a id="on-a-board-that-does-not-carry-peer-traffic"></a>
## A board that does not carry traffic between cards: the copy finishes, nothing arrives

**You see:** the import works and the copy engine "finishes", but no word arrives. Nothing is logged: no IOMMU fault,
no PCIe error, no GPU error.

**What it means:** the board does not route data from one card to the other. VRAMShare removes NVIDIA's software
refusals, not the hardware's.

**What to do:** run [V4](volta-dmabuf.md#v4-test-each-card-writes-and-reads-the-others-memory)'s test, which checks
every word, on every new board before trusting it. At most one card behind a chipset; more cards need CPU lanes. What
is known per board:
[boards.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/boards.md).

**Cause:** the data still travels from one card to the other over PCIe, and the board has to route it. Some boards do
not.

**How it was found:** tested on the P106-090 mining board from
[pascal-and-volta.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/pascal-and-volta.md#the-test-on-a-mining-box-the-driver-said-yes-the-hardware-said-no):
a Celeron 3865U (Intel Sunrise Point-LP chipset), nine P106-090 behind two ASMedia ASM1184e switches, the IOMMU
translated, driver 580.178.04, with `nvidia-drm` built from [V2](volta-dmabuf.md#v2-build-nvidia-drm-with-the-option)'s
steps. Writes only (`NO_READ=1`), 64 MiB, both directions:

| Path between the two cards | Import | Words that arrived |
|---|---|---|
| Same ASM1184e switch | works | **0 of 16,777,216** |
| Two different switches | works | **0 of 16,777,216** |
| Chipset root port and a card behind a switch | works | **0 of 16,777,216** |

The software side works on Pascal cards such as the P106-090 too: the stock module refused the import, the changed
one accepted it. Then the copy engine "finished" (0.21 GB/s) and nothing arrived, on every path.

Two cards behind one AMD chipset fail the same silent way
([above](#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives)).

## Two cards on two CPU sockets: slower than system RAM

**You see:** on a server board with two CPUs (a dual-socket X99 or X79, an HP ProLiant), two cards that sit on
different CPUs run slower with VRAMShare than without it. Copies between them run at about 0.3 GB/s, and llama.cpp
reads prompts at less than a third of its speed. Every result is still right.

**What it means:** the older Intel server CPUs pass data between a card on one CPU and a card on the other very
slowly. System RAM is ten to forty times faster for that pair. NVIDIA's driver refuses
[CUDA P2P](glossary.md#p2p-peer-to-peer-peer-access) there for the same reason: `nvidia-smi topo -p2p r` says `TNS`.

**What to do:**

- Put both cards in slots of the same CPU, if the board allows it. The board's manual says which slots belong to which
  CPU, and `nvidia-smi topo -m` then shows `PIX`, `PXB`, `NODE` or `PHB` between them instead of `SYS`.
- Otherwise leave that pair on system RAM. The NCCL fork does this by itself from release `.4`: its log says `the
  cards sit on two Intel CPU sockets`. With an older release, leave `NCCL_VRAMSHARE_TRANSPORT` unset on that machine.
- `NCCL_VRAMSHARE_CROSS_SOCKET=1` makes the fork use VRAMShare for such a pair anyway, for measuring.

**Cause:** the X58 and the Xeon E5 / E7 generations up to v4 (Sandy Bridge, Ivy Bridge, Haswell, Broadwell) link their
CPUs with QPI, and data between a card on one CPU and a card on the other crosses that link. Writes into the other
card's memory crawl there, and reads are only a little faster. Newer Xeons (UPI, from the Xeon Scalable generation on)
and two-socket AMD EPYC boards have not been measured.

**How it was found:** an outside report
([the results](results/nccl.md#two-tesla-p40s-on-two-cpu-sockets-of-an-x99-server-works-slower-than-system-ram)): two
Tesla P40s, one on each CPU of a dual-socket X99. VRAMShare wrote into the other card at 0.30 GB/s and read at
0.95 GB/s, against 11.4 GB/s through system RAM. CUDA P2P forced across four Xeon E7 v4 CPUs of an HP DL580, with the
P2P guide's driver, moved the same: 0.24 GB/s writing, 1.3 GB/s reading. The fork's check now refuses a pair whose
cards sit under two different CPUs of these generations, with the same test as NVIDIA's driver.

## The machine resets: `data fabric sync flood`

**You see:** the whole machine freezes and resets. The kernel log just stops, with nothing from the kernel before it;
the machine came back by itself, the cards unharmed. The next boot logs:

```
x86/amd: Previous system reset reason [0x08000800]: an uncorrected error caused a data fabric sync flood event
mce: [Hardware Error]: CPU 1: Machine Check: 0 Bank 5: bea0000000000108
```

(After a normal reboot the first line reads `software wrote 0x6 to reset control register 0xCF9`, with no machine
check.) To look after a reset:

```bash
journalctl -k -b | grep -e "reset reason" -e "Machine Check"
```

**What it means:** two cards were reading each other's memory at the same time, through the board's chipset, and the
AMD CPU stopped on an error it could not recover from.

**What to do:** when one card of a pair is behind an AMD chipset, have each card write into the other's memory rather
than both read. Save your work before trying a new layout.

- With the [NCCL fork](nccl.md), never name both cards of such a pair in `NCCL_VRAMSHARE_NOREAD`: the value names
  every card whose bus id contains it, so use a part only one card's bus id has (`04:00`), not one every card shares
  (`0000:`).
- Naming one card, such as a Tesla V100 in a chipset slot
  ([above](#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory)), keeps the large reads
  to one direction.
- The fork's own choice of read mode ([nccl.md](nccl.md#read-or-write-mode-chosen-by-the-fork)) never reads through a
  chipset: it times reads only between two cards that both sit directly on CPU
  [root ports](glossary.md#root-port-host-bridge-socket), and keeps every pair with a chipset card in write mode.
- Both reading through the chipset is slow as well (0.89 GB/s below); between two cards on CPU lanes, both reading
  ran clean and faster than writing in its one run.
- With CUDA P2P on as well (the P2P guide's patched driver), vLLM's own all-reduce has both cards' kernels read each
  other's memory. Pass `--disable-custom-all-reduce` when a card is behind the chipset or the two cards are different
  chips. Two identical RTX 3090s on an X570's CPU lanes ran it clean
  ([nccl.md](nccl.md#vllm-where-cuda-p2p-works-too-keep-vllms-own-all-reduce)).

**When it happens:** two cards' copy engines read each other's memory at the same time, through the chipset. That is
what `NCCL_VRAMSHARE_NOREAD` does when it names both cards of a pair: each fetches its incoming data from the other's
memory, and neither writes.

**Cause:** not known. A sync flood is how an AMD CPU stops when an error on its internal interconnect (the data fabric)
cannot be recovered; a read whose answer never comes back is a typical way to get one. Both resets on this board had
reads in both directions through the B550 chipset at once, and both had the RTX 2060 in the pair, so either may be the
reason. One run is not enough to tell, and the RTX 3090 + Tesla V100 shows that not every such pair resets.

**How it was found:** seen once, on the test rig's B550 board (Ryzen 9 3900X, NVIDIA's closed 580 with VRAMShare's
`nvidia-drm`, 2026-11-29), with the NCCL fork and both cards of a pair named in `NCCL_VRAMSHARE_NOREAD`: an RTX 3090
behind the chipset (PCIe 3.0 x4) and an RTX 2060 (TU104) on CPU lanes. On the same board, one run each:

| Pair, both cards reading the other's memory at once | Result |
|---|---|
| RTX 3090 behind the chipset + RTX 2060 on CPU lanes | **the machine reset** |
| RTX 3090 behind the chipset + Tesla V100 on CPU lanes | ran its whole test (about 20 s), every result right, at 0.89 GB/s (writing instead: 2.71) |
| RTX 2060 + Tesla V100, both on CPU lanes (two ports of one split slot) | ran, every result right, at 2.74 GB/s (writing instead: 2.10) |

CUDA P2P reset this board the same way, with the same lines, when both cards' kernels read each other's memory at
once with many threads each: a pair of the same RTX 2060 (then behind the chipset) and a GTX 1650 SUPER. CUDA's copy
engines reading both ways at once did not
([the P2P guide's troubleshooting](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/troubleshooting.md#the-machine-resets-data-fabric-sync-flood)).

The fork has chosen its read mode by itself since 2026-11-29. Since then both cards reading ran on pairs of two cards
on CPU root ports in 59 test runs and in the training and vLLM runs of nccl.md (a Tesla V100 + RTX 3090 on two ports
of one split slot, two RTX 3090s on an X570's CPU lanes), without a reset. vLLM's own all-reduce, with CUDA P2P,
ran clean on those two RTX 3090s in about 30 vLLM starts on 2026-12-02, prompts of 1,024 tokens included.

## A card on a PCIe x1 riser falls off the bus (Xid 79) when the driver starts it

**You see:** the card shows up at boot, linked at 2.5 GT/s x1; about 4 seconds after the driver loads, the kernel log
says `NVRM: Xid (PCI:...): 79, GPU has fallen off the bus`, then `RmInitAdapter failed` over and over. Every access
to the dead card stalls a CPU core (`pci_pme_list_scan hogged CPU`, clock-watchdog warnings), `nvidia-smi` and `lspci`
hang, and about 90 seconds after boot the whole machine stops answering.

**What it means:** the [riser](glossary.md#riser-oculink-bifurcation-splitter), the cable that connects the card to a
short slot, does not carry the link speed the driver switches to when it starts the card. The card
[falls off the bus](glossary.md#falls-off-the-bus): it stops answering on its slot.

**What to do:** keep the link at 2.5 GT/s from the start. Some boards have a per-slot speed setting. Where the riser's
slot has none, a one-shot service does it: before the driver loads, it sets the Target Link Speed of the port above
every NVIDIA card on an x1 link to 2.5 GT/s and retrains the link. It is
[`scripts/x1-riser-gen1.sh`](../scripts/x1-riser-gen1.sh) with
[`scripts/x1-riser-gen1.service`](../scripts/x1-riser-gen1.service). Install:

```bash
sudo install -m 0755 scripts/x1-riser-gen1.sh /usr/local/sbin/x1-riser-gen1
sudo install -m 0644 scripts/x1-riser-gen1.service /etc/systemd/system/
sudo systemctl enable x1-riser-gen1.service
```

It only touches cards on an x1 link; undo with `sudo systemctl disable x1-riser-gen1.service`. The NVIDIA module must
not be in the initramfs, the small image the kernel starts from (a fresh Ubuntu 26.04 puts it there: check and fix as
in [machine-setup.md step 3](machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory)), or it loads before
the service runs. The link cannot be fixed from Linux after the fact: once the card is gone, its port cannot be read
either.

**Is a riser close to its limit?** Look at the riser link's correctable errors under load: `lspci -vvv` (`CESta` on the
card and on the port above it) or `/sys/bus/pci/devices/<card>/aer_dev_correctable`. An outside report's USB-cable
riser ran an RTX A2000 at 8 GT/s for a whole run, but that link logged `RxErr` / `BadTLP` while every other link was
clean: it works with no margin. The test rig's riser looked the same at 5 GT/s and logged none at 2.5 GT/s (table
below).

**Cause:** cards idle at 2.5 GT/s and the driver raises the link speed when it starts the card; the riser does not
carry 8 GT/s. GT/s is the speed of a PCIe link: 2.5 GT/s is PCIe 1.0, 5 GT/s is PCIe 2.0 and 8 GT/s is PCIe 3.0.

**How it was found:** seen with a GTX 1650 SUPER on a USB-cable x1 riser (the mining kind) in a chipset x1 slot of the
test rig's B550 board, driver 580. The test rig's B550 only has a speed setting for the CPU slot and a "Chipset Gen
Switch", which set the CPU-to-chipset link to 2.5 GT/s instead (and the board then did not set up its chipset slots
at all: the cards behind it disappeared). What worked is the one-shot service. With it the card started cleanly at
every boot (2.5 GT/s x1, about 0.25 GB/s each way). The same riser at each speed (the cap set before the driver starts
the card: raised later, it is not used):

| Cap | Driver start | Copies, each way | Every word checked | The riser link's correctable errors |
|---|---|---|---|---|
| none (8 GT/s) | the card falls off the bus (`Xid 79`) | | | |
| 5 GT/s (`X1_RISER_SPEED=2`) | fine | 0.42 / 0.38 GB/s | 0 wrong, 32 GB in 60 s both ways | **many** (`RxErr`, `BadTLP`, `BadDLLP`, replay timeouts), from the driver start on |
| 2.5 GT/s (the default) | fine | 0.21 / 0.19 GB/s | 0 wrong, about an hour of traffic | **none** |

At 5 GT/s the link keeps resending damaged packets, which PCIe does by itself, so the data still arrives right, but
there is no margin left; 2.5 GT/s is the safe setting for this riser.

## Vulkan: the kernel log fills with `dmaAllocMapping_GM107: can't alloc VA space`

**You see:** while a model of more than about 4 GB loads onto a card whose
[memory window](glossary.md#bar1-the-memory-window) (BAR1) can hold all of its memory, here an RTX 3060 12 GB with a
16 GB window, the kernel log gets hundreds of `NVRM` lines (1182 for one load of Qwen3.8-27B split across two cards):

```
NVRM: dmaAllocMapping_GM107: can't alloc VA space for mapping.
NVRM: mmuWalkMap: Failed to map VA Range 0x1fd40000 to 0x1fd7ffff. Status = 0x00000040
NVRM: dmaAllocMapping_GM107: can't update VA space for mapping @vaddr=0x1fda0000
NVRM: nvAssertOkFailedNoLog: Assertion failed: Out of memory [NV_ERR_NO_MEMORY] (0x00000051) returned from reusemappingdbMap(&pBar1VaInfo->reuseDb, ...
```

The model still runs and gives the same results. A Vulkan program that allocates host-visible video memory
(`DEVICE_LOCAL | HOST_VISIBLE`) gets `VK_ERROR_OUT_OF_DEVICE_MEMORY` after 4 GiB, although the card has 12 GB:

```bash
g++ -O2 -std=c++17 tools/bar1_probe.cpp -o tools/bar1_probe -lvulkan
sudo tools/bar1_probe 1 1024 11
```

prints `block 4: vkAllocateMemory VkResult -2, stop` and `done: 4 blocks, 4.00 GiB mapped, NVRM lines +73` (the
first argument is the card, in `nvidia-smi` order).

**What it means:** nothing is wrong with the results. The driver keeps all of the card's memory mapped into its memory
window for good, which is called [static BAR1](glossary.md#static-and-dynamic-bar1). Only the rest of the window is
left for what Vulkan maps, and each attempt past it fails inside the driver.

**What to do:** turn static BAR1 off with the driver's per-card key `RMForceStaticBar1=0`, for **every** card, and
reboot. Which way depends on your setup.

**Without [geforce-bar1-resize](glossary.md#geforce-bar1-resize)**, the tool that enlarges a card's memory window at
every boot, write the line yourself (driver 580 and 615; on 595 the per-card form misses a card, use
`NVreg_RegistryDwords="RMForceStaticBar1=0"` there, [dmabuf-drivers.md](dmabuf-drivers.md)). The file name is the one
geforce-bar1-resize uses, so the two never write competing lines:

```bash
LINE=$(for g in $(lspci -D -d 10de::0300 | awk '{print $1}'); do printf 'pci=%s;RMForceStaticBar1=0;' "$g"; done)
echo "options nvidia NVreg_RegistryDwordsPerDevice=\"$LINE\"" | sudo tee /etc/modprobe.d/zz-geforce-bar1-resize.conf
```

If the initramfs carries the NVIDIA driver ([machine-setup.md step 3](machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory)
shows how to check), run `sudo update-initramfs -u` too, or the driver loads with the old options.

**If geforce-bar1-resize is installed**, it writes that file: its default `DRIVER_OPTION=auto` covers only the cards
it enlarged itself; a card with a large window of its own (most RTX 30 and newer with
[Resizable BAR](glossary.md#resizable-bar-above-4g-decoding) on) needs `DRIVER_OPTION=on` in
`/etc/geforce-bar1-resize.conf`, then:

```bash
sudo geforce-bar1-resize driver-option --write
sudo modprobe -c | grep NVreg_RegistryDwordsPerDevice
```

Expected: one `pci=...;RMForceStaticBar1=0;` group per card. After the reboot `tools/bar1_probe 1 1024 11` maps
`11.00 GiB` with `NVRM lines +0`, and the model loads without a line. Speeds in llama.cpp do not change (same numbers
within 1 % on 580 and 595).

**On driver 595 the per-card option misses one card** (why is under Cause, below). On 595, give the key to all cards
at once instead:

```bash
echo 'options nvidia NVreg_RegistryDwords="RMForceStaticBar1=0"' | sudo tee /etc/modprobe.d/zz-static-bar1-off.conf
```

or skip it for one program: `GGML_VK_DISABLE_HOST_VISIBLE_VIDMEM=1` makes llama.cpp use plain video memory (no lines
in the log; its speed was not timed here).

**Or fix 595's per-card option** (tested on the RTX 2060 + RTX 3060): [`patches/595-per-device-registry-keys.diff`](../patches/595-per-device-registry-keys.diff)
puts 615's version of that lookup into 595's `nvidia.ko` (three files of the open part, `common/inc/nv-proto.h`,
`nvidia/nv-pci.c`, `nvidia/os-registry.c`; 38 changed lines). Build it from Ubuntu's copy of the source and load it by
hand; a reboot returns to Ubuntu's module:

```bash
cp -a /usr/src/nvidia-595.99.02 ~/nv595-reg
cd ~/nv595-reg
patch -p1 < ~/vramshare/patches/595-per-device-registry-keys.diff
make -j"$(nproc)" SYSSRC=/lib/modules/$(uname -r)/build modules
sudo systemctl stop gdm nvidia-persistenced
sudo rmmod nvidia_drm nvidia_uvm nvidia_modeset nvidia
sudo insmod nvidia.ko NVreg_RegistryDwordsPerDevice="pci=0000:04:00.0;RMForceStaticBar1=0;pci=0000:2b:00.0;RMForceStaticBar1=0;"
sudo insmod nvidia-modeset.ko
sudo insmod nvidia-uvm.ko
```

Put your own cards' addresses in the `pci=` groups (`lspci -D -d 10de::0300`). `insmod` does not read
`/etc/modprobe.d`, so the keys go on its command line. Then load VRAMShare's `nvidia-drm` as usual (if the stock one
came back with `nvidia-modeset`, `rmmod nvidia_drm` first). Expected: `sudo tools/bar1_probe 1 1024 11` maps
`11.00 GiB` on the RTX 3060 with `NVRM lines +0`, with only the per-card keys; giving only the 3060 a key works too,
and a per-card `RMForceStaticBar1=1` for the first card still reaches it (2 GiB on the RTX 2060). Not published as a
driver branch.

**Cause:** the driver's **static BAR1**. When a card's memory window can hold all of its memory (16 GB window, 12 GB
memory), the driver maps all the memory into the window once, at load, with 2 MB pages. Not every allocation may use
that mapping (`kbusIncreaseStaticBar1Refcount_TU102` in NVIDIA's source: on 580 and 595 only memory with 2 MB pages;
615 relaxes the rule, and Vulkan's memory still does not qualify), so the driver maps Vulkan's host-visible memory into
what is left of the window: 16 - 12 = 4 GB. llama.cpp puts every buffer in host-visible video memory when Resizable
BAR is on. Once those 4 GB are used, every further attempt fails inside the driver (the log lines) and llama.cpp
quietly falls back to plain video memory. A card whose window the driver does not map statically (here the RTX 2060
with its 8 GB window for 6 GB) maps all its memory without a line.

**Why driver 595's per-card option misses one card:** 595 reads `NVreg_RegistryDwordsPerDevice` while it sets up each
card, but looks the card up in its device list before the card is added to it. Each card gets its keys only when a
later card is set up, so the last card the driver finds (here the RTX 3060 at `2b:00.0`) never gets them, and on a
machine with one GPU no card does. 580 and 615 do not have this problem: 580 adds the card first, and 615 matches the
keys against the card being set up (the fix NVIDIA shipped).

**How it was found:** seen with llama.cpp's Vulkan backend on an RTX 3060 12 GB with Resizable BAR (16 GB window) on
driver 580 and 595, with or without memory sharing; measured on 615 too, which logs fewer lines (25 per failed
allocation instead of 73).

## Boot install: after a reboot `peer_vidmem_dmabuf` is missing

**You see:** with the [boot install](glossary.md#trial-load-boot-install) ([boot-install.md](boot-install.md)) in
place, `cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf` says `No such file or directory`, and the kernel log
has `nvidia_drm: unknown parameter 'peer_vidmem_dmabuf' ignored`. The desktop works as before; memory sharing does not
(the import is refused: `no common memory type`).

**What it means:** the stock `nvidia-drm` is loaded. That kernel went back to it, on purpose.

**What to do:** rebuild for every kernel, then reboot:

```bash
sudo vramshare-boot sync
sudo vramshare-boot check
```

`check` must end in `BOOT INSTALL OK` (after `vramshare=off`: `sudo vramshare-boot install --yes`). If the build fails,
its log says why; a driver release the change does not apply to stays on the stock module until VRAMShare has a
version for it ([dmabuf-drivers.md](dmabuf-drivers.md)).

**`nvidia-drm` already loaded from the initramfs:** if `journalctl -b -u vramshare-guard` says
`nvidia-drm is already loaded (from the initramfs?)`, the initramfs carries the NVIDIA driver again (a dracut setting
removed). Leave it out as in
[machine-setup.md step 3](machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory) and reboot.

**Cause:** `vramshare-boot check` names the reason why that kernel went back to the stock module; the usual ones:

- **The driver changed outside apt** (`dpkg -i`, a `dkms` command by hand, a `.run` installer), so VRAMShare's module no
  longer matched it: the boot check (`vramshare-guard.service`) set it aside before udev loaded the driver. Its line in
  `/etc/vramshare/fallbacks.log` and `journalctl -b -u vramshare-guard` say what did not match (`version`, `vermagic`,
  a symbol's version).
- **A rebuild failed** after a kernel or driver update through apt: the new driver's source is missing
  (`/usr/src/nvidia-<version>`), the kernel's headers are missing, or the VRAMShare change does not apply to a new
  driver release. The log is `/var/lib/vramshare/sync-<kernel>.log`.
- **`vramshare=off`** was on the kernel command line once: that kernel stays on the stock module until it is turned on
  again.
- **A new kernel booted before its build**: kernels installed outside apt and its kernel hooks.

<a id="nccl-every-pair-goes-through-host-memory-only-in-a-service"></a>
## NCCL: every pair goes through system RAM, only in a service

**You see:** the NCCL fork with `NCCL_VRAMSHARE_TRANSPORT=1` takes VRAMShare when you run a program yourself, but the
same program started as a systemd service (or in a container) is as slow as through system RAM, and says nothing:
services often leave `NCCL_DEBUG` unset, and the fork's warning is a WARN line.

**What it means:** the user the service runs as cannot open the cards' render nodes, so the fork gets no shared memory
and sends everything through system RAM.

**What to do:** `SupplementaryGroups=render` in the service's unit (or the user in the `render` group, or the render
nodes passed into the container), then restart it. Check while it runs:

```bash
sudo awk 'NR > 3 && /^[0-9]/ {print $1, $5}' /sys/kernel/debug/dma_buf/bufinfo | sort | uniq -c
```

Expected: the fork's buffers. They are exported by `nvidia_drm`, 16 MiB each (`16777216`), one per pair and direction.
From release `v2.32.7-drmshare.2` the fork also writes the first pair without VRAMShare to standard error, once, when
`NCCL_DEBUG` is off ([nccl.md, Check that it is used](nccl.md#4-check-that-it-is-used)).

**Cause:** NVIDIA's Vulkan, which the fork uses for the memory sharing, offers [dma-bufs](glossary.md#dma-buf) (the
shared buffers) only to a process that can open the card's render node, `/dev/dri/renderD*` (group `render`, mode
0660). A desktop login gets access to the cards of its seat; a service user gets none of that.

**How it was found:** seen on three RTX 3090s, 2026-11-30: a model server running as its own user held none of
`nvidia_drm`'s buffers.

## NCCL slower in some starts than in others: the cards were idle when it started

**You see:** the same vLLM or PyTorch run is fast one time and slower the next, with nothing changed. Or NCCL's
all-reduces of 2 KB to 128 KB take two to three times longer than in another run: on two RTX 3090s, 18.5 µs at 2 KB
instead of 7.9. Right before such a start, `nvidia-smi --query-gpu=pcie.link.gen.gpucurrent --format=csv` shows `1`
for the cards.

**What it means:** NCCL planned for slow slots. When a program starts NCCL, NCCL reads how fast each card's slot runs
at that moment. A GeForce card that has nothing to do runs its slot at the lowest speed, PCIe 1.0, to save power, and
speeds up as soon as data moves. NCCL does not read it again: it plans every later call for the slow speed, for as
long as the program runs. NVIDIA's NCCL 2.32.6 and 2.32.7 do this, and so did this fork before its release
`v2.32.7-vramshare.2`, with VRAMShare, over CUDA P2P and through system RAM. In vLLM through system RAM, one of two
starts generated a single stream 17 % slower (211 against 256 tokens/s). llama.cpp starts NCCL after loading the
model, when the cards are busy, and was not hit.

**What to do:** use the fork's release `v2.32.7-vramshare.2` or newer ([nccl.md, step 1](nccl.md#1-get-the-nccl-fork-download-it-or-build-it)).
It takes the fastest speed the card and its slot allow. Expected, with `NCCL_DEBUG=INFO`, in a start on idle cards:
one line per card like `VRAMShare: GPU 0000:0b:00.0 link at 2.5 GT/s PCIe now (idle), modeled at 16.0 GT/s PCIe (its
maximum)`. `NCCL_VRAMSHARE_CURRENT_LINK_SPEED=1` brings NCCL's own reading back.

**How to check which state a run got**, with any NCCL: `NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=TUNING` prints the bandwidth
NCCL assumed for each algorithm. A start on idle cards shows about 0.1 GB/s for Ring; a start on busy cards several
GB/s.

**Cause:** `src/graph/xml.cc` takes a card's link speed from NVML's current PCIe generation, and the slot's maximum
only for devices NVML does not know.

**How it was found:** on three RTX 3090s, 2026-12-01, while comparing NCCL builds: the same build was slow in one
start and fast in the next ([results](results/nccl.md#every-route-release-2)).

## Three cards: prompts behind CUDA P2P (the lanes' cut)

**You see:** with three cards, llama.cpp's prompts are about 8 % slower with VRAMShare than with NVIDIA's NCCL over
CUDA P2P, while token generation is as fast. On three RTX 3090s (an X570 board, the third card in the slot behind the
chipset): 1,580 tokens/s against 1,720 for a 512-token prompt.

**What it means:** the lanes' cut sends the prompt's sums the slower way. With `NCCL_VRAMSHARE_SPLIT_BYTES=4194304`,
calls of 4 MiB and more go by [copy engine](glossary.md#copy-engine). With a card behind the chipset, the copy engines
were up to 15 % slower there than direct mode at 4 to 16 MiB, and llama.cpp's prompt sums are 5 to 10 MiB.

**What to do:** set `NCCL_VRAMSHARE_SPLIT_BYTES=16777216` (with `NCCL_VRAMSHARE_DIRECT=1`). Expected: prompts as fast
as with CUDA P2P (1,720 tokens/s on those three cards), generation unchanged. On two cards in the CPU's slots keep
`4194304`: there the copy engines are the faster lane from 4 MiB. If unsure, run `llama-bench` with each value.

**How it was found:** three RTX 3090s, 2026-12-02, both values and a run with every call direct, two rounds each
([results](results/nccl.md)).
