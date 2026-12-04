<a id="nccl-fork-settings-and-how-it-works"></a>
# Every setting of the NCCL fork, and how it works

- **What you get:** every setting of the [NCCL fork](glossary.md#nccl-fork) with its default and what it does on your
  machine, how the pair check and the ordering keep the results right, and the transport's design.
- **Who it is for:** you have the fork running and want to look up a setting, or to know why a default is what it is.
  To set the fork up, follow [nccl.md](nccl.md): this page is its reference.
- **How to use it:** search the page for the setting's name. The first three rows of the table are the ones
  [nccl.md step 3](nccl.md#3-run) sets. The others are for the special cases their rows name.
  [How it works](#how-it-works), at the end, is background.

## Settings

Set them in the environment of your program, the same in every process of a job. Settings named `NCCL_DRMSHARE_*` in
an older setup are still read, each as its `NCCL_VRAMSHARE_*` twin.

The rows speak of collectives: NCCL's exchanges between the cards, of which the
[all-reduce](glossary.md#all-reduce) is the usual one. A rank is one card's part in a job: with one process per card,
that card's process.

| Setting | Default | What it does |
|---|---|---|
| `NCCL_VRAMSHARE_TRANSPORT=1` | off | Turns the transport on: NCCL's data then goes card to card. With none of the `NCCL_VRAMSHARE_` variables set, the fork is NCCL 2.32.7 plus the changes that help every route, CUDA P2P and system RAM too: `ONE_MSG`, `ONE_MSG3`, `ONE_MSG_CHANNELS`, `SMALL_KERNEL`, `HEAD_CACHE`, `FAST_ORDER`, `TUNING_CACHE` and the link speed (`CURRENT_LINK_SPEED`), each with its own switch below. |
| `NCCL_VRAMSHARE_SPLIT_BYTES=<bytes>` | unset | **Two lanes**, so that small collectives keep their speed. Collectives below the size go through NCCL's shared memory in system RAM, about 13 µs for a small all-reduce; larger ones go card to card. Every collective counts: all-gather and reduce-scatter by their total size, broadcast, reduce, send/receive. llama.cpp's generation makes about 128 small all-reduces per token; without the cut each pays the [copy engine](glossary.md#copy-engine)'s 28-45 µs. The usual value is `4194304`, or `2097152` with `release`. **Three cards with one in a slot behind the chipset: `16777216`.** There the copy engines were up to 15 % slower than direct mode at 4-16 MiB, the size of llama.cpp's prompt sums: on three RTX 3090s prompts went from about 1,580 to 1,720 tokens/s, as fast as with CUDA P2P. Two RTX 3090s on the CPU's lanes keep `4194304`: there the copy engines are the faster lane from 4 MiB (`16777216` was within 1 % in llama.cpp). Set it only together with `NCCL_VRAMSHARE_TRANSPORT=1`: alone, it sends large transfers through NCCL's socket network. `auto`: the fork times both lanes when the program starts and sets the cut for the machine (4 MiB, 32 MiB or none); every rank agrees on it, and a failed timing keeps 4 MiB. |
| `NCCL_VRAMSHARE_DIRECT=1` | off | **Direct mode**: small collectives go card to card too. NCCL's kernels, its GPU code, write into the other card's memory themselves, every protocol, no copy engine ([nccl.md](nccl.md#direct-mode-small-calls-card-to-card-too)). With `NCCL_VRAMSHARE_SPLIT_BYTES` only the small lane goes direct and the large lane keeps the copy engines; without it every call goes direct (NCCL's 4 MiB Simple buffer then, and no companion communicator). Set it on every rank: both ends of a connection must agree. Tested on drivers 580 (closed) and 615. Where CUDA cannot map the other card's memory, that pair goes through system RAM instead, with a warning that says why. |
| `NCCL_VRAMSHARE_ONE_MSG` | `1`: up to 4 KiB per channel | **Two cards: small all-reduces in one message instead of two in a row.** Each card sends its part once and adds what arrives, so a small call waits for one crossing instead of two: about 1 µs less, 7-29 % faster up to 512 B. Works over CUDA P2P, system RAM and VRAMShare, with or without `NCCL_VRAMSHARE_TRANSPORT`. `0` turns it off; a number is the limit in bytes per channel (above 8 KiB it was slower). The ranks take the smallest value. |
| `NCCL_VRAMSHARE_ONE_MSG3` | `1`: up to 512 B per channel | **Three cards: tiny all-reduces in two messages instead of four.** 6-28 % faster up to 512 B; from 1-2 KiB it was slower, hence the low limit. Every card adds the three parts in the same order, so all cards get the same bits. `0` turns it off. |
| `NCCL_VRAMSHARE_ONE_MSG_CHANNELS` | `8` | **Two cards: calls a little over the one-message limit go over two or more channels**, each part small enough for one message. An 8 KiB all-reduce took 8.4 µs instead of 9.0 on two RTX 3090s, over CUDA P2P and with VRAMShare alike. The number is the most channels a call is spread over; it never sets up more channels than NCCL has. `0`: NCCL's channel count. |
| `NCCL_VRAMSHARE_SMALL_KERNEL` | `1` | **Small all-reduces of two and three cards on a short kernel of their own.** Carrying the one-message code above made NCCL's main all-reduce kernel slower for every call it ran, even calls that never used that code. Small calls now run on a kernel with only their path, and the main kernel stays as lean as NVIDIA's. On two RTX 3090s over CUDA P2P a 4 KiB call took 6.9 µs instead of 7.5 (NVIDIA's NCCL: 8.2), and three cards' calls up to 384 B 8.0-8.2 µs instead of 8.9-9.1 (10.5-10.9). `0`: every call on the main kernel. |
| `NCCL_VRAMSHARE_TUNING_CACHE` | `1` | **Less CPU work per call.** NCCL works out how to send each call again on every call. The fork keeps the answer for calls it has seen and reuses it when the same call comes again, as in token generation, where every layer sends the same size. Small calls 5-10 % faster when one process drives two or three cards, as llama.cpp does; the choices are the same as without it. `0`: NCCL's own work every time. |
| `NCCL_VRAMSHARE_HEAD_CACHE` | `1` | **Small calls through system RAM and with direct mode start sooner.** Before its first message, every call read how far the other card had got, and on these routes that number lives in system RAM: one trip across the slot per call. The fork keeps the value from the call before, which is enough until the buffer could be full. Small all-reduces 0.5-1 µs faster: on two RTX 3090s 5.9 µs with VRAMShare's direct mode against 6.1 over CUDA P2P; through system RAM 6.5 µs instead of 7.3. Over CUDA P2P nothing changes. `0`: NCCL's read every time. |
| `NCCL_VRAMSHARE_FAST_ORDER` | `1` | **Fewer CPU calls per NCCL call** while a program keeps calling on one CUDA stream, as llama.cpp and PyTorch do: llama.cpp's token generation about 1 % faster. NCCL's own order comes back by itself when the stream changes or a CUDA graph is recorded. `0`: NCCL's own order every time. |
| `NCCL_VRAMSHARE_CURRENT_LINK_SPEED` | `0` | NCCL reads each card's PCIe speed when a program starts. An idle GeForce card runs its link at the lowest speed then, and NCCL plans every later call for that speed: small all-reduces up to 2.4 times slower for as long as the program runs. The fork takes the fastest speed the card and its slot allow instead. `1` keeps NCCL's own reading. |
| `NCCL_VRAMSHARE_P2P_READ` | `1` | **Over CUDA P2P, the cards read instead of write where that is faster**: RTX 30 cards (sm_86) on an AMD host, every pair on the CPU's lanes at PCIe 4.0 x8 or better. That is the guide's `NCCL_P2P_READ_ENABLE=1` without setting it: llama.cpp's prompts about 2.5 % faster on two RTX 3090s. With a card behind the chipset in the job every card writes (reading there cost 26 %). A set `NCCL_P2P_READ_ENABLE` wins. `0` turns it off. |
| `NCCL_VRAMSHARE_LL128` | `1`: AMD hosts | **LL128 over CUDA P2P on PCIe**, for RTX 30 cards (sm_86) on one machine where every pair goes over CUDA P2P. NVIDIA allows this protocol on NVLink only. It was correct on every pair and on three cards, and 15-23 % faster at 128-256 KiB on three RTX 3090s. Checked on an AMD host only, so by default only there; `2` allows it on any host, `0` keeps NVIDIA's rule. `NCCL_VRAMSHARE_LL128_BASE_LAT` (µs, default 11) is its fixed cost in NCCL's choice. |
| `NCCL_VRAMSHARE_P2P_CHANNELS` | `8` | **Two RTX 30 cards over CUDA P2P: 8 channels** instead of NCCL's 2, LL128 kept on NCCL's count: 5-6 % more bandwidth from 2 MiB, all-reduces of 16-32 KiB 5-7 % faster. A set `NCCL_MIN_NCHANNELS` or `NCCL_MIN_CTAS` wins. `0`: NCCL's count. |
| `NCCL_VRAMSHARE_P2P_THREADS` | `1` | **RTX 30 cards over CUDA P2P: NCCL's ring on fewer threads**: LL and Simple on 256 instead of 512, LL128 on 320 instead of 640. Three cards 5-12 % faster at 64-256 KiB, all-gather 13-30 % more bandwidth; two cards 3-5 % at 8-16 KiB. A set `NCCL_NTHREADS` or `NCCL_LL128_NTHREADS` wins. `0`: NVIDIA's counts. |
| `NCCL_VRAMSHARE_ONE_MSG_BIG` | `131072` (bytes per channel) | **Two RTX 30 cards over CUDA P2P: Simple all-reduces in one message** up to 1 MiB with the 8 channels, on 128 threads (`NCCL_VRAMSHARE_ONE_MSG_NTHREADS`), priced at 16 µs (`NCCL_VRAMSHARE_ONE_MSG_SIMPLE_LAT`) so that NCCL takes them over LL128: 16-22 % faster at 128-512 KiB than NCCL's ring. The one-shot below takes most of these sizes first. `0` turns it off. |
| `NCCL_VRAMSHARE_ONESHOT` | `1` | **Two RTX 30 cards over CUDA P2P: an all-reduce of its own** for sums of f32, bf16 and f16. Each card writes its data into the other card's memory, waits once, and adds; where the cards read (`NCCL_VRAMSHARE_ONESHOT_READ`), calls from 128 KiB (`_READ_MIN`) copy into their own memory and the other card reads. Sizes from 12 KiB (`_MIN`) to 1 MiB where the cards read, 512 KiB where they write (`_MAX`). On two RTX 3090s: 64 KiB 29 % faster than NCCL's best path, 16-512 KiB 5-29 %; vLLM with its own all-reduce off within 2 % of it, or faster from batch 64. Works in one process and across processes, and in CUDA graphs. `_BLOCKS` and `_NTHREADS` set its grid. Every rank must use the same settings: the fork compares them and leaves it off if they differ. `0` turns it off. |
| `NCCL_VRAMSHARE_ONESHOTN` | `1` | **RTX 30 cards: the quickest all-reduce, for two or three cards**, over CUDA P2P where LL128 runs on PCIe and over VRAMShare's direct mode on an AMD CPU. Sums of f32, bf16 and f16 from 8 B (`_MIN`) to 384 KiB, 192 KiB for two cards that read each other over CUDA P2P (`_MAX`). Each card writes its data into every other card's memory in 128-byte lines that carry the call's number, so no card waits for a separate signal; three cards add in two steps from 12 KiB (`_TWO_MIN`). Against NVIDIA's NCCL 2.32.7 on two RTX 3090s: the smallest sums 38-40 % faster, 32-128 KiB 43-46 %; on three, 40-45 %. Works in one process and across processes, and in CUDA graphs. `_BLOCKS` and `_NTHREADS` set its grid. Every rank must use the same settings. `2` also allows four to eight cards, and on the direct mode any CPU and any card (not measured); `0` turns it off (`NCCL_VRAMSHARE_ONESHOT=0` turns off both one-shots). |
| `NCCL_VRAMSHARE_ORDER` | `readback` | Leave the default unless your machine qualifies for `release`. It sets how each copy is ordered before its "data ready" mark: [below](#nccl_vramshare_order-readback-or-release). |
| `NCCL_VRAMSHARE_NOREAD=<bus id>` | unset | For a Tesla V100 in a [chipset slot](glossary.md#cpu-slot-cpu-lanes-chipset-slot). With `readback` only: a card whose memory must not be read by the other card. [Below](#nccl_vramshare_noread-a-card-that-must-not-be-read). |
| `NCCL_VRAMSHARE_AUTO_PULL` | on | The fork's choice of read or write mode ([nccl.md](nccl.md#read-or-write-mode-chosen-by-the-fork)). `=0` turns it off: every card then writes into the other. `=2`: each pair of cards chooses on its own; with three or more cards a card may then read on one pair and write on another, slower in a ring. It is off as well with `NCCL_VRAMSHARE_NOREAD` set, `NCCL_VRAMSHARE_CHECK=0` or `NCCL_VRAMSHARE_ORDER=release`. |
| `NCCL_VRAMSHARE_OVER_P2P` | `auto` | Only where CUDA P2P works too: the P2P guide's patched driver with VRAMShare's option in its `nvidia-drm`. `auto`: the large lane takes VRAMShare before P2P where the fork chose read mode, the small lane P2P. `0`: P2P first everywhere. `1`: VRAMShare first on every pair its check passes, for measuring. Set it the same on every rank ([nccl.md](nccl.md#with-real-cuda-p2p-too-p2p-for-small-calls-read-mode-for-large-ones)). |
| `NCCL_VRAMSHARE_CHANNEL_MIX=<d>:<s>` | every channel card to card | For three or more cards that each have their own CPU link. `d` of every `d+s` channels of the large lane go card to card, the other `s` through system RAM. Where every card has its own CPU link, `1:3` with `NCCL_MIN_NCHANNELS=4 NCCL_MAX_NCHANNELS=4` made the fork faster than stock NCCL ([nccl.md](nccl.md#faster-on-cpu-lanes-both-routes-at-once)). |
| `NCCL_VRAMSHARE_CHECK=0` | check on | Leave the check on. `=0` skips the pair check's writes: each card writing 4 MiB into the other before the first connection ([below](#safe-by-default-every-pair-checked-readback-everywhere)). A pair that cannot reach the other then gives wrong results instead of going through system RAM. |
| `NCCL_VRAMSHARE_BUFFSIZE=<bytes>` | 16 MiB (NCCL's 4 MiB in direct mode without the two lanes) | The large lane's Simple buffer. 16 MiB means 2 MiB steps: 4-10 % faster at large sizes than NCCL's 4 MiB. `0` keeps NCCL's size. Used only when every rank asks for the same size and `NCCL_BUFFSIZE` is not set. The small lane keeps NCCL's. |
| `NCCL_VRAMSHARE_SPREAD=1` | one queue | Each NCCL channel's copies on its own Vulkan queue: a few per cent at 4-16 MiB on three RTX 3090s, about 3 % on slow links. |
| `NCCL_VRAMSHARE_BATCH=<n>` | 1 | Up to `n` steps per copy-engine submission, with one read-back. No gain measured so far. |
| `NCCL_VRAMSHARE_PROFILE=1` | off | For finding where time goes. Prints, for each connection when it closes, its steps, MiB, the CPU time to record and submit a step, the time from submission to completion and GB/s. |
| `NCCL_VRAMSHARE_TEST_REFUSE=<a>,<b>` | unset | For testing the fallback: refuses the pair `a` and `b` as if its check had failed. CUDA devices in one process; ranks with one process per GPU. |
| `NCCL_VRAMSHARE_CROSS_SOCKET=1` | off | Takes a pair whose cards sit on two CPUs of an older Intel server (X58, Xeon E5 / E7 up to v4) anyway. By default the fork leaves such a pair on system RAM, which is ten or more times faster there ([troubleshooting](troubleshooting.md#two-cards-on-two-cpu-sockets-slower-than-system-ram)). For measuring. |
| `NCCL_VRAMSHARE_TEST_SYSFS=<dir>` | unset | For testing the refusal above without such a machine: the fork reads the cards' root ports from `<dir>/<bus id>` (a made-up copy of `/sys/bus/pci/devices`) instead. |
| `NCCL_VRAMSHARE_TEST_NO_IMPORT=<CUDA device>` | unset | For testing direct mode's fallback: that card's import of the other card's memory fails, as on a driver without it, and its pairs go through system RAM. |

<a id="nccl_drmshare_order-readback-or-release"></a>
### NCCL_VRAMSHARE_ORDER: readback or release

**Leave the default, `readback`, unless your machine meets both conditions of the third point below.**

- **`readback`**, the default: **0 wrong on every machine and link tested, slow ones included.** It was 0.5 % behind
  `release` in llama.cpp on a Tesla V100 + RTX 3090. How it orders: after each copy, 4 bytes are read back from the
  destination. A PCIe read cannot pass the writes before it.
- **`release` lets wrong data through whenever a link that carries peer writes is slow, in this program or another
  one on the same machine**: a USB x1 [riser](glossary.md#riser-oculink-bifurcation-splitter), a port running at
  2.5 GT/s ([tests](results/nccl.md#the-pair-check-and-readback-tests)). It did on a GTX 750 Ti behind a chipset
  ([Maxwell](results/nccl.md#maxwell-a-gtx-750-ti-with-an-rtx-3090)). How it orders: every card writes its own data
  into the other, each copy followed by Vulkan's release of that memory to the other device. It reads nothing across.
- **Use `release` only** where every card's link runs at 8 GT/s and
  [x4](glossary.md#pcie-slot-lanes-x4-x8-x16) or wider, and after the stale-step test
  ([step 5](nccl.md#5-check-that-the-results-are-right)) passed with it on your cards. The fork's log names each
  pair's slowest links ([step 4](nccl.md#4-check-that-it-is-used)), and the fork warns when it sees a slow link on a
  pair with `release` set.
- **`none`**: no ordering, for reproducing the first version's bug only.

<a id="nccl_drmshare_noread-a-card-that-must-not-be-read"></a>
### NCCL_VRAMSHARE_NOREAD: a card that must not be read

**Set it only for a Tesla V100 in a chipset slot, and name that card alone.**

- It is for a **Tesla V100 in a chipset slot**, which can freeze when another card reads its memory in large bursts
  ([troubleshooting](troubleshooting.md#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory)).
  `readback` reads 4 bytes per step there, far from the 1 MiB bursts that stopped it; 4 and 64 KiB bursts never did.
  That layout was not tested with the read-backs: set it to be sure.
- The value is the bus id from `nvidia-smi --query-gpu=name,pci.bus_id --format=csv`, or any unique part of it
  (`04:00`). It names every card whose bus id contains it, so a part all cards share (`0000:`) names them all.
- **Never name both cards of a pair where one is behind an AMD chipset.** Both copy engines then read each other's
  memory through the chipset at once. On a B550 board with an RTX 3090 behind the chipset and an RTX 2060 on CPU
  lanes, that reset the machine ([troubleshooting](troubleshooting.md#the-machine-resets-data-fabric-sync-flood)).
- With a Tesla V100 on CPU lanes in the RTX 2060's place, the pair ran, but at 0.9 GB/s against 2.7 for writes.
  Between two cards on CPU ports of one split slot, both reading was faster than writing: 2.74 against 2.10 GB/s. One
  run each.
- With `readback` only. The named card fetches its data itself instead of being read by the other card. That is
  slower: its copy engine then works both directions. `release` never reads across.
- The fork picks reading by itself where it is faster and both cards sit on CPU ports (`NCCL_VRAMSHARE_AUTO_PULL`).
  Setting `NCCL_VRAMSHARE_NOREAD` turns that choice off, and yours applies.

## Safe by default: every pair checked, `readback` everywhere

The fork does two things on its own:

- **It checks every pair before using it.** Before the first connection between two cards, each card writes 4 MiB into
  the other's memory, reads the end of it back across, and the other card checks its own memory word for word. A pair
  that fails is named in a warning and **goes through system RAM** instead: two cards behind one chipset (their writes
  to each other vanish without an error), or a card whose memory cannot be imported (VRAMShare's module not loaded).
  This works on the two lanes' large lane (`NCCL_VRAMSHARE_SPLIT_BYTES`); with every size card to card and
  `NCCL_SHM_DISABLE=1` there is no other route, and NCCL stops with an error instead of giving wrong results.
- **It uses `readback` for every pair.** `release` stays as an opt-in (`NCCL_VRAMSHARE_ORDER=release`), for machines
  where every card's link is fast.

## How it works

- **The transport** (`src/transport/vramshare.cc`) follows NCCL's P2P transport in its copy-engine mode. The receiving
  card's buffer is Vulkan memory exported twice: as a [dma-buf](glossary.md#dma-buf), which the sending card's Vulkan
  imports through VRAMShare, and as a file descriptor that the receiving card's CUDA maps for NCCL's kernel. The
  sending kernel writes each step into a local buffer; NCCL's proxy thread copies the step across with a copy engine,
  waits for its fence, and then raises the "data ready" mark that the receiving kernel polls.
- **Direct mode** (`NCCL_VRAMSHARE_DIRECT=1`) follows NCCL's P2P transport in its write mode instead. The receiving
  card's buffers (NCCL's receive header with the "data ready" mark, then the LL, LL128 and Simple buffers) are one Vulkan
  allocation exported as a dma-buf. The sending card's render node imports it through VRAMShare, NVIDIA's
  `DRM_IOCTL_NVIDIA_GEM_EXPORT_DMABUF_MEMORY` puts the driver object behind that import into a `/dev/nvidiactl` file
  descriptor, and the sending card's CUDA imports that as an opaque file descriptor (`vramshareCudaImport`). NCCL's
  sending kernel then writes the data and the mark into the receiving card's memory itself, on one path, so the mark
  cannot pass the data: every protocol, no proxy thread, no copy engine. The sender's "slot free" counter stays in
  shared system RAM. Both ends decide the mode alike (`vramshareCommDirect`: every rank has it on; with the two lanes
  only on the companion).
- **The pair check** (`vramsharePair`, from NCCL's `canConnect`, once per pair): each card writes 4 MiB into the other's
  memory through VRAMShare and reads the last 16 bytes back, and the receiving card copies its own memory out and
  compares every word. A pair that fails is refused; on the large lane NCCL then tries its shared-memory transport,
  which comes after VRAMShare there. Both ends of a connection get the same answer. The links (each card's PCIe path to
  its root port in sysfs) are read for the log, and for a warning when `release` is set on a slow one. For two cards
  whose sysfs path has no bridge between the card and its CPU root port, the check then times writes and reads across
  (128 MiB each way, both cards at once) and records whether reads are 15 % faster; read mode when that holds for
  every pair of the job's cards on the machine (with one process per GPU every rank tells the others its pairs'
  results) ([read or write mode](nccl.md#read-or-write-mode-chosen-by-the-fork)).
- **Ordering.** `readback` (default): after each copy, 4 bytes are read back from the destination (a PCIe read cannot
  pass the writes before it); a card in `NCCL_VRAMSHARE_NOREAD` fetches the data itself instead, so it is never read
  across; a pair in read mode works the same way, both cards fetching. `release` (opt-in): every card pushes, and each
  copy ends with a Vulkan queue-family release to the other device. Each card has two copy queues, so pushing and
  fetching run side by side.
- **One process per GPU.** The receiving card's buffer is still Vulkan memory exported as a dma-buf; its file
  descriptor crosses to the sending process through NCCL's own proxy socket, where the sending card's Vulkan imports
  it, and the "data ready" flags live in NCCL's shareable memory in system RAM. Pairs inside one process keep the
  one-process path.
- **Simple protocol only.** NCCL's LL and LL128 protocols put their flags inside the data, which needs writes to land
  in order; a copy engine does not promise that. The small lane, which uses LL, stays on NCCL's shared memory.
- **Two lanes** (`NCCL_VRAMSHARE_SPLIT_BYTES`): each communicator gets a companion over the same cards that may use
  only NCCL's P2P and shared-memory transports; every collective below the cut goes to the companion (all-gather and
  reduce-scatter by their total size). The companion never shares the parent's resources.
- **No CUDA call in the proxy's copy loop**: a CUDA call there can wait on a driver lock held by the program's own
  thread while it loads a CUDA module, while NCCL's kernel waits for the proxy: a hang.
- **Why not real P2P?** CUDA cannot be given a pointer into the other card's memory on this pair: no peer access
  between two generations, CUDA's dma-buf import exists only on Tegra Thor, and NVIDIA's closed 580 driver refuses to
  register another card's [memory window](glossary.md#bar1-the-memory-window) as I/O memory. Vulkan, through
  VRAMShare, can reach it: hence copy engines.
