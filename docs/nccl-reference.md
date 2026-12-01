# NCCL fork: settings and how it works

The reference for [nccl.md](nccl.md): every setting, the pair check and ordering, and the transport's design.

## Settings

| Setting | Default | What it does |
|---|---|---|
| `NCCL_VRAMSHARE_TRANSPORT=1` | off | Turns the transport on. With none of the `NCCL_VRAMSHARE_` variables set, the fork behaves as NCCL 2.32.7. |
| `NCCL_VRAMSHARE_SPLIT_BYTES=<bytes>` | unset | **Two lanes.** Collectives below the size go through NCCL's shared memory, about 13 µs for a small all-reduce; larger ones go card to card. Every collective counts: all-gather and reduce-scatter by their total size, broadcast, reduce, send/receive. llama.cpp's generation makes about 128 small all-reduces per token; without the cut each pays the copy engine's 28-45 µs. The usual value is `4194304`, or `2097152` with `release`. Set it only together with `NCCL_VRAMSHARE_TRANSPORT=1`: alone, it sends large transfers through NCCL's socket network. |
| `NCCL_VRAMSHARE_DIRECT=1` | off | **Direct mode**: NCCL's kernels write into the other card's memory themselves, every protocol, no copy engine ([nccl.md](nccl.md#direct-mode-small-calls-card-to-card-too)). With `NCCL_VRAMSHARE_SPLIT_BYTES` only the small lane goes direct and the large lane keeps the copy engines; without it every call goes direct (NCCL's 4 MiB Simple buffer then, and no companion communicator). Set it on every rank: both ends of a connection must agree. Tested on drivers 580 (closed) and 615. |
| `NCCL_VRAMSHARE_ORDER` | `readback` | How each copy is ordered before its "data ready" mark: [below](#nccl_vramshare_order-readback-or-release). |
| `NCCL_VRAMSHARE_NOREAD=<bus id>` | unset | With `readback` only: a card whose memory must not be read by the other card. [Below](#nccl_vramshare_noread-a-card-that-must-not-be-read). |
| `NCCL_VRAMSHARE_AUTO_PULL` | on | The fork's choice of read or write mode ([nccl.md](nccl.md#read-or-write-mode-chosen-by-the-fork)). `=0` turns it off: every card then writes into the other. `=2`: each pair of cards chooses on its own; with three or more cards a card may then read on one pair and write on another, slower in a ring. It is off as well with `NCCL_VRAMSHARE_NOREAD` set, `NCCL_VRAMSHARE_CHECK=0` or `NCCL_VRAMSHARE_ORDER=release`. |
| `NCCL_VRAMSHARE_OVER_P2P` | `auto` | Only where CUDA P2P works too: the P2P guide's patched driver with VRAMShare's option in its `nvidia-drm`. `auto`: the large lane takes VRAMShare before P2P where the fork chose read mode, the small lane P2P. `0`: P2P first everywhere. `1`: VRAMShare first on every pair its check passes, for measuring. Set it the same on every rank ([nccl.md](nccl.md#with-real-cuda-p2p-too-p2p-for-small-calls-read-mode-for-large-ones)). |
| `NCCL_VRAMSHARE_CHANNEL_MIX=<d>:<s>` | every channel card to card | `d` of every `d+s` channels of the large lane go card to card, the other `s` through host memory. Where every card has its own CPU link, `1:3` with `NCCL_MIN_NCHANNELS=4 NCCL_MAX_NCHANNELS=4` made the fork faster than stock NCCL ([nccl.md](nccl.md#faster-on-cpu-lanes-both-routes-at-once)). |
| `NCCL_VRAMSHARE_CHECK=0` | check on | Skips the pair check's writes: each card writing 4 MiB into the other before the first connection ([below](#safe-by-default-every-pair-checked-readback-everywhere)). A pair that cannot reach the other then gives wrong results instead of going through host memory. |
| `NCCL_VRAMSHARE_BUFFSIZE=<bytes>` | 16 MiB (NCCL's 4 MiB in direct mode without the two lanes) | The large lane's Simple buffer. 16 MiB means 2 MiB steps: 4-10 % faster at large sizes than NCCL's 4 MiB. `0` keeps NCCL's size. Used only when every rank asks for the same size and `NCCL_BUFFSIZE` is not set. The small lane keeps NCCL's. |
| `NCCL_VRAMSHARE_SPREAD=1` | one queue | Each NCCL channel's copies on its own Vulkan queue: a few per cent at 4-16 MiB on three RTX 3090s, about 3 % on slow links. |
| `NCCL_VRAMSHARE_BATCH=<n>` | 1 | Up to `n` steps per copy-engine submission, with one read-back. No gain measured so far. |
| `NCCL_VRAMSHARE_PROFILE=1` | off | Prints, for each connection when it closes, its steps, MiB, the CPU time to record and submit a step, the time from submission to completion and GB/s: for finding where time goes. |
| `NCCL_VRAMSHARE_TEST_REFUSE=<a>,<b>` | unset | For testing the fallback: refuses the pair `a` and `b` as if its check had failed. CUDA devices in one process; ranks with one process per GPU. |

<a id="nccl_drmshare_order-readback-or-release"></a>
### NCCL_VRAMSHARE_ORDER: readback or release

- **`readback`**, the default: after each copy, 4 bytes are read back from the destination. A PCIe read cannot pass the
  writes before it. **0 wrong on every machine and link tested, slow ones included.** It was 0.5 % behind `release`
  in llama.cpp on a V100 + RTX 3090.
- **`release`**: every card writes its own data into the other, each copy followed by Vulkan's release of that memory
  to the other device. It reads nothing across. **`release` lets wrong data through whenever a link that carries peer
  writes is slow, in this program or another one on the same machine**: a USB x1 riser, a port running at 2.5 GT/s
  ([tests](results/nccl.md#the-pair-check-and-readback-tests)). It did on a GTX 750 Ti behind a chipset
  ([Maxwell](results/nccl.md#maxwell-a-gtx-750-ti-with-an-rtx-3090)).
- **Use `release` only** where every card's link runs at 8 GT/s and x4 or wider, and after the stale-step test
  ([step 5](nccl.md#5-check-that-the-results-are-right)) passed with it on your cards. The fork warns when it sees a
  slow link on a pair with `release` set.
- **`none`**: no ordering, for reproducing the first version's bug only.

<a id="nccl_drmshare_noread-a-card-that-must-not-be-read"></a>
### NCCL_VRAMSHARE_NOREAD: a card that must not be read

- With `readback` only. The named card fetches its data itself instead of being read by the other card. That is
  slower: its copy engine then works both directions. `release` never reads across.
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
- The fork picks reading by itself where it is faster and both cards sit on CPU ports (`NCCL_VRAMSHARE_AUTO_PULL`).
  Setting `NCCL_VRAMSHARE_NOREAD` turns that choice off, and yours applies.

## Safe by default: every pair checked, `readback` everywhere

The fork does two things on its own:

- **It checks every pair before using it.** Before the first connection between two cards, each card writes 4 MiB into
  the other's memory, reads the end of it back across, and the other card checks its own memory word for word. A pair
  that fails is named in a warning and **goes through host memory** instead: two cards behind one chipset (their writes
  to each other vanish without an error), or a card whose memory cannot be imported (VRAMShare's module not loaded).
  This works on the two lanes' large lane (`NCCL_VRAMSHARE_SPLIT_BYTES`); with every size card to card and
  `NCCL_SHM_DISABLE=1` there is no other route, and NCCL stops with an error instead of giving wrong results.
- **It uses `readback` for every pair.** `release` stays as an opt-in (`NCCL_VRAMSHARE_ORDER=release`), for machines
  where every card's link is fast.

## How it works

- **The transport** (`src/transport/vramshare.cc`) follows NCCL's P2P transport in its copy-engine mode. The receiving
  card's buffer is Vulkan memory exported twice: as a dma-buf, which the sending card's Vulkan imports through
  VRAMShare, and as a file descriptor that the receiving card's CUDA maps for NCCL's kernel. The sending kernel writes
  each step into a local buffer; NCCL's proxy thread copies the step across with a copy engine, waits for its fence,
  and then raises the "data ready" mark that the receiving kernel polls.
- **Direct mode** (`NCCL_VRAMSHARE_DIRECT=1`) follows NCCL's P2P transport in its write mode instead. The receiving
  card's buffers (NCCL's receive header with the "data ready" mark, then the LL, LL128 and Simple buffers) are one Vulkan
  allocation exported as a dma-buf. The sending card's render node imports it through VRAMShare, NVIDIA's
  `DRM_IOCTL_NVIDIA_GEM_EXPORT_DMABUF_MEMORY` puts the driver object behind that import into a `/dev/nvidiactl` file
  descriptor, and the sending card's CUDA imports that as an opaque file descriptor (`vramshareCudaImport`). NCCL's
  sending kernel then writes the data and the mark into the receiving card's memory itself, on one path, so the mark
  cannot pass the data: every protocol, no proxy thread, no copy engine. The sender's "slot free" counter stays in
  shared host memory. Both ends decide the mode alike (`vramshareCommDirect`: every rank has it on; with the two lanes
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
- **One process per GPU.** The receiving card's buffer is still Vulkan memory exported as a dma-buf; its file descriptor crosses to the sending process through NCCL's own proxy socket, where the sending card's Vulkan imports it, and the "data ready" flags live in NCCL's shareable host memory. Pairs inside one process keep the one-process path.
- **Simple protocol only.** NCCL's LL and LL128 protocols put their flags inside the data, which needs writes to land
  in order; a copy engine does not promise that. The small lane, which uses LL, stays on NCCL's shared memory.
- **Two lanes** (`NCCL_VRAMSHARE_SPLIT_BYTES`): each communicator gets a companion over the same GPUs that may use only
  NCCL's P2P and shared-memory transports; every collective below the cut goes to the companion (all-gather and
  reduce-scatter by their total size). The companion never shares the parent's resources.
- **No CUDA call in the proxy's copy loop**: a CUDA call there can wait on a driver lock held by the program's own
  thread while it loads a CUDA module, while NCCL's kernel waits for the proxy: a hang.
- **Why not real P2P?** CUDA cannot be given a pointer into the other card's memory on this pair: no peer access
  between two generations, CUDA's dma-buf import exists only on Tegra Thor, and NVIDIA's closed 580 driver refuses to
  register another card's memory window as I/O memory. Vulkan, through VRAMShare, can reach it: hence copy engines.
