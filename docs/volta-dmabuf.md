<a id="vramshare-on-driver-580-a-tesla-v100-pascal-or-maxwell-card-beside-another-generation"></a>
<a id="volta--ampere-memory-sharing-between-a-tesla-v100-and-an-rtx-3090"></a>
# A Tesla V100, a Pascal or a Maxwell card beside another generation: the driver 580 steps in detail

- **What you get:** your older card and a card of another generation copy straight into each other's memory, with no
  [detour through system RAM](glossary.md#the-detour-through-system-ram). Vulkan programs use that directly. CUDA
  programs use it through the [NCCL fork](nccl.md).
- **Who it is for:** a machine with a card that needs NVIDIA's closed driver 580: a Tesla V100 (Volta), a
  [Pascal](glossary.md#card-generations) card such as a GTX 1070 Ti, or a Maxwell card such as a GTX 750 Ti. With
  Turing and newer cards only (RTX 20, GTX 16, RTX 30 and later), go to [dmabuf-615.md](dmabuf-615.md).
- **What you need first:** the machine set up ([machine-setup.md](machine-setup.md)), and a console or SSH: V3 stops
  the desktop until the next reboot.

The whole path, from the BIOS to your program running, is on one page: [guide.md](guide.md). This page has every
detail of the driver 580 steps. Come here when a guide step does not fit your machine:

| Guide step | Its details here |
|---|---|
| [Step 5](guide.md#5-install-the-driver), the driver | [V1](#v1-switch-to-nvidias-closed-580-driver): the switch from another NVIDIA driver |
| [Step 6](guide.md#6-build-vramshares-nvidia-drm), the build | [V2](#v2-build-nvidia-drm-with-the-option) |
| [Step 7](guide.md#7-load-it-until-the-next-reboot), the load | [V3](#v3-load-it-until-the-next-reboot) |
| [Step 8](guide.md#8-copy-between-the-two-cards), the copy test | [V4](#v4-test-each-card-writes-and-reads-the-others-memory): also both directions at once, and the comparison with system RAM |
| [Step 9](guide.md#9-run-your-program), Vulkan programs | [V6](#v6-llamacpp-tensor-parallel-with-an-all-reduce-through-shared-video-memory): llama.cpp's Vulkan backend |
| [Step 10](guide.md#10-load-it-at-every-boot), every boot | [boot-install.md](boot-install.md) |

CUDA refuses [peer access](glossary.md#p2p-peer-to-peer-peer-access) between two generations: it will not let one
card reach the other's memory. `nvidia-smi topo -p2p` says [`NS`](glossary.md#ok-gns-cns-tns-ns), not supported. The
P2P guide's patched driver cannot run these cards either. VRAMShare's option in `nvidia-drm` lets each card copy
straight into the other's memory instead. It touches no NVIDIA binary. This is memory sharing, not CUDA P2P:
[how-it-works.md](how-it-works.md#what-this-is-and-what-it-is-not) explains the difference.

The examples are from the test rig's Tesla V100 + RTX 3090. The same steps ran with an RTX 2060, a GTX 1070 Ti, a
GTX 1650 SUPER, a GTX 750 Ti and a second V100. Every pair and its numbers: [results/copies.md](results/copies.md).

## Before you start

- **The machine is set up**: BIOS, IOMMU in passthrough mode, memory windows. [machine-setup.md](machine-setup.md)
  has every step. The V100's 32 GB window needs **Above 4G Decoding** on.
- **A Tesla V100 PCIe has no fan.** Give it airflow straight through its fins. It takes an 8-pin CPU (EPS) power
  plug, not a PCIe one.
- **Where the V100 sits matters** if other cards read its memory. In a
  [slot wired through the chipset](glossary.md#cpu-slot-cpu-lanes-chipset-slot) it can freeze
  ([troubleshooting](troubleshooting.md#a-tesla-v100-in-a-chipset-slot-freezes-xid-62-while-another-card-reads-its-memory)).
  A CPU slot is safe.

## V1. Switch to NVIDIA's closed 580 driver

This puts the one driver on the machine that runs your older card. Only NVIDIA's
[closed package](glossary.md#closed-driver-open-kernel-modules) runs a Tesla V100 (Volta), Pascal and Maxwell cards.
The commands below note what is installed, release the holds, remove the P2P guide's driver 615, install 580 with its
kernel source, hold it and reboot. On a machine without another NVIDIA driver, the last three lines are enough.

```bash
dpkg -l | awk '/^(ii|hi)/ && /nvidia/ {print $1, $2, $3}' > ~/nvidia-packages-before-580.txt
apt-mark showhold > ~/holds-before-580.txt
sudo apt-mark unhold $(cat ~/holds-before-580.txt)
sudo apt purge $(dpkg -l | awk '/^(ii|hi)/ && /-615/ {print $2}')
sudo apt install nvidia-driver-580 nvidia-kernel-source-580
sudo apt-mark hold $(dpkg -l | awk '/^(ii|hi)/ && /-580/ {print $2}')
sudo reboot
```

Expected, after the reboot:

- `nvidia-smi` lists both cards with driver 580.178.04.
- `nvidia-smi topo -p2p r` says `NS` for the pair.
- `/usr/src/nvidia-580.178.04` exists.

The way back to the driver you had is in [Undo](#undo). The P2P guide makes the same switch for Pascal
([pascal-and-volta.md](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus/blob/main/docs/pascal-and-volta.md#the-software-path-on-ubuntu-2604-verified)).
Its `ForceP2P` section is not needed here.

## V2. Build nvidia-drm with the option

This gives you one file, `nvidia-drm.ko`: one [module of the driver](glossary.md#kernel-module-nvidia-drm), with
VRAMShare's option in it. The commands take a copy of the installed driver's source and put the three changed files of
the pinned commit into it. The installed driver stays as it is.

```bash
cd ~/vramshare   # this repository
git submodule update --init --depth 1 tools/open-gpu-kernel-modules-580
cp -a /usr/src/nvidia-580.178.04 ~/nv580-src
cp tools/open-gpu-kernel-modules-580/kernel-open/nvidia-drm/{nvidia-drm-gem.c,nvidia-drm-gem-nvkms-memory.c,nvidia-drm-gem-nvkms-memory.h} ~/nv580-src/nvidia-drm/
make -C ~/nv580-src -j"$(nproc)" SYSSRC=/lib/modules/$(uname -r)/build modules
modinfo -F parm ~/nv580-src/nvidia-drm.ko | grep peer
```

Expected: about 30 seconds of build, and
`peer_vidmem_dmabuf:Export video memory as dma-bufs another GPU can import (P2P through BAR1) (bool)`.

What goes into the build:

- NVIDIA's open `580.178.04` `nvidia-drm` is the closed package's, file for file, except one line
  (`MODULE_LICENSE`, "Dual MIT/GPL" against "MIT"). The three files are not that one.
- The build links NVIDIA's binary parts exactly as shipped, as a normal driver install does.
- Only `nvidia-drm.ko` is used.

## V3. Load it (until the next reboot)

This swaps the changed module in until the next reboot, so that you can test it before anything is installed. The
desktop stops for it: the display manager holds `nvidia-drm`, so stop it first. The first line lets the machine reboot
itself after a kernel crash instead of hanging. It too lasts only until the next reboot.

```bash
sudo sysctl kernel.panic=10 kernel.panic_on_oops=1
sudo systemctl stop display-manager
sudo rmmod nvidia_drm
sudo insmod ~/nv580-src/nvidia-drm.ko modeset=1 fbdev=1 peer_vidmem_dmabuf=1
cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf
```

Expected: `Y`. Undo: reboot, and the stock module loads again.

**Or at every boot**, with the display manager left running: [boot-install.md](boot-install.md). It builds the same
module for the installed driver and every kernel, installs it next to the stock one and rebuilds it after kernel and
driver updates. Test it by hand first (V4).

## V4. Test: each card writes and reads the other's memory

This shows that the data really arrives. [`tools/p2p_dmabuf.cpp`](../tools/p2p_dmabuf.cpp) shares one card's memory
with the other, copies both ways and checks every word. GPU numbers follow the PCI bus order, as `nvidia-smi` counts
them. The first number owns the memory.

```bash
sudo apt install -y libvulkan-dev
cd ~/vramshare/tools
g++ -O2 -std=c++17 p2p_dmabuf.cpp -o p2p_dmabuf -lvulkan
./p2p_dmabuf 0 1 64
./p2p_dmabuf 1 0 64
```

On the test rig (run as root), the V100 as GPU 0:

```
A = Tesla V100-PCIE-32GB (04:00), B = NVIDIA GeForce RTX 3090 (2b:00)
A: 64 MiB in memory type 7 (DEVICE_LOCAL ), heap 0
dma-buf in the kernel: 67108864  ...  nvidia_drm  ...
A fills its exported buffer:     823.3 GB/s
B: imported A's memory
B copies into A:     2.96 GB/s, checked on A: OK (0 wrong words)
B reads from A:      1.14 GB/s, checked on B: OK (0 wrong words)
4-byte copy B -> A:   1.04 us
ALL OK
```

Expected:

- The last line must be `ALL OK`.
- The exporter must say `nvidia_drm`. Plain `drm` means the option is off, and the run stops at
  `B cannot import A's dma-buf: no common memory type`. Repeat V3.
- "A fills its exported buffer" at hundreds of GB/s shows that the buffer is video memory, not system RAM.
- Wrong words mean that the board does not carry the data between these two slots: see [Limits](#limits).

What the test does: Vulkan on GPU A allocates video memory and exports it as a [dma-buf](glossary.md#dma-buf), the
kernel's way to hand memory from one device to another. Vulkan on GPU B imports it. B's
[copy engine](glossary.md#copy-engine) writes into it and reads it back, and every word is checked on the other card.

**Both directions at once**, writes only, from a shared start:

```bash
B=$(mktemp -d)
NO_READ=1 REPS=20 BARRIER=$B ./p2p_dmabuf 0 1 1024 > $B/a.log &
NO_READ=1 REPS=20 BARRIER=$B ./p2p_dmabuf 1 0 1024 > $B/b.log &
until [ -e $B/ready.01 ] && [ -e $B/ready.10 ]; do sleep 0.05; done; touch $B/go; wait
grep -h "copies into" $B/a.log $B/b.log
```

Do not run heavy reads in both directions at once. On the test rig's B550 board they reset the machine
([troubleshooting](troubleshooting.md#the-machine-resets-data-fabric-sync-flood)).

**To compare with the route through system RAM**, [`tools/staged_baseline.cu`](../tools/staged_baseline.cu) times
CUDA's own `cudaMemcpyPeer`, which goes through system RAM for this pair. CUDA 13 cannot build for a Tesla V100
(Volta), so use Ubuntu's `nvidia-cuda-toolkit` (12.4):

```bash
/usr/bin/nvcc -O2 -gencode=arch=compute_70,code=sm_70 -gencode=arch=compute_86,code=sm_86 staged_baseline.cu -o staged_baseline
CUDA_DEVICE_ORDER=PCI_BUS_ID ./staged_baseline 0 1 64
```

<a id="v6-llamacpp-tensor-parallel-with-an-all-reduce-through-shared-video-memory"></a>
## V6. llama.cpp's Vulkan backend: one model across both cards, through shared video memory

For llama.cpp, first consider its CUDA backend built with NCCL ([nccl.md](nccl.md)). It was faster than this Vulkan
route on every pair where both ran. This section is for llama.cpp's Vulkan backend.

The copy of llama.cpp pinned here runs one model across both cards. It can add up each layer's results through
shared video memory instead of system RAM. That adding up is an [all-reduce](glossary.md#all-reduce). The slot layout
decides whether the shared all-reduce gains: with the V100 on the narrow chipset link it gained 18 % on prompts, with
the V100 on x16 it lost ([results](results/llama-vulkan.md)). It needs V3's option.

Build it:

```bash
sudo apt install -y glslc spirv-headers glslang-tools libvulkan-dev cmake build-essential
cd ~/vramshare   # this repository
git submodule update --init --depth 1 tools/llama.cpp
cd tools/llama.cpp
cmake -B build-vk -DGGML_VULKAN=ON -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF
cmake --build build-vk -j6 --target llama-bench llama-perplexity llama-server llama-cli
```

Expected: a build of about 4 minutes. `-j6` is there because the test rig has 8 GB of RAM. Then run it with the
shared all-reduce switched on:

```bash
GGML_VK_ALLREDUCE_P2P=1 ./build-vk/bin/llama-bench -m model.gguf -ngl 99 -sm tensor -p 512,2048 -n 128 -r 5
```

To see which all-reduce ran, add `-v` to `llama-perplexity`. The shared-memory run logs
`ggml_vulkan: all-reduce writes straight into peer VRAM (dma-buf P2P)` and
`P2P all-reduce: ... receive buffer in each device's VRAM`. Without the variable it is upstream's all-reduce through
system RAM.

On this pair llama.cpp numbers the RTX 3090 as `Vulkan0` and the V100 as `Vulkan1`. The V100 has no matrix cores
under Vulkan (`matrix cores: none`), so it is the slow card in this backend.

**What the variable changes.** llama.cpp splits a model across cards by layers (`-sm layer`) or
[tensor-parallel](glossary.md#tensor-parallel-tensor-split-layer-split) (`-sm tensor`). In tensor-parallel mode every
layer is split across both cards, which add up their partial results after each one: an all-reduce. The Vulkan backend
does that all-reduce through system RAM. Each card writes its part into a buffer in system RAM, and the other reads it
back over PCIe.

The copy pinned here as `tools/llama.cpp` adds an opt-in `GGML_VK_ALLREDUCE_P2P=1`. Each card's receive buffer then
lives in its own video memory, shared with the other card through VRAMShare. Each card writes its part straight into
the other's memory, one PCIe trip instead of two, then adds locally. The synchronisation and slot-reuse rules are
upstream's, so the arithmetic is identical.

**What is in the pinned copy:**

- The change is one commit, [`ab88444`](https://github.com/Cinderella-Man/llama.cpp-vramshare/commit/ab884449db7e416625f001d901155aff13d14ff9),
  on top of upstream's `0ce7f213`: 233 lines in five files of `ggml/src/ggml-vulkan`, on the branch
  `vk-allreduce-shared-vram`.
- A second commit, `4edab03`, releases ggml-vulkan's devices at exit. That avoids a crash at exit on driver 615
  ([benchmarks/llama](../benchmarks/llama/README.md#llama-bench-crashes-at-exit-on-driver-615)).
- Four later commits are for llama.cpp's CUDA backend. They change nothing unless their settings are on
  ([nccl.md](nccl.md#faster-llamacpp-vramshares-tensor-parallel-changes)).

## Limits

- **The board must carry the data between the two slots** (peer traffic), as for CUDA P2P. On a mining board with
  PCIe switches nothing arrived, and nothing said so. The same holds between two cards behind one AMD chipset
  ([troubleshooting](troubleshooting.md#on-a-board-that-does-not-carry-peer-traffic)).
- **Vulkan does the copies.** CUDA on the closed 580 driver cannot import a dma-buf, and memory Vulkan imported this
  way cannot be handed on to CUDA. CUDA programs reach it only through the NCCL fork, whose transport copies with
  Vulkan.
- **Loaded by hand, or at every boot.** Loaded by hand (V3), the module is gone after a reboot. The boot install
  ([boot-install.md](boot-install.md)) loads it at every boot; it was tested with reboots on this driver.
- **The display manager has to be stopped** to swap the module by hand. The boot install swaps nothing.
- **Write across, do not read across in bulk.** Reads of the other card's memory are slower and drop at large sizes.
  Heavy reads in both directions at once reset the B550 test rig. A V100 in a chipset slot can freeze when another
  card reads its memory while a program starts or stops on it. In a CPU slot it passed every run.
- **Opt-in at two levels:** the module option and, for llama.cpp, the environment variable. Both default to off.

## Undo

- Reboot: the stock `nvidia-drm` loads again, and the crash settings of V3 are gone. With the boot install:
  `sudo vramshare-boot uninstall --yes`, then reboot ([boot-install.md](boot-install.md#back-to-the-stock-nvidia-drm)).
- Back to the P2P guide's driver 615: remove the 580 packages (`apt-mark unhold`, `apt purge`) and install the 615
  packages again as in [dmabuf-615.md D0](dmabuf-615.md#d0-install-driver-6157109).
  `~/nvidia-packages-before-580.txt` lists what was there.

## Moved from this page

Sections that were on this page, for older links:

| Section | Now in |
|---|---|
| <a id="what-this-is-and-what-it-is-not"></a>What this is, and what it is not | [how-it-works.md](how-it-works.md#what-this-is-and-what-it-is-not) |
| <a id="why-not-the-p2p-guides-driver"></a>Why not the P2P guide's driver | [how-it-works.md](how-it-works.md#why-not-the-p2p-guides-driver) |
| <a id="what-the-closed-580-driver-does-with-the-pair"></a>What the closed 580 driver does with the pair | [how-it-works.md](how-it-works.md#what-the-closed-580-driver-does-with-the-pair) |
| <a id="the-change-one-opt-in-option-in-nvidia-drm"></a>The change: one opt-in option in nvidia-drm | [how-it-works.md](how-it-works.md#the-change-one-opt-in-option-in-nvidia-drm) |
| <a id="nvidias-forcep2p-key-the-kernel-says-yes-cuda-still-says-no"></a>NVIDIA's ForceP2P key: the kernel says yes, CUDA still says no | [how-it-works.md](how-it-works.md#nvidias-forcep2p-key-the-kernel-says-yes-cuda-still-says-no) |
| <a id="credits"></a>Credits | [how-it-works.md](how-it-works.md#credits) |
| <a id="test-rigs"></a>Test rigs | [results/copies.md](results/copies.md#test-rigs) |
| <a id="v5-results"></a>V5. Results | [results/copies.md](results/copies.md#v5-results) |
| <a id="v100--rtx-2060-volta--turing"></a>V100 + RTX 2060 (Volta + Turing) | [results/copies.md](results/copies.md#v100--rtx-2060-volta--turing) |
| <a id="v100--gtx-1070-ti-volta--pascal"></a>V100 + GTX 1070 Ti (Volta + Pascal) | [results/copies.md](results/copies.md#v100--gtx-1070-ti-volta--pascal) |
| <a id="gtx-750-ti--rtx-3090-maxwell--ampere-no-v100"></a>GTX 750 Ti + RTX 3090 (Maxwell + Ampere), no V100 | [results/copies.md](results/copies.md#gtx-750-ti--rtx-3090-maxwell--ampere-no-v100) |
| <a id="v100--gtx-1650-super-volta--turing-tu116-three-cards-in-one-machine"></a>V100 + GTX 1650 SUPER (Volta + Turing TU116), three cards in one machine | [results/copies.md](results/copies.md#v100--gtx-1650-super-volta--turing-tu116-three-cards-in-one-machine) |
| <a id="on-a-board-that-does-not-carry-peer-traffic"></a>On a board that does not carry peer traffic | [troubleshooting.md](troubleshooting.md#on-a-board-that-does-not-carry-peer-traffic) |
| <a id="not-tested-yet"></a>Not tested yet | [compatibility.md](compatibility.md#not-tested-yet) |
