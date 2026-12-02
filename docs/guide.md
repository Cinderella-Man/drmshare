# Set up VRAMShare, step by step

- **What you get:** llama.cpp, PyTorch or vLLM running one model across cards that CUDA will not connect, with the
  data going card to card instead of through [system RAM](glossary.md#the-detour-through-system-ram).
- **Who it is for:** two or more NVIDIA cards on Ubuntu 26.04, from a GTX 750 Ti (Maxwell) to an RTX 3090 (Ampere).
  Step 1 tells you in a minute whether your cards need this page or [CUDA P2P](glossary.md#p2p-peer-to-peer-peer-access)
  instead.
- **What you need first:** at least one card in a [slot wired to the CPU](glossary.md#cpu-slot-cpu-lanes-chipset-slot)
  (two cards behind the same chipset cannot share), and a console or SSH (step 7 stops the desktop until the next
  reboot).

This one page goes from the BIOS to your program running. Where a step differs by card, it says so. Each step ends
with a check, and links to a page with every detail for when your machine differs. Steps 2 to 8 make the cards share
memory, step 9 makes your program use it, and step 10 keeps it after a reboot. A word you do not know is in
[the glossary](glossary.md).

## 1. Check your machine

Get this repository, then ask your machine:

```bash
git clone https://github.com/Cinderella-Man/vramshare.git ~/vramshare
```

```bash
python3 ~/vramshare/tools/which-setup.py
```

This tells you which setup fits your cards before you change anything. It looks at each card and slot and names the
setup for each pair of cards. It changes nothing.

- **It names CUDA P2P for every pair** (two RTX 3090s, say): follow
  [the P2P guide](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus) instead. CUDA P2P works for every
  CUDA program, with no fork. Once P2P works, and every card sits on CPU lanes, set `NCCL_P2P_READ_ENABLE=1` for your
  programs: each card then reads from the other instead of writing, about 6 % faster on two RTX 3090s. Leave it off
  when a card sits behind the chipset: there it was 43 % slower.
- **It names VRAMShare** (a Tesla V100 with an RTX 3090, say): go on here. It marks each step below as done or to
  do; run it again after each one.

## 2. Set the BIOS

Four settings let the cards show their memory to each other and let you load the module of step 6:

- **Above 4G Decoding: on.** Without it, nothing larger than 256 MB can be shared.
- **Resizable BAR: on**, if the BIOS has it.
- **IOMMU** (AMD-Vi or VT-d): on or auto.
- **Secure Boot: off.** The kernel refuses the module you build in step 6 otherwise.

Board makers name these differently. [machine-setup.md](machine-setup.md#1-bios) lists the names.

## 3. Put the IOMMU in passthrough mode

The [IOMMU](glossary.md#iommu-passthrough-iommupt) decides which device may touch which memory. One kernel option
lets one card's copies into the other. Every VRAMShare test ran with it.

AMD:

```bash
sudo sed -i 's/^GRUB_CMDLINE_LINUX_DEFAULT="\(.*\)"/GRUB_CMDLINE_LINUX_DEFAULT="\1 iommu=pt"/' /etc/default/grub
```

Intel:

```bash
sudo sed -i 's/^GRUB_CMDLINE_LINUX_DEFAULT="\(.*\)"/GRUB_CMDLINE_LINUX_DEFAULT="\1 intel_iommu=on iommu=pt"/' /etc/default/grub
```

Then:

```bash
sudo update-grub && sudo reboot
```

Check: `cat /proc/cmdline` contains `iommu=pt`.

## 4. Check each card's memory window

A card shares only what fits its [memory window](glossary.md#bar1-the-memory-window) (BAR1). This shows how large
each card's window is:

```bash
for d in $(lspci -D -d 10de::0300 | awk '{print $1}') $(lspci -D -d 10de::0302 | awk '{print $1}'); do echo "$d $(sudo lspci -vv -s $d | grep -oE 'Region 1:.*|BAR 1: current size.*' | tr '\n' ' ')"; done
```

- **At least the card's memory** (`[size=32G]` on an RTX 3090 or a Tesla V100): good.
- **`[size=256M]` on a Pascal or Maxwell card:** that window is fixed. Such a card shares buffers of up to about
  200 MB.
- **`[size=256M]` on a Turing or newer card:** enlarge the window first, as in
  [machine-setup.md step 3](machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory).

## 5. Install the driver

VRAMShare runs on NVIDIA's own driver, as Ubuntu packages it. Your oldest card decides which version.

**A Tesla V100, a Pascal or a Maxwell card in the machine:** NVIDIA's closed driver 580. If another NVIDIA driver is
installed, follow [volta-dmabuf.md V1](volta-dmabuf.md#v1-switch-to-nvidias-closed-580-driver) instead: it removes
that one first.

```bash
sudo apt install nvidia-driver-580 nvidia-kernel-source-580
sudo apt-mark hold $(dpkg -l | awk '/^(ii|hi)/ && /-580/ {print $2}')
sudo reboot
```

Check: `nvidia-smi` lists both cards with driver 580.178.04, and `/usr/src/nvidia-580.178.04` exists.

**Only Turing or newer cards:** Ubuntu's open driver 615. Install it by name: `ubuntu-drivers` recommends 595.

```bash
sudo apt install -y nvidia-driver-615-open
```

```bash
sudo reboot
```

Then hold its packages, so that no update moves the driver away from the module you build next:

```bash
dpkg -l | awk '/^ii/ && $2 ~ /615/ {print $2}' | xargs sudo apt-mark hold
```

Check: `cat /proc/driver/nvidia/version` shows `615.71.09`, and `/usr/src/nvidia-615.71.09` exists.

<a id="6-build-drmshares-nvidia-drm"></a>
## 6. Build VRAMShare's nvidia-drm

This builds the one driver module that VRAMShare replaces, [`nvidia-drm`](glossary.md#kernel-module-nvidia-drm), with
the sharing option in it. It copies the driver's own source and puts VRAMShare's three changed files into it. Only
`nvidia-drm.ko` is used. Nothing is installed yet.

Driver 580:

```bash
cd ~/vramshare   # this repository
git submodule update --init --depth 1 tools/open-gpu-kernel-modules-580
cp -a /usr/src/nvidia-580.178.04 ~/nv580-src
cp tools/open-gpu-kernel-modules-580/kernel-open/nvidia-drm/{nvidia-drm-gem.c,nvidia-drm-gem-nvkms-memory.c,nvidia-drm-gem-nvkms-memory.h} ~/nv580-src/nvidia-drm/
make -C ~/nv580-src -j"$(nproc)" SYSSRC=/lib/modules/$(uname -r)/build modules
modinfo -F parm ~/nv580-src/nvidia-drm.ko | grep peer
```

Driver 615 (the two patches are Ubuntu's own build fixes for kernel 7.0):

```bash
cd ~/vramshare   # this repository
git submodule update --init --depth 1 tools/open-gpu-kernel-modules-615
grep -E '^PATCH(_MATCH)?\[' /usr/src/nvidia-615.71.09/dkms.conf
cp -a /usr/src/nvidia-615.71.09 ~/nv615-src
cd ~/nv615-src
for p in buildfix_kernel_7.0-dma_buf_invalidate_mappings.patch buildfix_kernel_7.0-cxl_structs.patch; do patch -p1 < patches/$p; done
cp ~/vramshare/tools/open-gpu-kernel-modules-615/kernel-open/nvidia-drm/{nvidia-drm-gem.c,nvidia-drm-gem-nvkms-memory.c,nvidia-drm-gem-nvkms-memory.h} nvidia-drm/
make -j"$(nproc)" SYSSRC=/lib/modules/$(uname -r)/build modules
modinfo -F parm nvidia-drm.ko | grep peer
```

Expected: about 30 seconds of build, then a line that starts with `peer_vidmem_dmabuf:`. If the 615 build stops at
`field 'cxlds' has incomplete type`, see [dmabuf-615.md D1](dmabuf-615.md#d1-build-nvidia-drm-with-the-option).

## 7. Load it until the next reboot

This swaps the module in by hand, so you can test before anything is installed. A reboot undoes it.

The desktop holds `nvidia-drm`, so it has to stop. The first line makes the machine reboot by itself after a kernel
crash instead of hanging. Driver 615: `~/nv615-src` in place of `~/nv580-src`.

```bash
sudo sysctl kernel.panic=10 kernel.panic_on_oops=1
sudo systemctl stop display-manager
sudo rmmod nvidia_drm
sudo insmod ~/nv580-src/nvidia-drm.ko modeset=1 fbdev=1 peer_vidmem_dmabuf=1
cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf
```

Expected: `Y`. A reboot brings the stock module and the desktop back. Step 10 keeps it for every boot.

## 8. Copy between the two cards

This is the proof that data really crosses between your two cards. The test shares one card's memory with the other,
copies both ways and checks every word:

```bash
sudo apt install -y libvulkan-dev
cd ~/vramshare/tools
g++ -O2 -std=c++17 p2p_dmabuf.cpp -o p2p_dmabuf -lvulkan
./p2p_dmabuf 0 1 64
./p2p_dmabuf 1 0 64
```

The GPU numbers are `nvidia-smi`'s. The first card owns the memory and the second copies into it.

Expected: each run ends with `ALL OK`, and its `dma-buf in the kernel` line says `nvidia_drm`.

- **`B cannot import A's dma-buf: no common memory type`:** the stock module is loaded. Repeat step 7.
- **Wrong words:** the board does not carry traffic between these two slots. See
  [troubleshooting](troubleshooting.md#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives).

## 9. Run your program

Now your programs can use it. CUDA programs (llama.cpp, PyTorch, vLLM) move data between cards through
[NCCL](glossary.md#nccl), and they reach VRAMShare through an NCCL fork: a drop-in `libnccl.so.2` with one more
route. Programs need no change. Get it once:

```bash
R=https://github.com/Cinderella-Man/nccl-vramshare/releases/download/v2.32.7-vramshare.3
A=nccl-vramshare-2.32.7-00dfcb4-cuda12.9-x86_64       # or nccl-vramshare-2.32.7-00dfcb4-cuda13.5-x86_64
wget $R/$A.tar.xz $R/SHA256SUMS
sha256sum -c --ignore-missing SHA256SUMS
tar xf $A.tar.xz
export NCCL_DIR=$PWD/$A                              # lib/libnccl.so.2, include/nccl.h
```

With a Maxwell, Pascal or Volta card in the machine, keep the CUDA 12 build: CUDA 13 dropped them. With Turing or
newer cards only, either build works.

Every program that uses the fork must be able to open the cards' render nodes. Add your user to the `render` group,
then log in again:

```bash
sudo usermod -aG render $USER
```

A systemd service needs `SupplementaryGroups=render` in its unit instead.

### llama.cpp

Use llama.cpp's CUDA backend, built with NCCL. It was faster than the Vulkan backend on every pair where both ran.
Building it needs a CUDA toolkit. With a Tesla V100, a Pascal or a Maxwell card it must be CUDA 12: Ubuntu's
`nvidia-cuda-toolkit` package (12.4) works.

```bash
cd ~/vramshare
git submodule update --init --depth 1 tools/llama.cpp
cmake -S tools/llama.cpp -B tools/llama.cpp/build-cuda -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_CUDA_NCCL=ON \
  -DNCCL_ROOT=$NCCL_DIR -DCMAKE_CUDA_ARCHITECTURES="70;86"
cmake --build tools/llama.cpp/build-cuda -j8 --target llama-bench llama-perplexity llama-server
```

Put your cards' compute capabilities in `CMAKE_CUDA_ARCHITECTURES`: 50 for a GTX 750 Ti, 70 for a V100, 75 Turing,
86 RTX 30, 89 RTX 40. CMake's output must say `Found NCCL`. Then run:

```bash
export LD_LIBRARY_PATH=$NCCL_DIR/lib
export NCCL_VRAMSHARE_TRANSPORT=1
export NCCL_VRAMSHARE_SPLIT_BYTES=4194304    # 2097152 with NCCL_VRAMSHARE_ORDER=release
export NCCL_VRAMSHARE_DIRECT=1               # drivers 580 (closed) and 615; leave it out on others for now
tools/llama.cpp/build-cuda/bin/llama-bench -m model.gguf -ngl 99 -sm tensor -p 2048 -n 128
```

`NCCL_VRAMSHARE_DIRECT=1` sends the small calls card to card too, by NCCL's own kernels instead of system RAM:
token generation as fast as with CUDA P2P ([direct mode](nccl.md#direct-mode-small-calls-card-to-card-too)).

With three cards and one of them in a slot behind the chipset (the third slot on most X570 and B550 boards), set
`NCCL_VRAMSHARE_SPLIT_BYTES=16777216` instead. On three RTX 3090s that made prompts about 9 % faster, as fast as with
CUDA P2P.

Check that it is used: with `NCCL_DEBUG=INFO` the log has `VRAMShare:` lines and connections `via VRAM`.

```bash
NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT tools/llama.cpp/build-cuda/bin/llama-bench -m model.gguf -ngl 99 -sm tensor -p 2048 -n 16 -r 1 2>&1 | grep -E 'VRAMShare|via'
```

On cards with different amounts of memory, split by memory with `-ts`: without it, `-sm tensor` gives every card an
equal share and the smaller card runs out first. The faster settings, a server command and what each line of the log
means: [nccl.md](nccl.md#faster-llamacpp-vramshares-tensor-parallel-changes).

### PyTorch and vLLM

They bring their own NCCL. Point them at the fork:

```bash
export LD_PRELOAD=$NCCL_DIR/lib/libnccl.so.2
export VLLM_NCCL_SO_PATH=$LD_PRELOAD          # vLLM only: its own NCCL wrapper
export NCCL_VRAMSHARE_TRANSPORT=1 NCCL_VRAMSHARE_SPLIT_BYTES=4194304 NCCL_VRAMSHARE_DIRECT=1
torchrun --nproc_per_node=2 train.py
```

Check that it is used: `NCCL_DEBUG=INFO` prints `NCCL version 2.32.7`, not the wheel's, and `via VRAM` lines.

- **With a Tesla V100**, also set `CUDA_DEVICE_MAX_CONNECTIONS=1`. Without it the fork's copies on a V100 slow down.
- **vLLM on a Tesla V100** runs through volta-forever ([how](nccl.md#vllm-on-a-tesla-v100-through-volta-forever)).
  Built from its `main`, in one process: `VF_AUDIT_MAP=libnccl.so.2=$NCCL_DIR/lib/libnccl.so.2 vf vllm serve ...
  --tensor-parallel-size 2`. With its release v0.1.6, one process per card, which
  [tools/vllm-volta](../tools/vllm-volta) starts.
- **vLLM with a Turing card beside an Ampere one** needs `--dtype float16 --attention-backend TRITON_ATTN`.

Everything else these programs need, containers included:
[nccl.md](nccl.md#what-it-needs-beyond-the-one-process-setup).

### Vulkan programs

They use VRAMShare directly, with no fork. llama.cpp's Vulkan backend has a shared-memory all-reduce in the copy pinned
here: [volta-dmabuf.md V6](volta-dmabuf.md#v6-llamacpp-tensor-parallel-with-an-all-reduce-through-shared-video-memory).

## 10. Load it at every boot

This makes the setup permanent, and removable with one command. Until now the module is gone after a reboot. `scripts/vramshare-boot` installs it for every boot, next to the stock
module, and rebuilds it after kernel and driver updates. It builds and checks first, and lists every file it would
write:

```bash
cd ~/vramshare   # this repository
sudo scripts/vramshare-boot install --dry-run
```

```bash
sudo scripts/vramshare-boot install --yes
```

```bash
sudo reboot
```

Check after the reboot, with the desktop running: `cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf` prints
`Y`, and `sudo vramshare-boot check` ends with `BOOT INSTALL OK`. With the P2P guide's patched driver on the same
machine, use its boot install instead: [boot-install.md](boot-install.md#with-the-p2p-guides-patched-driver-one-build-one-install).

To go back to the stock module: `sudo vramshare-boot uninstall --yes`, then reboot.

## When something goes wrong

[troubleshooting.md](troubleshooting.md) lists every problem seen so far, by what you see on the screen.

## Tell us how it went

Working or not, your cards and board help the next reader: every report goes into
[the compatibility table](compatibility.md). Send the output of `python3 ~/vramshare/tools/which-setup.py` and what
happened to [this repository's issues](https://github.com/Cinderella-Man/vramshare/issues).
