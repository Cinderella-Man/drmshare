# Quick start

One machine with two NVIDIA cards that CUDA will not pair, on Ubuntu 26.04. These steps take it from the BIOS to a
copy between the two cards with every word checked. Each step links to its full page, for when your machine differs.

You need:

- **Two cards, at least one of them in a slot wired to the CPU.** Two cards behind the same chipset cannot share.
- **A console or SSH.** Step 7 stops the desktop until the next reboot.

## 1. Get this repository and check the machine

```bash
git clone https://github.com/Cinderella-Man/drmshare.git ~/drmshare
```

```bash
python3 ~/drmshare/tools/which-setup.py
```

It names the setup for each pair of cards and marks each step below as done or to do. It changes nothing. Run it
again after each step.

## 2. Set the BIOS

- **Above 4G Decoding: on.** Without it, nothing larger than 256 MB can be shared.
- **Resizable BAR: on**, if the BIOS has it.
- **IOMMU** (AMD-Vi or VT-d): on or auto.
- **Secure Boot: off.** The kernel refuses the module you build in step 6 otherwise.

Board makers name these differently. [machine-setup.md](machine-setup.md#1-bios) lists the names.

## 3. Put the IOMMU in passthrough mode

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

A card shares only what fits its memory window (BAR1):

```bash
for d in $(lspci -D -d 10de::0300 | awk '{print $1}') $(lspci -D -d 10de::0302 | awk '{print $1}'); do echo "$d $(sudo lspci -vv -s $d | grep -oE 'Region 1:.*|BAR 1: current size.*' | tr '\n' ' ')"; done
```

- **At least the card's memory** (`[size=32G]` on an RTX 3090 or a Tesla V100): good.
- **`[size=256M]` on a Pascal or Maxwell card:** that window is fixed. Such a card shares buffers of up to about
  200 MB.
- **`[size=256M]` on a Turing or newer card:** enlarge the window first, as in
  [machine-setup.md step 3](machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory).

## 5. Install the driver

Your oldest card decides which driver.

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

## 6. Build DRMShare's nvidia-drm

This copies the driver's own source and puts DRMShare's three changed files into it. Only `nvidia-drm.ko` is used.

Driver 580:

```bash
cd ~/drmshare   # this repository
git submodule update --init --depth 1 tools/open-gpu-kernel-modules-580
cp -a /usr/src/nvidia-580.178.04 ~/nv580-src
cp tools/open-gpu-kernel-modules-580/kernel-open/nvidia-drm/{nvidia-drm-gem.c,nvidia-drm-gem-nvkms-memory.c,nvidia-drm-gem-nvkms-memory.h} ~/nv580-src/nvidia-drm/
make -C ~/nv580-src -j"$(nproc)" SYSSRC=/lib/modules/$(uname -r)/build modules
modinfo -F parm ~/nv580-src/nvidia-drm.ko | grep peer
```

Driver 615 (the two patches are Ubuntu's own build fixes for kernel 7.0):

```bash
cd ~/drmshare   # this repository
git submodule update --init --depth 1 tools/open-gpu-kernel-modules-615
grep -E '^PATCH(_MATCH)?\[' /usr/src/nvidia-615.71.09/dkms.conf
cp -a /usr/src/nvidia-615.71.09 ~/nv615-src
cd ~/nv615-src
for p in buildfix_kernel_7.0-dma_buf_invalidate_mappings.patch buildfix_kernel_7.0-cxl_structs.patch; do patch -p1 < patches/$p; done
cp ~/drmshare/tools/open-gpu-kernel-modules-615/kernel-open/nvidia-drm/{nvidia-drm-gem.c,nvidia-drm-gem-nvkms-memory.c,nvidia-drm-gem-nvkms-memory.h} nvidia-drm/
make -j"$(nproc)" SYSSRC=/lib/modules/$(uname -r)/build modules
modinfo -F parm nvidia-drm.ko | grep peer
```

Expected: about 30 seconds of build, then a line that starts with `peer_vidmem_dmabuf:`. If the 615 build stops at
`field 'cxlds' has incomplete type`, see [dmabuf-615.md D1](dmabuf-615.md#d1-build-nvidia-drm-with-the-option).

## 7. Load it until the next reboot

The desktop holds `nvidia-drm`, so it has to stop. The first line makes the machine reboot by itself after a kernel
crash instead of hanging. Driver 615: `~/nv615-src` in place of `~/nv580-src`.

```bash
sudo sysctl kernel.panic=10 kernel.panic_on_oops=1
sudo systemctl stop display-manager
sudo rmmod nvidia_drm
sudo insmod ~/nv580-src/nvidia-drm.ko modeset=1 fbdev=1 peer_vidmem_dmabuf=1
cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf
```

Expected: `Y`. A reboot brings the stock module and the desktop back.

## 8. Copy between the two cards

The test shares one card's memory with the other, copies both ways and checks every word:

```bash
sudo apt install -y libvulkan-dev
cd ~/drmshare/tools
g++ -O2 -std=c++17 p2p_dmabuf.cpp -o p2p_dmabuf -lvulkan
./p2p_dmabuf 0 1 64
./p2p_dmabuf 1 0 64
```

The GPU numbers are `nvidia-smi`'s. The first card owns the memory and the second copies into it.

Expected: each run ends with `ALL OK`, and its `dma-buf in the kernel` line says `nvidia_drm`.

- **`B cannot import A's dma-buf: no common memory type`:** the stock module is loaded. Repeat step 7.
- **Wrong words:** the board does not carry traffic between these two slots. See
  [troubleshooting](troubleshooting.md#two-cards-behind-one-amd-chipset-the-copy-finishes-nothing-arrives).

## Next

- **Load it at every boot**, with the desktop running: [boot-install.md](boot-install.md).
- **CUDA programs** (llama.cpp's CUDA backend, PyTorch, vLLM) use it through the NCCL fork: [nccl.md](nccl.md).
- **llama.cpp's Vulkan backend** with the all-reduce through shared memory:
  [volta-dmabuf.md V6](volta-dmabuf.md#v6-llamacpp-tensor-parallel-with-an-all-reduce-through-shared-video-memory).
- **Back to the stock module:** reboot. Nothing was installed.
