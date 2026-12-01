# Machine setup: BIOS, IOMMU, and a memory window at least as large as each card's memory

Memory sharing moves data through each card's memory window: BAR1, `Region 1` in `lspci`. A card can share only what
fits that window, and the IOMMU must let one card's copies into the other. This page has every step for that. They are
the same as the P2P guide's procedure steps 1, 4, 4b and 16a. Then go on with your driver's page:
[volta-dmabuf.md](volta-dmabuf.md) for a V100, Pascal or Maxwell card on driver 580, or
[dmabuf-615.md](dmabuf-615.md) for Turing and newer on 615.

The whole path, from the BIOS to your program running, is on one page: [guide.md](guide.md). This page has every
detail of the machine setup.

The commands on these pages run from this repository, cloned to `~/vramshare`:

```bash
git clone https://github.com/Cinderella-Man/vramshare.git ~/vramshare
```

## Check the machine with which-setup.py

[`tools/which-setup.py`](../tools/which-setup.py) tells you which setup fits your cards and what is done already. Run it
now and after each step:

```bash
python3 ~/vramshare/tools/which-setup.py
```

Without a clone, the same script runs on its own; Python 3 is all it needs:

```bash
curl -sO https://raw.githubusercontent.com/Cinderella-Man/vramshare/main/tools/which-setup.py && python3 which-setup.py
```

- **What it reads:** each card's generation and where it sits (CPU lanes, the chipset, a switch), BAR1, the IOMMU,
  the driver, whether CUDA offers P2P between each pair now, and whether VRAMShare's option is loaded, by hand or at
  every boot.
- **What it checks against your cards:** cards the driver does not run (a Tesla V100 under the open modules), the
  driver branch (the closed 580 for Volta, Pascal and Maxwell), every CUDA toolkit installed (CUDA 13 cannot build for
  those cards) and PyTorch. Give it `--python <venv>/bin/python` to check that PyTorch has kernels for every card.
- **What it prints:** the setup for each pair: CUDA P2P where it is possible, VRAMShare and its NCCL fork where it is
  not, system RAM between two cards behind one chipset. Then each step, on this page and the next ones, marked done or
  to do. For what is left it prints Ubuntu's commands, to run yourself: for example the closed driver 580 for a Tesla
  V100, a CUDA 12 toolkit, or PyTorch's CUDA 12.6 build.
- **It changes nothing.** `python3 which-setup.py --test` also copies 64 MiB each way between every pair CUDA offers
  P2P for and checks every byte: CUDA saying "OK" does not prove the data arrives.

## 1. BIOS

The names differ between board makers; the test rig's MSI names are given where they differ.

- **Above 4G Decoding: on. Without it nothing larger than 256 MB can be shared.** (MSI: *Above 4G memory/Crypto Currency
  mining*; ASUS, Gigabyte and ASRock: *Above 4G Decoding*.) It lets the firmware place memory windows above 4 GB.
  Without it no card gets a window larger than 256 MB (geforce-bar1-resize, step 3, fails with `No space left on
  device`), and a card with a large window of its own, such as a Tesla V100 (32 GB), cannot get its window at all.
  **Check it again after changing Resizable BAR:** on the test rig's MSI B550, the boot after Re-Size BAR Support was
  switched off never reached the network, and the machine came up normally once Above 4G memory was enabled again.
- **Resizable BAR: on, if the BIOS has it.** (MSI, ASUS, Gigabyte: *Re-Size BAR Support*; on ASRock's AMD boards also
  *C.A.M. (Clever Access Memory)*.) RTX 30 cards and newer then show all their memory. It needs UEFI boot (CSM off). If
  the BIOS has no such option, or the card's vBIOS offers only 256 MB (every Turing card, many RTX 30 cards), step 3
  does the same job without it. Pascal and Maxwell cards keep a fixed 256 MB window (buffers of up to 192-224 MiB).
- **CSM (Compatibility Support Module): off** if you use Resizable BAR from the BIOS; geforce-bar1-resize works either
  way (an outside report with the P2P driver: two RTX 3090s booted in legacy mode on an X99 board with no Resizable BAR
  setting, both enlarged from 256 MB to 32 GB).
- **IOMMU / AMD-Vi (or VT-d): on or auto.** Step 2 puts it in passthrough mode.
- **Secure Boot: off.** VRAMShare's `nvidia-drm` is built on your machine and loaded with `insmod`; with Secure Boot on
  the kernel refuses an unsigned module (or sign it with a key the machine trusts, a MOK).
- **A bifurcation splitter** (several cards in one x16 slot, as in [three-generations.md](results/three-generations.md)): set
  that slot's lane split first (MSI: *PCI_E1 Lanes Configuration*, for example x4x4x4x4) and its speed (MSI: *PCI_E1
  Gen Switch*, Gen3 for a Gen 3 splitter); with the defaults the board finds no card behind it.

## 2. IOMMU in passthrough mode

Every VRAMShare test ran with the IOMMU in passthrough mode. With it translating, CUDA P2P lost copies without any error
on the same machines; VRAMShare was not tested so. Add `iommu=pt` to the kernel command line (Intel:
`intel_iommu=on iommu=pt`):

AMD:

```bash
sudo sed -i 's/^GRUB_CMDLINE_LINUX_DEFAULT="\(.*\)"/GRUB_CMDLINE_LINUX_DEFAULT="\1 iommu=pt"/' /etc/default/grub
```

Intel:

```bash
sudo sed -i 's/^GRUB_CMDLINE_LINUX_DEFAULT="\(.*\)"/GRUB_CMDLINE_LINUX_DEFAULT="\1 intel_iommu=on iommu=pt"/' /etc/default/grub
```

```bash
sudo update-grub && sudo reboot
```

Check: `cat /proc/cmdline` contains `iommu=pt`, and

```bash
sudo dmesg | grep -i 'Default domain type'
```

prints `iommu: Default domain type: Passthrough (set via kernel command line)`.

## 3. A window at least as large as each card's memory

Check each card:

```bash
for d in $(lspci -D -d 10de::0300 | awk '{print $1}') $(lspci -D -d 10de::0302 | awk '{print $1}'); do echo "$d $(sudo lspci -vv -s $d | grep -oE 'Region 1:.*|BAR 1: current size.*' | tr '\n' ' ')"; done
```

- **Every card shows at least its memory** (`[size=32G]` on an RTX 3090 or a Tesla V100, `16G` on an RTX 3080): done.
- **A card shows `[size=256M]`** and the BIOS has a Resizable BAR option that is off: turn it on (step 1), reboot,
  check again.
- **Otherwise** (no BIOS option, or the card offers nothing larger: `supported: 64MB 128MB 256MB`; every Turing card
  and many RTX 30 cards): [geforce-bar1-resize](https://github.com/Cinderella-Man/geforce-bar1-resize) enlarges BAR1 at
  every boot, before the NVIDIA driver loads, through the card's frame-buffer size override in PCI config space
  (`0x610`). Nothing is flashed, a boot without it returns the stock window, and it needs only Above 4G Decoding. A
  Pascal or Maxwell card has no such override and stays at 256 MB; a Tesla V100 already has 32 GiB. The tool picks
  the route per card: in that outside report two RTX 3090s of the same model took different ones, one resized only
  (its capability already listed 32 GiB), the other through `0x610`.

geforce-bar1-resize is a fork of [noon-at-cgn's](https://github.com/noon-at-cgn/geforce-bar1-resize). Its code was
reviewed (no network access, no writes outside its documented files; its optional "layout" kernel module stays unused
here). Pin the reviewed commit:

```bash
cd ~
git clone https://github.com/Cinderella-Man/geforce-bar1-resize.git
cd geforce-bar1-resize
git checkout 5033f430c9d0a9728e24386eb310d51e1f1ee8fd
```

Read-only check, one card at a time, with its memory size (`24G` for an RTX 3090, `12G` or `10G` for an RTX 3080,
`8G`, `6G`, `4G` for the Turing cards):

```bash
sudo scripts/geforce-bar1-resize check --vram 12G 0000:04:00.0
```

The card must show six lines starting with `ok` (S1 to S6) and a `PLAN` line: `arm 0x610 VAL=9, resize to 32768 MiB`
for a 24 GB card (`VAL=8` and 16384 MiB for 10 and 12 GB, `VAL=7` and 8192 MiB for 6 and 8 GB, `VAL=6` and 4096 MiB for
4 GB), or `resize-only to ...` for a card that already lists the size.

Install it with the layout module off, dry run first. The installer records each card's memory while the driver runs,
so the next boot enlarges it:

```bash
sudo ./install.sh --dry-run --layout off --enable
```

```bash
sudo ./install.sh --layout off --enable --yes
```

Programs that map a lot of video memory (llama.cpp's Vulkan backend with Resizable BAR) need the driver's static BAR1
off, `RMForceStaticBar1=0`, on every card ([troubleshooting](troubleshooting.md)). Let the tool write it for every
card, not only for those it enlarges:

```bash
sudo sed -i 's/^DRIVER_OPTION=auto$/DRIVER_OPTION=on/' /etc/geforce-bar1-resize.conf
sudo geforce-bar1-resize driver-option --write
```

The resize has to run before the NVIDIA driver loads. If the initramfs carries the driver (a fresh Ubuntu 26.04 install
builds it with dracut, which adds it), the driver loads first and the resize logs `already bound to nvidia, skip`.
VRAMShare's boot install needs the same, for the same reason ([boot-install.md](boot-install.md)).
Check:

```bash
lsinitramfs /boot/initrd.img-$(uname -r) | grep -E '(^|/)nvidia(-drm|-modeset|-uvm|-peermem)?\.ko' || echo none
```

If it prints modules rather than `none`, leave them out and rebuild:

```bash
echo 'omit_drivers+=" nvidia nvidia-drm nvidia-modeset nvidia-uvm nvidia-peermem "' | sudo tee /etc/dracut.conf.d/90-omit-nvidia.conf
sudo update-initramfs -u -k "$(uname -r)"
```

**Turing cards (RTX 20, GTX 16):** their USB-C controller and UCSI function sit in the same window as BAR1 and block
the resize (`No space left on device`). [`scripts/gpu-usbc-off`](../scripts/gpu-usbc-off) removes only those NVIDIA
functions before the resize (their USB-C port then does not work until the next boot without it):

```bash
cd ~/vramshare   # this repository
sudo install -m 0755 scripts/gpu-usbc-off /usr/local/sbin/gpu-usbc-off
sudo mkdir -p /etc/systemd/system/geforce-bar1-resize.service.d
printf '[Service]\nExecStartPre=/usr/local/sbin/gpu-usbc-off\n' | sudo tee /etc/systemd/system/geforce-bar1-resize.service.d/10-gpu-usbc-off.conf
sudo systemctl daemon-reload
```

Reboot and check:

```bash
sudo reboot
```

```bash
journalctl -b -u geforce-bar1-resize --no-pager -o cat | grep -E 'armed and resized|resized to|skip|failed'
```

Expected, per card: `... armed and resized to ... MiB` (or `resized to ...` for a resize-only card). Then the check at
the top of this step: every `Region 1` at least the card's memory. And the driver must have started on every card:

```bash
sudo dmesg | grep -E 'RmInitAdapter failed|kbusVerifyBar2' || echo clean
```

It must print `clean`. Verified on the test rig: two Turing cards (8 GB and 4 GB) and a Zotac RTX 3080 12 GB with
Resizable BAR off in the BIOS (256 MB to 16 GB, also through `0x610`). On another machine: an RTX 4080 SUPER (Ada) with Resizable BAR off,
256 MB to 16 GB at boot by the plain resize; `0x610` run by hand on it also gave 16, 32 and 64 GiB
([the fork's hardware.md](https://github.com/Cinderella-Man/geforce-bar1-resize/blob/main/docs/hardware.md#ada-0x610-on-an-rtx-4080-super-ad103)).
