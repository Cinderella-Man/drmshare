<a id="boot-install-vramshares-nvidia-drm-at-every-boot"></a>
# Keep VRAMShare after a reboot: the boot install in detail

- **What you get:** every boot loads VRAMShare's [`nvidia-drm`](glossary.md#kernel-module-nvidia-drm) with its
  option on, with the desktop running as usual. It is rebuilt after kernel and driver updates, and one command takes
  it out again.
- **Who it is for:** VRAMShare works on your cards when loaded by hand, and you want it to stay after a reboot. With
  the P2P guide's patched driver on the same machine, use
  [that driver's own boot install](#with-the-p2p-guides-patched-driver-one-build-one-install) instead.
- **What you need first:** the copy test passed with the module loaded by hand, the driver's source and your kernel's
  headers are installed, the NVIDIA driver is out of the initramfs, and Secure Boot is off. Each one is in
  [Before you start](#before-you-start).

The whole path, from the BIOS to your program running, is on one page: [guide.md](guide.md). This page has every
detail of the boot install, the guide's [step 10](guide.md#10-load-it-at-every-boot): what to prepare, the way back,
what happens at an update, what the tool writes and what was tested.

Loaded by hand ([volta-dmabuf.md V3](volta-dmabuf.md#v3-load-it-until-the-next-reboot),
[dmabuf-615.md D2](dmabuf-615.md#d2-load-it-until-the-next-reboot)), the changed `nvidia-drm` needs the desktop's
display manager stopped, and a reboot brings the [stock](glossary.md#stock-driver-patched-driver) module back.
[`scripts/vramshare-boot`](../scripts/vramshare-boot) installs it instead. Every boot then loads it with
`peer_vidmem_dmabuf=1`, and it stays in step with kernel and driver updates.

What to know before you install:

- It replaces none of the driver's own files. The stock `nvidia-drm` stays where it is.
- The machine goes back to the stock module by itself whenever VRAMShare's module would not fit.
- The same command serves NVIDIA's closed driver 580 (Tesla V100, Pascal, Maxwell) and Ubuntu's open 595 and 615
  (Turing and newer: RTX 20, GTX 16, RTX 30 and later).
- Tested with four reboots on the closed 580 (a Tesla V100 + RTX 3090 + RTX 2060, Ubuntu 26.04, DKMS). On Ubuntu's
  open 615 it was tested without a reboot: installed on three RTX 3090s, then the module loaded through `modprobe` as
  udev loads it at boot. Details: [Tested](#tested).

## Before you start

- **The changed module works on your cards when loaded by hand**: V2-V4 of [volta-dmabuf.md](volta-dmabuf.md) or
  D1-D3 of [dmabuf-615.md](dmabuf-615.md), the copy test with 0 wrong words. Install for the boot only what you have
  tested.
- **The driver's source and your kernel's headers.** `ls -d /usr/src/nvidia-$(modinfo -F version nvidia)` must exist.
  Ubuntu's `nvidia-dkms-*` packages bring it. With Ubuntu's prebuilt modules, install `nvidia-kernel-source-<branch>`
  or `nvidia-kernel-source-<branch>-open` to match. You also need `linux-headers-$(uname -r)`, plus `build-essential`
  and `zstd`.
- **The NVIDIA driver out of the initramfs.** The initramfs is the small image the kernel starts from. A fresh Ubuntu
  26.04 builds the initramfs with dracut, which puts the driver in: the stock `nvidia-drm` then loads before the root
  file system, before the boot check and before VRAMShare's module could. The install refuses in that case and prints
  the fix. Check:

  ```bash
  lsinitramfs /boot/initrd.img-$(uname -r) | grep -E '(^|/)nvidia(-drm|-modeset|-uvm|-peermem)?\.ko' || echo none
  ```

  Expected: `none`. If it prints modules instead, leave them out and rebuild (the same step as
  [machine-setup.md step 3](machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory), for the BAR1 resize):

  ```bash
  echo 'omit_drivers+=" nvidia nvidia-drm nvidia-modeset nvidia-uvm nvidia-peermem "' | sudo tee /etc/dracut.conf.d/90-omit-nvidia.conf
  sudo update-initramfs -u -k "$(uname -r)"
  ```

  The console and boot splash then switch to the NVIDIA driver a few seconds later in the boot.
- **Secure Boot off** ([BIOS](machine-setup.md#1-bios)). With Secure Boot on, the tool signs the module with Ubuntu's
  [MOK](glossary.md#secure-boot-mok), the key DKMS uses (`/var/lib/shim-signed/mok/`). It refuses if none is
  enrolled, and prints how to enroll one. That path was not tested.
- **Not with the P2P guide's patched driver.** The tool refuses when the guide's patched modules own the driver for
  the kernel, as the guide's own boot install (`p2p-install.sh`) refuses a later override of its modules. For both at
  every boot, put VRAMShare's change into the patched build instead and let that one install place all five modules:
  [with the P2P guide's patched driver](#with-the-p2p-guides-patched-driver-one-build-one-install), below.

## Install

Run it from a checkout of this repository (no submodules needed). Start with the dry run:

```bash
cd ~/vramshare   # this repository
sudo scripts/vramshare-boot install --dry-run
```

It builds and checks the module in a temporary directory and lists every file it would write. Then:

```bash
sudo scripts/vramshare-boot install --yes
```

Expected: the checks as `ok` lines, the resolution line
`insmod /lib/modules/<kernel>/updates/vramshare/nvidia-drm.ko peer_vidmem_dmabuf=1 modeset=1`, and
`INSTALLED for <kernel>`. Ubuntu 26.04 sets `modeset=1` in two files, so it may appear twice. The install loads
nothing: the desktop keeps running, and the new module comes with the next boot. Reboot:

```bash
sudo reboot
```

**An install made with `drmshare-boot`:** the same two commands replace it. `install` puts the new files in place,
then moves the old ones (`zz-drmshare.conf`, `drmshare.conf`, `updates/drmshare`, the hooks, the guard service,
`/usr/local/sbin/drmshare-boot`) to `/var/backups/vramshare/<date>/drmshare`. Until then `check` says the old install
is still there, and `uninstall --yes` removes both.

## Check

After the reboot:

```bash
sudo vramshare-boot check
```

Expected: the last line must be
`BOOT INSTALL OK: kernel <kernel> loads VRAMShare's nvidia-drm at boot, and it is loaded now`.

- It prints one `PASS`, `FAIL`, `WARN` or `INFO` line each: installed, the options line, the kernel's line, the file
  `modprobe` takes, the module against the driver, the module loaded now, `peer_vidmem_dmabuf=Y`, the initramfs, other
  kernels, past fallbacks.
- The exit status is the number of `FAIL` lines.
- Without `sudo` it cannot read the initramfs, which Ubuntu keeps root-only, and says so.

```bash
cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf
```

Expected: `Y`, with the display manager running as usual. If the file is missing, see
[troubleshooting](troubleshooting.md#boot-install-after-a-reboot-peer_vidmem_dmabuf-is-missing).

Then run the copy test of V4 or D3, which moves data: the check does not.

## Back to the stock nvidia-drm

- **For one boot**, from the GRUB menu: another kernel (each kernel has its own line), or `vramshare=off` added to the
  kernel command line (`e` in GRUB). `vramshare=off` keeps that kernel on the stock `nvidia-drm` until
  `sudo vramshare-boot install --yes` turns it on again.
- **Option off, module kept**: `sudo scripts/vramshare-boot install --yes --option-off` writes
  `peer_vidmem_dmabuf=0`; the module then behaves exactly like the stock one.
- **Uninstall**:

  ```bash
  sudo vramshare-boot uninstall --yes
  sudo reboot
  ```

  It moves the modules, the depmod.d and modprobe.d files and `/etc/vramshare` to
  `/var/backups/vramshare/<time>-uninstall/`, removes the hooks, the boot check and the tool, and runs `depmod` for
  every kernel. The next boot loads the stock `nvidia-drm`. `vramshare-boot` is gone by then, so check with
  `cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf` (`No such file or directory`) or
  `modinfo -n nvidia-drm` (the stock path, `updates/dkms/...` on a DKMS install).

## Kernel and driver updates

After an update the machine has either VRAMShare's module rebuilt for it, or the stock `nvidia-drm`: a working
driver, without memory sharing.

| Event | What happens |
|---|---|
| A new kernel (apt, unattended-upgrades) | DKMS or Ubuntu's prebuilt package brings the stock driver for it; then the kernel hook (`/etc/kernel/postinst.d/vramshare`) and the apt hook build VRAMShare's `nvidia-drm` for it. If that build fails, the new kernel boots with the stock `nvidia-drm` (no memory sharing, a working driver) |
| A new NVIDIA driver release through apt | the apt hook (`/etc/apt/apt.conf.d/99vramshare`, after every dpkg run apt starts) rebuilds against the new source; if the change does not apply or the build fails, that kernel goes back to the stock `nvidia-drm`, logged in `/etc/vramshare/fallbacks.log` |
| Anything outside apt (`dpkg -i`, a `dkms` command by hand, files copied by hand) | at the next boot, the boot check (`vramshare-guard.service`, before udev loads the driver) finds that the module no longer fits and goes back to the stock `nvidia-drm` for that boot and after; `sudo vramshare-boot sync` rebuilds |
| A kernel removed | its line and directory go (`/etc/kernel/postrm.d/vramshare`) |

- Holding the driver packages, as V1 and D0 do, keeps the driver from moving. Kernels still move, and each new one
  gets its build.
- The hooks run only when something changed and print one line when they build.
- Nothing here is DKMS. DKMS puts its modules in `updates/dkms` and moves other modules of the same name out of its
  way (the stock one, or the P2P guide's), which would leave two packages owning one file.
- The boot check is what keeps a mismatch from costing the display. Without it, a module that the kernel or
  `nvidia-modeset` refuses would leave the machine with no `nvidia-drm` at all for that boot. It needs the NVIDIA
  driver out of the initramfs ([Before you start](#before-you-start)), because a driver loaded from the initramfs
  comes before any check.

## What it does

- **Builds `nvidia-drm` alone** from the installed driver's own source (`/usr/src/nvidia-<version>`, with the fixes
  the driver's `dkms.conf` lists for your kernel, as DKMS applies them) plus the VRAMShare change: the 580 version
  ([`scripts/boot/peer-vidmem-dmabuf-580.diff`](../scripts/boot/peer-vidmem-dmabuf-580.diff)) for drivers 580 and
  590, the 615 version ([`scripts/boot/peer-vidmem-dmabuf-615.diff`](../scripts/boot/peer-vidmem-dmabuf-615.diff)) from
  595 on ([which version for which driver](dmabuf-drivers.md#the-branches)). The two files are the diffs of the commits
  pinned in `tools/open-gpu-kernel-modules-580` and `-615`. The build takes 10-30 seconds. It uses the symbol versions
  of the `nvidia-modeset` and `nvidia` modules your kernel loads, so it fits them however they were built (DKMS,
  Ubuntu's prebuilt packages). Its code and data are byte for byte those of the module a full build of the driver tree
  gives, as in V2 and D1 (compared on the closed 580 and on 615).
- **Checks it before installing**: built for this kernel, the same driver version as the installed `nvidia-modeset`
  (the module refuses to start otherwise), the same license as the stock `nvidia-drm` (the closed 580 and its open
  modules share `/usr/src/nvidia-580.178.04`), every imported symbol present with the right version.
- **Puts it in `/lib/modules/<kernel>/updates/vramshare/`** and adds one line for that kernel to
  `/etc/depmod.d/zz-vramshare.conf`, which makes `modprobe` (and so udev at boot) take it instead of the stock one.
  `/etc/modprobe.d/vramshare.conf` sets `options nvidia-drm peer_vidmem_dmabuf=1`; the stock module ignores that line
  (the kernel logs `nvidia_drm: unknown parameter 'peer_vidmem_dmabuf' ignored`).
- **Does the same for every other installed kernel** that has the driver.
- **Installs what keeps it in step** ([Kernel and driver updates](#kernel-and-driver-updates)) and a boot check.
- **Loads nothing.** The running `nvidia-drm` stays until the next boot, so the display manager is not stopped.

## With the P2P guide's patched driver: one build, one install

This gives you real [CUDA P2P](glossary.md#p2p-peer-to-peer-peer-access) beside VRAMShare at every boot: the
[NCCL fork](glossary.md#nccl-fork) then uses both
([nccl.md](nccl.md#with-real-cuda-p2p-too-p2p-for-small-calls-read-mode-for-large-ones)).

The [P2P guide](https://github.com/Cinderella-Man/how-to-enable-p2p-on-nvidia-gpus)'s patched driver for GeForce RTX 30
cards ([geforce-dynbar1-p2p](https://github.com/Cinderella-Man/geforce-dynbar1-p2p)) changes `nvidia.ko` and leaves
`nvidia-drm` as NVIDIA wrote it. So VRAMShare's change goes into that build, and the patched driver's own boot install
(`contrib/p2p-install.sh`) puts all five modules in place. `vramshare-boot` is not used: it and that install both
override `nvidia-drm` for the kernel, and each refuses the other. Every step is here; the P2P guide explains them at
length (its procedure, steps 1-16).

What it takes: GeForce RTX 30 cards (GA102: RTX 3080, 3080 Ti, 3090, 3090 Ti; other chips are opt-in in the patched
driver). Ubuntu 26.04 with NVIDIA's open driver 615.71.09 (`nvidia-driver-615-open`). **Above 4G Decoding** on in the
BIOS, and Resizable BAR on if it offers it. Secure Boot off. The NVIDIA driver out of the initramfs
([above](#before-you-start)).

1. **Hold the driver**: the patched modules work only with 615.71.09's user space, and an upgrade would leave them
   behind (`nvidia-smi`: "Driver/library version mismatch").

   ```bash
   dpkg -l | awk '/^ii/ && $2 ~ /615/ {print $2}' | xargs sudo apt-mark hold
   ```

2. **[IOMMU](glossary.md#iommu-passthrough-iommupt) in passthrough**: add `iommu=pt` (Intel:
   `intel_iommu=on iommu=pt`) to `GRUB_CMDLINE_LINUX_DEFAULT` in `/etc/default/grub`, then `sudo update-grub`.
3. **[BAR1](glossary.md#bar1-the-memory-window) at least each card's memory, at every boot.**
   `sudo lspci -vv -d 10de: | grep 'Region 1'`: a card at `[size=256M]` gets its window from
   [geforce-bar1-resize](https://github.com/Cinderella-Man/geforce-bar1-resize) (`--vram`: the card's memory, `24G`
   for an RTX 3090):

   ```bash
   git clone https://github.com/Cinderella-Man/geforce-bar1-resize.git ~/geforce-bar1-resize && cd ~/geforce-bar1-resize
   git checkout 5033f430c9d0a9728e24386eb310d51e1f1ee8fd
   sudo scripts/geforce-bar1-resize check --vram 24G <card address>      # per card: six "ok" lines and a PLAN line
   sudo ./install.sh --layout off --enable --yes
   sudo sed -i 's/^DRIVER_OPTION=auto$/DRIVER_OPTION=on/' /etc/geforce-bar1-resize.conf
   sudo geforce-bar1-resize driver-option --write
   ```

   The last line writes `RMForceStaticBar1=0` for every card into `/etc/modprobe.d/zz-geforce-bar1-resize.conf`, which
   the patched driver needs. If the BIOS already gives every card its full window, write that file by hand instead:

   ```bash
   LINE=$(for g in $(lspci -D -d 10de::0300 | awk '{print $1}'); do printf 'pci=%s;RMForceStaticBar1=0;' "$g"; done)
   echo "options nvidia NVreg_RegistryDwordsPerDevice=\"$LINE\"" | sudo tee /etc/modprobe.d/zz-geforce-bar1-resize.conf
   ```

   If the cards already have the large window in this boot (resized by hand earlier), `check` prints
   `PLAN none: BAR1 already 32768 MiB, skip`: that is about this boot only; the installed service still enlarges them
   at the next one. Reboot once, then check that `cat /proc/cmdline` has `iommu=pt` and every `Region 1` is at least
   the card's memory.
4. **The patched driver with VRAMShare's change**, built (`~/vramshare` is a checkout of this repository):

   ```bash
   sudo apt install pahole build-essential linux-headers-$(uname -r)
   git clone https://github.com/Cinderella-Man/geforce-dynbar1-p2p.git ~/geforce-dynbar1-p2p && cd ~/geforce-dynbar1-p2p
   git checkout 13533a2e3beb2bfed640f3552d5072f81fe37319
   patch -p1 < ~/vramshare/scripts/boot/peer-vidmem-dmabuf-615.diff     # -p1 at the root of a driver tree
   make modules -j"$(nproc)" && (cd kernel-open && sha256sum nvidia*.ko > SHA256SUMS)
   modinfo -p kernel-open/nvidia-drm.ko | grep peer_vidmem_dmabuf      # it must print the option
   printf 'GPUS="%s"\nOUT="%s"\n' "$(lspci -D -d 10de::0300 | awk '{print $1}' | xargs)" "$PWD/kernel-open" >> contrib/config.sh
   echo 'options nvidia-drm peer_vidmem_dmabuf=1' | sudo tee /etc/modprobe.d/vramshare.conf
   ```

   (The diff's header says `patch -p2`: that is for the driver source in `/usr/src`, as `vramshare-boot` uses it.)
5. **Load it once by hand and check the data**, before installing anything. Ubuntu's udev rules and
   `nvidia-persistenced` load the stock driver back while it is swapped, so turn them off for the swap, and stop the
   desktop:

   ```bash
   sudo cp /usr/lib/udev/rules.d/71-nvidia.rules /etc/udev/rules.d/71-nvidia.rules
   sudo sed -i '/^ACTION=="remove".*modprobe -r/ s/^/# /' /etc/udev/rules.d/71-nvidia.rules && sudo udevadm control --reload-rules
   sudo systemctl stop nvidia-persistenced && sudo systemctl mask nvidia-persistenced
   sudo systemctl stop display-manager
   sudo env P2P_ENABLE=1 contrib/p2p-load.sh --yes
   sudo contrib/p2p-check.sh --integrity     # 4-11 minutes per pair of cards; the last line must be ALL PASS
   ```

   Then put udev and `nvidia-persistenced` back (they are needed only while a driver is swapped by hand):

   ```bash
   sudo rm /etc/udev/rules.d/71-nvidia.rules && sudo udevadm control --reload-rules && sudo systemctl unmask nvidia-persistenced
   ```

6. **Install it for every boot**, dry run first (it refuses while the initramfs carries an NVIDIA module, and warns
   when 615 packages are not held), and reboot:

   ```bash
   sudo contrib/p2p-install.sh --dry-run
   sudo contrib/p2p-install.sh --yes && sudo reboot
   ```

7. **After the reboot**: `cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf` prints `Y`;
   `sudo contrib/p2p-check.sh` exits 0 with `SETUP OK`; `nvidia-smi topo -p2p r` says `OK` between the cards; then
   VRAMShare's copy test ([dmabuf-615.md D3](dmabuf-615.md)).
8. **Programs that use VRAMShare** need the cards' render nodes: the `render` group for the user,
   `SupplementaryGroups=render` for a systemd service ([nccl.md, What you need](nccl.md#what-you-need)).

### After a kernel update

**A new kernel** boots Ubuntu's stock modules until the build is redone for it, on the new kernel. Until then there is
no P2P and no VRAMShare; the programs still run, and the stock `nvidia-drm` logs
`unknown parameter 'peer_vidmem_dmabuf' ignored`. Redo the build:

```bash
cd ~/geforce-dynbar1-p2p
sudo env KVER=<the old kernel> contrib/p2p-fallback.sh --yes
make clean && make modules -j"$(nproc)" && (cd kernel-open && sha256sum nvidia*.ko > SHA256SUMS)   # VRAMShare's change stays in the tree
sudo contrib/p2p-install.sh --yes && sudo reboot
```

To build for a kernel that is installed but not running (back to an older one, say), add `KERNEL_UNAME=<that kernel>`
to `make modules` and `KVER=<that kernel>` to `p2p-install.sh` (`sudo env KVER=... contrib/p2p-install.sh --yes`), then
reboot into it.

### Back to stock

`sudo contrib/p2p-fallback.sh --yes`, `sudo rm /etc/modprobe.d/vramshare.conf`, reboot.

### What was tested

Tested on 2026-11-30 on three RTX 3090s on an AMD X570 (two on CPU lanes, one behind the chipset), Ubuntu 26.04.1,
kernel 7.0.0-44. The patched driver at `85929ec` (the driver code of `13533a2`) with this change was loaded by hand
with the boot's options. That boot's windows and IOMMU groups had been set by hand, so step 3's reboot was not needed
there. The integrity test said `ALL PASS` on all three pairs. Then came the install and one reboot:
geforce-bar1-resize enlarged the three cards before the driver loaded, the build loaded once from `updates/p2p` with
`peer_vidmem_dmabuf` `Y`, `p2p-check.sh` `SETUP OK`, `topo -p2p r` `OK` on every pair, 0 [Xid](glossary.md#xid)
(the driver's error lines in the kernel log).

A program then used both: CUDA P2P stores between the cards and the NCCL fork's VRAMShare buffers (`nvidia_drm`
exports, 16 MiB each).

The rebuild for a new kernel and the build for a kernel by name were both run on 2026-11-30 on the same machine,
with its second installed kernel standing in for a new one: the stock driver on it as said above, the build back
after the rebuild and a reboot, and the same back to the first kernel by name; every boot `SETUP OK`.

Not run there: VRAMShare's copy test after that boot (the program's transfers stood in for it), a kernel update
through apt (a second installed kernel stood in for it, above).

## Files

| Path | What |
|---|---|
| `/usr/local/sbin/vramshare-boot`, `/usr/local/lib/vramshare/` | the tool, the two diffs, its hooks |
| `/lib/modules/<kernel>/updates/vramshare/` | `nvidia-drm.ko` and a `MANIFEST` (driver, source, change, time), per kernel; `nvidia-drm.ko.off` and `REASON` after a fallback |
| `/etc/depmod.d/zz-vramshare.conf` | `override nvidia-drm ^<kernel>$ updates/vramshare`, one line per kernel (dots in brackets: depmod reads the field as a regular expression; `zz-` so that it is read after the P2P guide's `p2p.conf`) |
| `/etc/modprobe.d/vramshare.conf` | `options nvidia-drm peer_vidmem_dmabuf=1` |
| `/etc/vramshare/` | `boot.conf`, `fallbacks.log`, `off-<kernel>` after `vramshare=off` |
| `/etc/kernel/postinst.d/vramshare`, `/etc/kernel/header_postinst.d/vramshare`, `/etc/kernel/postrm.d/vramshare`, `/etc/apt/apt.conf.d/99vramshare` | the hooks; each always exits 0, so a failed build never stops apt |
| `/etc/systemd/system/vramshare-guard.service` | the boot check, before `systemd-udev-trigger` and `systemd-modules-load` |
| `/var/lib/vramshare/` | builds and their logs |
| `/var/backups/vramshare/` | what `install` replaced, what `uninstall` removed |

## Tested

On the closed 580 the whole path ran with reboots. On 615 the install, the load through `modprobe` and the uninstall
ran, without a reboot.

| | Closed 580.178.04 (DKMS), Tesla V100 + RTX 3090 + RTX 2060 | Open 615.71.09 (Ubuntu's DKMS), three RTX 3090s |
|---|---|---|
| Build | 20-24 s; code and data identical to a full build of the tree | 32 s (Ubuntu's two kernel 7.0 fixes applied); identical to a full build |
| Install | every check `ok`, 272 imports | every check `ok`, 299 imports; a second kernel with the driver built too (49 s for both) |
| Next boot | **rebooted**: `peer_vidmem_dmabuf=Y`, the display manager up, the boot check 0.13 s, before udev's coldplug | **not rebooted**: `nvidia-drm` reloaded with `modprobe` (the display manager stopped for it): `Y`, the installed module |
| `vramshare-boot check` | `BOOT INSTALL OK ... and it is loaded now` | the same |
| Copy test (V4 / D3), with the display manager running on 580 | 1 GiB and 256 MiB both ways, 0 wrong words; 3.30 GB/s (1.48 GB/s into the RTX 3090 at 1 GiB while it sat idle, [as on 615](dmabuf-615.md#d3-test-each-card-writes-and-reads-the-others-memory)) | 128 MiB both ways (that boot's windows were 256 MB), 0 wrong words, 13.19 GB/s |
| A module for another driver version left in place (as after a driver update no hook saw), reboot | the boot check set it aside before udev; the stock `nvidia-drm` loaded, the display manager up; `sync` rebuilt it | not run |
| Uninstall | **rebooted**: the stock `nvidia-drm`, nothing left outside `/var/backups/vramshare` | stock module reloaded, nothing left |

The hooks ran by hand with nothing to rebuild (silent, exit status 0), and the whole sequence (install, a kernel's
module that no longer fits, `vramshare=off`, a kernel removed, a P2P-guide-style install appearing, uninstall) ran in a
scratch copy of the module tree on Ubuntu's prebuilt 595.

## Not tested

- A reboot on 595 or 615: the module loaded through `modprobe` on 615, which is what udev does at boot, and the boot
  check and hooks are the same code as on 580, but the reboot itself ran on 580 only.
- A real kernel update and a real driver update through apt (the hooks ran by hand, without anything to rebuild).
- Ubuntu's prebuilt modules (`linux-modules-nvidia-*`) on a machine: built and checked against them on 595, not booted.
- `vramshare=off` from GRUB, Secure Boot with a MOK, NVIDIA's `.run` installers (no packages, so no hooks: the boot
  check still catches a mismatch). Beside the P2P guide's boot install the tool is not used at all
  ([one build](#with-the-p2p-guides-patched-driver-one-build-one-install)).
