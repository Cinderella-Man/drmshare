# Boot install: DRMShare's nvidia-drm at every boot

[volta-dmabuf.md V3](volta-dmabuf.md#v3-load-it-until-the-next-reboot) and
[dmabuf-615.md D2](dmabuf-615.md#d2-load-it-until-the-next-reboot) load the changed `nvidia-drm` by hand, with the
display manager stopped, and a reboot brings the stock module back. [`scripts/drmshare-boot`](../scripts/drmshare-boot)
installs it instead, so that every boot loads it with `peer_vidmem_dmabuf=1`, and keeps it in step with kernel and
driver updates. It replaces none of the driver's own files: the stock `nvidia-drm` stays where it is, and the machine
goes back to it by itself whenever DRMShare's module would not fit.

For NVIDIA's closed driver 580 (Tesla V100, Pascal, Maxwell) and Ubuntu's open 595 and 615 (Turing and newer), the
same command. Tested on 2026-11-29: with four reboots on the closed 580 (a Tesla V100 + RTX 3090 + RTX 2060, Ubuntu
26.04, DKMS), and on Ubuntu's open 615 without a reboot (three RTX 3090s: installed, then the module loaded through
`modprobe` as udev loads it at boot). Experimental, like the rest of DRMShare.

## What it does

- Builds `nvidia-drm` alone from the installed driver's own source (`/usr/src/nvidia-<version>`, with the fixes the
  driver's `dkms.conf` lists for your kernel, as DKMS applies them) plus the DRMShare change: the 580 version
  ([`scripts/boot/peer-vidmem-dmabuf-580.diff`](../scripts/boot/peer-vidmem-dmabuf-580.diff)) for drivers 580 and
  590, the 615 version ([`scripts/boot/peer-vidmem-dmabuf-615.diff`](../scripts/boot/peer-vidmem-dmabuf-615.diff)) from
  595 on ([which version for which driver](dmabuf-drivers.md#the-branches)). The two files are the diffs of the commits
  pinned in `tools/open-gpu-kernel-modules-580` and `-615`. The build takes 10-30 seconds and uses the symbol versions
  of the `nvidia-modeset` and `nvidia` modules your kernel loads, so it fits them however they were built (DKMS,
  Ubuntu's prebuilt packages). Its code and data are byte for byte those of the module a full build of the driver tree
  gives, as in V2 and D1 (compared on the closed 580 and on 615).
- Checks it before installing: built for this kernel, the same driver version as the installed `nvidia-modeset` (the
  module refuses to start otherwise), the same license as the stock `nvidia-drm` (the closed 580 and its open modules
  share `/usr/src/nvidia-580.178.04`), every imported symbol present with the right version.
- Puts it in `/lib/modules/<kernel>/updates/drmshare/` and adds one line for that kernel to
  `/etc/depmod.d/zz-drmshare.conf`, which makes `modprobe` (and so udev at boot) take it instead of the stock one.
  `/etc/modprobe.d/drmshare.conf` sets `options nvidia-drm peer_vidmem_dmabuf=1`; the stock module ignores that line
  (the kernel logs `nvidia_drm: unknown parameter 'peer_vidmem_dmabuf' ignored`).
- Does the same for every other installed kernel that has the driver.
- Installs what keeps it in step (next section) and a boot check.
- Loads nothing. The running `nvidia-drm` stays until the next boot, so the display manager is not stopped.

## Kernel and driver updates

| Event | What happens |
|---|---|
| A new kernel (apt, unattended-upgrades) | DKMS or Ubuntu's prebuilt package brings the stock driver for it; then the kernel hook (`/etc/kernel/postinst.d/drmshare`) and the apt hook build DRMShare's `nvidia-drm` for it. If that build fails, the new kernel boots with the stock `nvidia-drm` (no memory sharing, a working driver) |
| A new NVIDIA driver release through apt | the apt hook (`/etc/apt/apt.conf.d/99drmshare`, after every dpkg run apt starts) rebuilds against the new source; if the change does not apply or the build fails, that kernel goes back to the stock `nvidia-drm`, logged in `/etc/drmshare/fallbacks.log` |
| Anything outside apt (`dpkg -i`, a `dkms` command by hand, files copied by hand) | at the next boot, the boot check (`drmshare-guard.service`, before udev loads the driver) finds that the module no longer fits and goes back to the stock `nvidia-drm` for that boot and after; `sudo drmshare-boot sync` rebuilds |
| A kernel removed | its line and directory go (`/etc/kernel/postrm.d/drmshare`) |

Holding the driver packages, as V1 and D0 do, keeps the driver from moving; kernels still move, and each new one gets
its build. The hooks run only when something changed and print one line when they build. Nothing here is DKMS: DKMS
puts its modules in `updates/dkms` and moves other modules of the same name out of its way (the stock one, or the P2P
guide's), which would leave two packages owning one file.

The boot check is what keeps a mismatch from costing the display: without it, a module that the kernel or
`nvidia-modeset` refuses would leave the machine with no `nvidia-drm` at all for that boot. It needs the NVIDIA driver
out of the initramfs (below), because a driver loaded from the initramfs comes before any check.

## Before you start

- **The changed module works on your cards when loaded by hand**: V2-V4 of [volta-dmabuf.md](volta-dmabuf.md) or
  D1-D3 of [dmabuf-615.md](dmabuf-615.md), the copy test with 0 wrong words. Install for the boot only what you have
  tested.
- **The driver's source and your kernel's headers**: `ls -d /usr/src/nvidia-$(modinfo -F version nvidia)` must exist
  (Ubuntu's `nvidia-dkms-*` packages bring it; with Ubuntu's prebuilt modules, install `nvidia-kernel-source-<branch>`
  or `nvidia-kernel-source-<branch>-open` to match), and `linux-headers-$(uname -r)`. Plus `build-essential` and
  `zstd`.
- **The NVIDIA driver out of the initramfs.** A fresh Ubuntu 26.04 builds the initramfs with dracut, which puts the
  driver in: the stock `nvidia-drm` then loads before the root file system, before the boot check and before
  DRMShare's module could. The install refuses in that case and prints the fix. Check:

  ```bash
  lsinitramfs /boot/initrd.img-$(uname -r) | grep -E '(^|/)nvidia(-drm|-modeset|-uvm|-peermem)?\.ko' || echo none
  ```

  If it prints modules rather than `none`, leave them out and rebuild (the same step as
  [machine-setup.md step 3](machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory), for the BAR1 resize):

  ```bash
  echo 'omit_drivers+=" nvidia nvidia-drm nvidia-modeset nvidia-uvm nvidia-peermem "' | sudo tee /etc/dracut.conf.d/90-omit-nvidia.conf
  sudo update-initramfs -u -k "$(uname -r)"
  ```

  The console and boot splash then switch to the NVIDIA driver a few seconds later in the boot.
- **Secure Boot off** ([BIOS](../README.md#bios)). With Secure Boot on, the tool signs the module with Ubuntu's MOK
  (the key DKMS uses, `/var/lib/shim-signed/mok/`) and refuses if none is enrolled, printing how to enroll one; that
  path was not tested.
- **Not together with the P2P guide's boot install** (`p2p-install.sh`): the tool refuses when the guide's patched
  modules own the driver for the kernel, as the guide's own install refuses a later override of its modules. DRMShare
  with the patched driver was tested only loaded by hand, never as two boot installs
  ([nccl.md](nccl.md#with-real-cuda-p2p-too-p2p-for-small-calls-read-mode-for-large-ones)).

## Install

From a checkout of this repository (no submodules needed):

```bash
cd ~/drmshare   # this repository
sudo scripts/drmshare-boot install --dry-run
```

It builds and checks the module in a temporary directory and lists every file it would write. Then:

```bash
sudo scripts/drmshare-boot install --yes
```

Expected: the checks as `ok` lines, the resolution line
`insmod /lib/modules/<kernel>/updates/drmshare/nvidia-drm.ko peer_vidmem_dmabuf=1 modeset=1` (Ubuntu 26.04 sets
`modeset=1` in two files, so it may appear twice), and
`INSTALLED for <kernel>`. Reboot:

```bash
sudo reboot
```

## Check

```bash
sudo drmshare-boot check
```

One `PASS`, `FAIL`, `WARN` or `INFO` line each: installed, the options line, the kernel's line, the file `modprobe`
takes, the module against the driver, the module loaded now, `peer_vidmem_dmabuf=Y`, the initramfs, other kernels,
past fallbacks (without `sudo` it cannot read the initramfs, which Ubuntu keeps root-only, and says so). The exit
status is the number of `FAIL` lines; the last line must be `BOOT INSTALL OK: kernel <kernel>
loads DRMShare's nvidia-drm at boot, and it is loaded now`. Then the copy test of V4 or D3, which moves data: the check
does not.

```bash
cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf
```

Expected: `Y`, with the display manager running as usual.

## Back to the stock nvidia-drm

- **For one boot**, from the GRUB menu: another kernel (each kernel has its own line), or `drmshare=off` added to the
  kernel command line (`e` in GRUB). `drmshare=off` keeps that kernel on the stock `nvidia-drm` until
  `sudo drmshare-boot install --yes` turns it on again.
- **Option off, module kept**: `sudo scripts/drmshare-boot install --yes --option-off` writes
  `peer_vidmem_dmabuf=0`; the module then behaves exactly like the stock one.
- **Uninstall**:

  ```bash
  sudo drmshare-boot uninstall --yes
  sudo reboot
  ```

  It moves the modules, the depmod.d and modprobe.d files and `/etc/drmshare` to `/var/backups/drmshare/<time>-uninstall/`,
  removes the hooks, the boot check and the tool, and runs `depmod` for every kernel. The next boot loads the stock
  `nvidia-drm`; `drmshare-boot` is gone, so check with `cat /sys/module/nvidia_drm/parameters/peer_vidmem_dmabuf`
  (`No such file or directory`) or `modinfo -n nvidia-drm` (the stock path, `updates/dkms/...` on a DKMS install).

## Files

| Path | What |
|---|---|
| `/usr/local/sbin/drmshare-boot`, `/usr/local/lib/drmshare/` | the tool, the two diffs, its hooks |
| `/lib/modules/<kernel>/updates/drmshare/` | `nvidia-drm.ko` and a `MANIFEST` (driver, source, change, time), per kernel; `nvidia-drm.ko.off` and `REASON` after a fallback |
| `/etc/depmod.d/zz-drmshare.conf` | `override nvidia-drm ^<kernel>$ updates/drmshare`, one line per kernel (dots in brackets: depmod reads the field as a regular expression; `zz-` so that it is read after the P2P guide's `p2p.conf`) |
| `/etc/modprobe.d/drmshare.conf` | `options nvidia-drm peer_vidmem_dmabuf=1` |
| `/etc/drmshare/` | `boot.conf`, `fallbacks.log`, `off-<kernel>` after `drmshare=off` |
| `/etc/kernel/postinst.d/drmshare`, `/etc/kernel/header_postinst.d/drmshare`, `/etc/kernel/postrm.d/drmshare`, `/etc/apt/apt.conf.d/99drmshare` | the hooks; each always exits 0, so a failed build never stops apt |
| `/etc/systemd/system/drmshare-guard.service` | the boot check, before `systemd-udev-trigger` and `systemd-modules-load` |
| `/var/lib/drmshare/` | builds and their logs |
| `/var/backups/drmshare/` | what `install` replaced, what `uninstall` removed |

## Tested

| | Closed 580.178.04 (DKMS), Tesla V100 + RTX 3090 + RTX 2060 | Open 615.71.09 (Ubuntu's DKMS), three RTX 3090s |
|---|---|---|
| Build | 20-24 s; code and data identical to a full build of the tree | 32 s (Ubuntu's two kernel 7.0 fixes applied); identical to a full build |
| Install | every check `ok`, 272 imports | every check `ok`, 299 imports; a second kernel with the driver built too (49 s for both) |
| Next boot | **rebooted**: `peer_vidmem_dmabuf=Y`, the display manager up, the boot check 0.13 s, before udev's coldplug | **not rebooted**: `nvidia-drm` reloaded with `modprobe` (the display manager stopped for it): `Y`, the installed module |
| `drmshare-boot check` | `BOOT INSTALL OK ... and it is loaded now` | the same |
| Copy test (V4 / D3), with the display manager running on 580 | 1 GiB and 256 MiB both ways, 0 wrong words; 3.30 GB/s (1.48 GB/s into the RTX 3090 at 1 GiB while it sat idle, [as on 615](dmabuf-615.md#d3-test-each-card-writes-and-reads-the-others-memory)) | 128 MiB both ways (that boot's windows were 256 MB), 0 wrong words, 13.19 GB/s |
| A module for another driver version left in place (as after a driver update no hook saw), reboot | the boot check set it aside before udev; the stock `nvidia-drm` loaded, the display manager up; `sync` rebuilt it | not run |
| Uninstall | **rebooted**: the stock `nvidia-drm`, nothing left outside `/var/backups/drmshare` | stock module reloaded, nothing left |

The hooks ran by hand with nothing to rebuild (silent, exit status 0), and the whole sequence (install, a kernel's
module that no longer fits, `drmshare=off`, a kernel removed, a P2P-guide-style install appearing, uninstall) ran in a
scratch copy of the module tree on Ubuntu's prebuilt 595.

## Not tested

- A reboot on 595 or 615: the module loaded through `modprobe` on 615, which is what udev does at boot, and the boot
  check and hooks are the same code as on 580, but the reboot itself ran on 580 only.
- A real kernel update and a real driver update through apt (the hooks ran by hand, without anything to rebuild).
- Ubuntu's prebuilt modules (`linux-modules-nvidia-*`) on a machine: built and checked against them on 595, not booted.
- `drmshare=off` from GRUB, Secure Boot with a MOK, NVIDIA's `.run` installers (no packages, so no hooks: the boot check
  still catches a mismatch), and together with the P2P guide's boot install.
