# VRAMShare on each NVIDIA driver version

Which version of VRAMShare's `nvidia-drm` change each NVIDIA driver branch takes, and how to build it for a version
that [volta-dmabuf.md](volta-dmabuf.md) (580) and [dmabuf-615.md](dmabuf-615.md) (615) do not cover. The idea is the
same everywhere: one opt-in option in `nvidia-drm` lets Vulkan on one card import another card's video memory through a
dma-buf. It is not CUDA P2P ([how it works](how-it-works.md#what-this-is-and-what-it-is-not)). The results on each
driver: [results/copies.md](results/copies.md).

The whole path, from the BIOS to your program running, is on one page: [guide.md](guide.md). This page has every
detail of other driver versions.

## The branches

| Branch | On Ubuntu 26.04 | Change to use | Tested here |
|---|---|---|---|
| 580 | `nvidia-driver-580` (closed) and `nvidia-driver-580-open`, 580.178.04 | 580 version: branch `580-peer-vidmem-dmabuf` ([`9904ca0`](https://github.com/Cinderella-Man/open-gpu-kernel-modules/commit/9904ca03caa2d1e133715fd902e503961d000eaa)) | **works**: closed package with a Tesla V100 and an RTX 3090, an RTX 2060 or a GTX 1070 Ti, two V100s, and a GTX 750 Ti (Maxwell) with an RTX 3090; open modules (`nvidia-driver-580-open`) with an RTX 2060 + RTX 3060 |
| 590 | none: Ubuntu's 590 packages install 595; NVIDIA's `.run` 590.48.01 | 580 version (590 has no GC6 guard either) | source only: the change applies |
| 595 | `nvidia-driver-595-open`, 595.99.02 | 615 version: branch `615-peer-vidmem-dmabuf` ([`9616483`](https://github.com/Cinderella-Man/open-gpu-kernel-modules/commit/9616483fb515ed5ec93c7499fdda9d5e882c747f)) | **works**: RTX 2060 + RTX 3060 |
| 610 | none: Ubuntu's 610 packages install 615; NVIDIA's `.run` and apt repository, 610.57.04 | 615 version | source only: the change applies |
| 615 | `nvidia-driver-615-open`, 615.71.09 (the P2P guide's driver) | 615 version | **works**: RTX 2060 + RTX 3060 |
| 620 | none; NVIDIA's apt repository (620.70.10) and `.run` (620.73.04) | 615 version | source only: the change applies |

Older branch names on 26.04 (575, 570, 560, 550, 535) are transitional packages that install 580.

## Building for another driver version

[dmabuf-615.md D1](dmabuf-615.md#d1-build-nvidia-drm-with-the-option) copies three whole files, which fits 615 only.
For any other version, apply the change as a diff to that driver's own source:

```bash
cd ~/vramshare   # this repository
git submodule update --init --depth 1 tools/open-gpu-kernel-modules-615
git -C tools/open-gpu-kernel-modules-615 fetch -q --deepen=1   # its parent commit: NVIDIA's own 615.71.09
git -C tools/open-gpu-kernel-modules-615 diff HEAD~1 HEAD -- kernel-open/nvidia-drm > ~/peer-vidmem.diff
V=$(modinfo -F version nvidia)
cp -a /usr/src/nvidia-$V ~/nv-src
cd ~/nv-src
grep -E '^PATCH(_MATCH)?\[' dkms.conf
patch -p2 < ~/peer-vidmem.diff
make -j"$(nproc)" SYSSRC=/lib/modules/$(uname -r)/build modules
modinfo -F parm nvidia-drm.ko | grep peer
```

- For 580 and 590, take `tools/open-gpu-kernel-modules-580` instead.
- `--deepen=1` fetches the commit's parent, which the diff needs. `--depth 2` alone would not, once D1 or V2 has
  fetched the submodule one commit deep.
- Before `patch`, apply the files in `patches/` that `dkms.conf` lists for your kernel, as DKMS does. Each `PATCH[n]`
  is matched against `uname -r` by `PATCH_MATCH[n]`. On kernel 7.0, Ubuntu's 615 lists two (see
  [dmabuf-615.md D1](dmabuf-615.md#d1-build-nvidia-drm-with-the-option)), Ubuntu's 595 none.
- Then load and test as in [dmabuf-615.md](dmabuf-615.md) D2 and D3.
- On 595, static BAR1 needs a different key: the per-card form misses one card
  ([troubleshooting](troubleshooting.md#vulkan-the-kernel-log-fills-with-dmaallocmapping_gm107-cant-alloc-va-space)).

To load it at every boot instead, [`scripts/vramshare-boot`](../scripts/vramshare-boot) does the same steps for the
installed driver: the 580 version below 595, the 615 version from 595 on, and the distribution fixes for each kernel.
It keeps the module in step with kernel and driver updates ([boot-install.md](boot-install.md)).

[`scripts/drv-test.sh`](../scripts/drv-test.sh) does all of it in one go for the running driver: the distribution
patches, the diff, the build, the module swap and every test. [`scripts/switch-driver.sh`](../scripts/switch-driver.sh)
and [`scripts/run-driver.sh`](../scripts/run-driver.sh) put another driver version in place first. That is how every
row above was made ([test-rig log](results/test-rig-log.md)).

## Moved from this page

Sections that were on this page, for older links:

| Section | Now in |
|---|---|
| <a id="results"></a>Results | [results/copies.md](results/copies.md#every-driver-one-table) |
| <a id="llamacpp-on-each-driver"></a>llama.cpp on each driver | [results/llama-vulkan.md](results/llama-vulkan.md#llamacpp-on-each-driver) |
| <a id="not-tested-yet"></a>Not tested yet | [compatibility.md](compatibility.md#not-tested-yet) |
