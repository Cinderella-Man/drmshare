# scripts

- **What you get:** the scripts the guides run on your machine, and the ones used on the test machine.
- **Who it is for:** you are following [the guide](../docs/guide.md) and want to know what a script does before you
  run it as root.

**For your machine**

- [`vramshare-boot`](vramshare-boot) with [`boot/`](boot): VRAMShare's `nvidia-drm` at every boot
  ([boot-install.md](../docs/boot-install.md)).
- [`gpu-usbc-off`](gpu-usbc-off): for Turing cards. It removes the USB-C functions that block the BAR1 resize
  ([machine-setup.md](../docs/machine-setup.md#3-a-window-at-least-as-large-as-each-cards-memory)).
- [`x1-riser-gen1.sh`](x1-riser-gen1.sh) with its service: keeps cards on x1 risers at a link speed the riser carries.

**The steps as scripts, for a test machine**

- [`drv-test.sh`](drv-test.sh): builds VRAMShare's `nvidia-drm` for the running driver and runs every test: D1-D3 in
  one go.
- [`switch-driver.sh`](switch-driver.sh): another Ubuntu driver branch.
- [`run-driver.sh`](run-driver.sh): NVIDIA's `.run` installer for branches Ubuntu does not package.
- [`reload-nvidia.sh`](reload-nvidia.sh): reloads the driver with driver keys, without a reboot.
- [`dflash_add_head.py`](dflash_add_head.py): gives a DFlash draft its own embeddings and head, for llama.cpp's
  tensor split.

In [`../patches/`](../patches): `595-per-device-registry-keys.diff`, 615's per-card option lookup for driver 595
([troubleshooting](../docs/troubleshooting.md)).
