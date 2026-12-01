# tools

- **What you get:** the programs the guides run, and the pinned code they build.
- **Who it is for:** you are following [the guide](../docs/guide.md) and want to know what a tool does, or you want to
  repeat a measurement on your own cards.

**Ask your machine which setup fits**

- [`which-setup.py`](which-setup.py): which setup fits the cards in this machine. It asks the questions of the
  README's picture as one command.

**Check that the cards share memory**

- [`p2p_dmabuf.cpp`](p2p_dmabuf.cpp): the Vulkan test. It shares memory, copies both ways and checks every word.
- [`staged_baseline.cu`](staged_baseline.cu): CUDA through system RAM, the baseline.
- [`keep_busy.cu`](keep_busy.cu): keeps a receiving card out of its idle state.
- [`bar1_probe.cpp`](bar1_probe.cpp): how much host-visible video memory Vulkan can map.
- [`p2p_iomem.cu`](p2p_iomem.cu): the P2P guide's I/O-memory route, compared in volta-dmabuf.md.

**Run your program**

- [`vllm-volta`](vllm-volta): vLLM tensor parallelism with a Tesla V100 beside newer cards, for volta-forever's
  release v0.1.6. It starts a process per card, the V100's through volta-forever, for `vllm serve` or your own
  program. volta-forever's `main` needs no script: vLLM's own start, every card through `vf`
  ([nccl.md](../docs/nccl.md#vllm-on-a-tesla-v100-through-volta-forever)).

**Measure the NCCL fork**

- [`stale_test.cu`](stale_test.cu): thousands of NCCL all-reduces back to back, every element checked
  ([nccl.md](../docs/nccl.md)).
- [`nccl-bench/`](nccl-bench/README.md): the tools behind the NCCL fork's numbers with one process per GPU: `ncclmp`
  (NCCL speed and correctness without MPI), PyTorch DDP and GPT training benchmarks, vLLM tensor parallelism with
  answer hashes, the wrappers that log each run, the suites, and the scripts that make the tables; with the command
  behind each published table.
- [`nccl-release/`](nccl-release/build.sh): how the NCCL fork's prebuilt libraries on its releases are made.
  `build.sh` builds both (CUDA 12.9 for Maxwell to Ada, CUDA 13.5 for Turing to Blackwell, every collective) in
  NVIDIA's CUDA images on Ubuntu 22.04 (pinned by digest). It packs each with its headers, licenses, a README,
  BUILDINFO and SHA256SUMS.

**Pinned code**

Pinned submodules: the changed `nvidia-drm` for 580 and 615 (`open-gpu-kernel-modules-580`, `-615`), the changed
llama.cpp (`llama.cpp`) and the NCCL fork (`nccl-vramshare`).
