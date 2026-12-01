#!/bin/bash
# Builds the NCCL fork's prebuilt libraries, as published on nccl-vramshare's GitHub releases.
#
#   tools/nccl-release/build.sh <nccl-vramshare checkout> <output dir> [cuda12] [cuda13]
#
# Every collective (no ONLY_FUNCS: PyTorch and vLLM call more than llama.cpp), in NVIDIA's CUDA devel image on
# Ubuntu 22.04 (glibc 2.35), so the library loads on Ubuntu 22.04+ and Debian 12+:
#   cuda12  CUDA 12.9, Maxwell to Ada (sm_50 ... sm_89) + PTX: for sets with a Maxwell, Pascal or Volta card
#   cuda13  CUDA 13.5, Turing to Blackwell (sm_75 ... sm_120) + PTX
# Needs docker and git; the checkout must be clean (the build uses its HEAD commit, through git archive).
# Writes <output dir>/<name>/ and <name>.tar.xz per build, build-<flavour>.log, and SHA256SUMS over the archives.
# Environment: JOBS (parallel compiles, default 16), MEM (the container's memory limit, default 32g: each nvcc
# compiling for 8-9 GPU targets takes up to a few GB), BRANCH (the name in the library, default 2.32.7-vramshare),
# WORK (the build tree, default <output dir>/.work-<flavour>, removed after a good build unless KEEP_WORK=1).
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=$(cd "${1:?usage: build.sh <nccl-vramshare checkout> <output dir> [cuda12] [cuda13]}" && pwd)
mkdir -p "${2:?usage: build.sh <nccl-vramshare checkout> <output dir> [cuda12] [cuda13]}"
out=$(cd "$2" && pwd)
shift 2
flavours=("$@")
[ ${#flavours[@]} -gt 0 ] || flavours=(cuda12 cuda13)
export JOBS=${JOBS:-16} BRANCH=${BRANCH:-2.32.7-vramshare}
MEM=${MEM:-32g}

# NVIDIA's images, pinned by digest (docker inspect --format '{{index .RepoDigests 0}}' nvidia/cuda:<tag>)
CUDA12_BASE=nvidia/cuda:12.9.1-devel-ubuntu22.04@sha256:bd4e2680a261c212f1e2fea241606f71497dc67a417f73175d794ec8212b5ba8
CUDA13_BASE=nvidia/cuda:13.5.0-devel-ubuntu22.04@sha256:b44fc069ef34cf454cdeabadf6a4e8b1d093b973b7d08ac2768bbc99fba2f013

gen() { local a s=""; for a in "$@"; do s+=" -gencode=arch=compute_$a,code=sm_$a"; done; echo "${s# }"; }
CUDA12_GENCODE="$(gen 50 60 61 70 75 80 86 89) -gencode=arch=compute_89,code=compute_89"
CUDA13_GENCODE="$(gen 75 80 86 89 90 100 120) -gencode=arch=compute_120,code=compute_120"

CUDA12_CARDS="For sets with a Maxwell, Pascal or Volta card (CUDA 13 dropped them), and for older cards up to Ada.
GPU code for sm_50 (Maxwell: GTX 750 Ti, GTX 9xx), sm_60 (Tesla P100), sm_61 (GTX 10xx, Tesla P4 / P40, P106),
sm_70 (Tesla V100, Titan V), sm_75 (Turing: RTX 20xx, GTX 16xx, T4), sm_80 (A100), sm_86 (RTX 30xx, RTX A2000-A6000)
and sm_89 (Ada: RTX 40xx, L4, L40), plus PTX for compute_89: newer cards (Hopper, Blackwell) compile that when a
program first starts (slow, and it needs driver 575 or newer). With Turing or newer cards only, take the CUDA 13
build."
CUDA13_CARDS="For sets of Turing and newer cards. GPU code for sm_75 (Turing: RTX 20xx, GTX 16xx, T4), sm_80 (A100),
sm_86 (RTX 30xx, RTX A2000-A6000), sm_89 (Ada: RTX 40xx, L4, L40), sm_90 (H100, H200), sm_100 (B200) and sm_120
(RTX 50xx, RTX PRO Blackwell), plus PTX for compute_120. No Maxwell, Pascal or Volta (CUDA 13 dropped them): with a
Tesla V100 or a GTX 10xx in the set, take the CUDA 12 build."
CUDA12_DRIVER="An NVIDIA driver that runs CUDA 12 programs (525.60.13 or newer). VRAMShare's \`nvidia-drm\` option is
  there for drivers 580, 595 and 615."
CUDA13_DRIVER="An NVIDIA driver 580 or newer (CUDA 13's minimum). VRAMShare's \`nvidia-drm\` option is there for
  drivers 580, 595 and 615."

if [ -n "$(git -C "$src" status --porcelain)" ]; then echo "$src has uncommitted changes" >&2; exit 1; fi
commit=$(git -C "$src" rev-parse --short=7 HEAD)
commit_full=$(git -C "$src" rev-parse HEAD)
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git -C "$src" archive --format=tar -o "$tmp/src.tar" HEAD

for f in "${flavours[@]}"; do
  case $f in
    cuda12) base=$CUDA12_BASE gencode=$CUDA12_GENCODE cards=$CUDA12_CARDS driver=$CUDA12_DRIVER ;;
    cuda13) base=$CUDA13_BASE gencode=$CUDA13_GENCODE cards=$CUDA13_CARDS driver=$CUDA13_DRIVER ;;
    *) echo "unknown build $f (cuda12, cuda13)" >&2; exit 1 ;;
  esac
  image=nccl-vramshare-build:$f
  work=${WORK:-$out/.work-$f}
  mkdir -p "$work"
  docker build -q --build-arg BASE="$base" -t "$image" "$here" >/dev/null
  set +e
  docker run --rm --user "$(id -u):$(id -g)" --memory "$MEM" \
    -v "$tmp/src.tar:/in/src.tar:ro" -v "$here:/in/tools:ro" -v "$work:/work" -v "$out:/out" \
    -e JOBS -e BRANCH -e GENCODE="$gencode" -e COMMIT="$commit" -e COMMIT_FULL="$commit_full" -e BASE="$base" \
    -e CARDS="$cards" -e DRIVER="$driver" \
    "$image" bash /in/tools/inside.sh > "$out/build-$f.log" 2>&1
  rc=$?
  set -e
  tail -14 "$out/build-$f.log"
  if [ $rc -ne 0 ]; then echo "build $f failed (exit $rc): $out/build-$f.log, tree in $work" >&2; exit $rc; fi
  [ "${KEEP_WORK:-0}" = 1 ] || [ -n "${WORK:-}" ] || rm -rf "$work"
done
(cd "$out" && sha256sum nccl-vramshare-*.tar.xz > SHA256SUMS && cat SHA256SUMS)
