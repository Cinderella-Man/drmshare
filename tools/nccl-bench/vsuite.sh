#!/bin/bash
# vLLM prefill and decode (vllm_ab.py --suite: four workloads in one start), tensor parallel over each GPU set given,
# custom all-reduce off (it needs CUDA P2P): vLLM's own NCCL once, stock NCCL and the fork two rounds each, then the
# answers of both in vLLM's batch-invariant mode, compared by vsum.py.
# usage: vsuite.sh <tag> <gpus> [<gpus> ...] [-- <more vllm_ab.py arguments>]
#   e.g. vsuite.sh vs1 0,1 1,2                       (VLLM_MODEL set; VRAMShare's nvidia-drm loaded)
#        vsuite.sh vs2 0,1 -- --dtype float16 --attention-backend TRITON_ATTN --gpu-mem 0.9   (RTX 20xx + 30xx)
H=$(cd "$(dirname "$0")" && pwd)
R=${RUNS:-$PWD/runs}
tag=${1:?usage: vsuite.sh <tag> <gpus> [<gpus> ...] [-- <vllm_ab.py arguments>]}
shift
sets=()
while [ $# -gt 0 ] && [ "$1" != "--" ]; do sets+=("$1"); shift; done
[ "${1:-}" = "--" ] && shift
DRM="NCCL_VRAMSHARE_TRANSPORT=1 NCCL_VRAMSHARE_SPLIT_BYTES=4194304"
for g in "${sets[@]}"; do
  gn=$(echo "$g" | tr -d ,)
  echo "== GPUs $g $(date +%T)"
  bash "$H/vbench.sh" "$tag-pip-$gn-r1" pip "" "$g" --suite "$@"
  for r in 1 2; do
    bash "$H/vbench.sh" "$tag-stock-$gn-r$r" stock "" "$g" --suite "$@"
    bash "$H/vbench.sh" "$tag-fork-$gn-r$r" fork "$DRM" "$g" --suite "$@"
  done
  bash "$H/vbench.sh" "$tag-bistock-$gn-r1" stock "VLLM_BATCH_INVARIANT=1" "$g" --suite "$@"
  bash "$H/vbench.sh" "$tag-bifork-$gn-r1" fork "$DRM VLLM_BATCH_INVARIANT=1" "$g" --suite "$@"
done
python3 "$H/vsum.py" "$R" "$tag"
