#!/bin/bash
# GPT training (train_gpt.py, PyTorch DDP) per GPU set: stock NCCL, the fork in write mode (NCCL_VRAMSHARE_AUTO_PULL=0)
# and the fork with its automatic read/write choice, two rounds each per model; then a deterministic 125M run with
# stock NCCL and the fork, whose final weights must be bit-identical. Tables by tsum.py.
# usage: train.sh <tag> <gpus> [<gpus> ...]        e.g. train.sh tr1 1,2
#   MODELS (default "350m 760m"), STEPS (default 30). With a Tesla V100 set CUDA_DEVICE_MAX_CONNECTIONS=1 in the
#   environment: it then applies to every run, stock NCCL's included.
H=$(cd "$(dirname "$0")" && pwd)
R=${RUNS:-$PWD/runs}
tag=${1:?usage: train.sh <tag> <gpus> [<gpus> ...]}
shift
DRM="NCCL_VRAMSHARE_TRANSPORT=1 NCCL_VRAMSHARE_SPLIT_BYTES=4194304"
for g in "$@"; do
  gn=$(echo "$g" | tr -d ,)
  for m in ${MODELS:-350m 760m}; do
    for r in 1 2; do
      for s in "stock|stock|" "write|fork|$DRM NCCL_VRAMSHARE_AUTO_PULL=0" "auto|fork|$DRM"; do
        IFS='|' read -r name lib env <<< "$s"
        bash "$H/tbench.sh" "$tag-t$m-$name-$gn-r$r" "$lib" "$env" "$g" --model "$m" --steps "${STEPS:-30}" --warmup 5 > /dev/null
        echo "$m GPUs $g $name r$r: $(grep -h -o -E '^# [0-9.]+ ms per step, [0-9,]+ training tokens/s' "$R/$tag-t$m-$name-$gn-r$r.txt") $(grep -m1 '^# transports' "$R/$tag-t$m-$name-$gn-r$r.txt" | cut -c15-)"
      done
    done
  done
  for s in "stock|stock|" "auto|fork|$DRM"; do
    IFS='|' read -r name lib env <<< "$s"
    bash "$H/tbench.sh" "$tag-det-$name-$gn" "$lib" "$env" "$g" --model 125m --steps 10 --warmup 2 --deterministic > /dev/null
    echo "deterministic GPUs $g $name: $(grep -h -o 'sha256 [0-9a-f]*; ranks agree: [A-Za-z]*' "$R/$tag-det-$name-$gn.txt")"
  done
done
python3 "$H/tsum.py" "$R" "$tag"
