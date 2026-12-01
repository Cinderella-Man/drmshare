#!/bin/bash
# All-reduce speed and correctness per GPU set, one process per GPU: stock NCCL, the fork in write mode
# (NCCL_VRAMSHARE_AUTO_PULL=0) and the fork with its automatic read/write choice, two rounds each; first a back-to-back
# check with every size card to card. Then the table (summarize.py) and what the fork chose for each pair.
# usage: pairs.sh <tag> <gpus> [<gpus> ...]       e.g. pairs.sh ar1 0,1 1,2 0,1,2
#   Builds "stock" and "fork" under $NCCL_BUILDS (see README.md); VRAMShare's nvidia-drm loaded. The same run on the P2P
#   guide's patched driver with "stock" gives the real-P2P column (NCCL then says "via P2P").
H=$(cd "$(dirname "$0")" && pwd)
R=${RUNS:-$PWD/runs}
tag=${1:?usage: pairs.sh <tag> <gpus> [<gpus> ...]}
shift
DRM="NCCL_VRAMSHARE_TRANSPORT=1 NCCL_VRAMSHARE_SPLIT_BYTES=4194304"
ALLDRM="NCCL_VRAMSHARE_TRANSPORT=1 NCCL_SHM_DISABLE=1 NCCL_NET_DISABLE_INTRA=1 NCCL_PROTO=Simple"
for g in "$@"; do
  n=$(echo "$g" | tr ',' '\n' | wc -l); gn=$(echo "$g" | tr -d ,)
  echo "== GPUs $g $(date +%T)"
  bash "$H/bench.sh" "$tag-c2c-$gn-P" fork "$ALLDRM" -n "$n" -g "$g" -P stale 65536 4194304 500
  for r in 1 2; do
    bash "$H/bench.sh" "$tag-stock-$gn-P-r$r" stock "" -n "$n" -g "$g" -P perf 1048576 268435456
    bash "$H/bench.sh" "$tag-write-$gn-P-r$r" fork "$DRM NCCL_VRAMSHARE_AUTO_PULL=0" -n "$n" -g "$g" -P perf 1048576 268435456
    bash "$H/bench.sh" "$tag-auto-$gn-P-r$r" fork "$DRM" -n "$n" -g "$g" -P perf 1048576 268435456
  done
  echo "-- what the fork chose:"
  cat "$R/$tag-auto-$gn-P-r1".nccl.* 2>/dev/null \
    | grep -o -E "VRAMShare: rank [0-9]+ .* and rank [0-9]+ [^,]*, (both ways at once: .*|write mode .*)|VRAMShare: rank [0-9]+: (read|write) mode on every pair[^(]*|pulls from rank [0-9]+" \
    | sed -E 's/ \(each [^)]*\)//' | sort | uniq -c
done
python3 "$H/summarize.py" "$R" "$tag" 1048576,4194304,16777216,67108864,268435456
