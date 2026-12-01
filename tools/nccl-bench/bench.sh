#!/bin/bash
# One logged run of ncclmp with a chosen NCCL build and settings.
# usage: bench.sh <label> <build> "<VAR=value ...>" <ncclmp arguments...>
#   <build>: a name under $NCCL_BUILDS (default ~/nccl-builds; <name>/lib/libnccl.so.2) or a path to a lib directory.
#   The log is $RUNS/<label>.txt (default ./runs): ncclmp's table, the exit code, which transports NCCL used (from
#   NCCL_DEBUG=INFO, one file per process: <label>.nccl.<host>.<pid>), VRAMShare's pair lines and warnings.
#   NCCLMP: the ncclmp binary (default: next to this script). TMO: timeout in seconds (default 900).
H=$(cd "$(dirname "$0")" && pwd)
B=${NCCL_BUILDS:-$HOME/nccl-builds}
R=${RUNS:-$PWD/runs}
NCCLMP=${NCCLMP:-$H/ncclmp}
mkdir -p "$R"
label=$1 lib=$2 envs=$3
shift 3
case $lib in /*) libdir=$lib ;; *) libdir=$B/$lib/lib ;; esac
out=$R/$label.txt
rm -f "$R/$label".nccl.*
{
  echo "# $(date '+%F %T') $label: lib=$lib env=[$envs] ncclmp $*"
  env LD_LIBRARY_PATH="$libdir" NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,P2P,SHM,ENV NCCL_DEBUG_FILE="$R/$label.nccl.%h.%p" \
    $envs timeout "${TMO:-900}" "$NCCLMP" "$@"
  echo "# exit $?"
  echo "# transports:$(cat "$R/$label".nccl.* 2>/dev/null | grep -o 'via [A-Za-z0-9/]*' | sort | uniq -c | awk '{printf " %s %s %s;", $1, $2, $3}')"
  cat "$R/$label".nccl.* 2>/dev/null | grep -E 'VRAMShare: (rank|CUDA devices|CUDA device [0-9]+ pulls|pair check)|WARN' \
    | sed -E 's/^[^ ]+ [0-9]+:[0-9]+ \[[0-9]+\] //' | sort | uniq -c | head -30 | sed 's/^/# /'
} > "$out" 2>&1
grep -E '^# (exit|transports)|WRONG|ERROR|[0-9] wrong$' "$out" | grep -v ' 0 wrong$' | head -8
