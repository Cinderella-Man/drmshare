#!/bin/bash
# One logged torchrun of ddp_bench.py with a chosen NCCL.
# usage: dbench.sh <label> <pip|build> "<VAR=value ...>" <processes> <gpus, e.g. 0,1> <ddp_bench.py arguments...>
#   pip = PyTorch's own NCCL (its nvidia-nccl wheel); otherwise <build> as in bench.sh, put in by LD_PRELOAD.
#   Log: $RUNS/<label>.txt with the table, the NCCL version each process loaded and the transports.
#   TORCHRUN: the torchrun of the Python environment with PyTorch (default: torchrun on PATH).
H=$(cd "$(dirname "$0")" && pwd)
B=${NCCL_BUILDS:-$HOME/nccl-builds}
R=${RUNS:-$PWD/runs}
mkdir -p "$R"
label=$1 lib=$2 envs=$3 np=$4 gpus=$5
shift 5
out=$R/$label.txt
rm -f "$R/$label".nccl.*
pre=""
case $lib in pip) ;; /*) pre="LD_PRELOAD=$lib/libnccl.so.2" ;; *) pre="LD_PRELOAD=$B/$lib/lib/libnccl.so.2" ;; esac
{
  echo "# $(date '+%F %T') $label: nccl=$lib env=[$envs] torchrun $np on GPUs $gpus: ddp_bench.py $*"
  env $pre DDP_GPUS=$gpus CUDA_DEVICE_ORDER=PCI_BUS_ID NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,P2P,SHM \
    NCCL_DEBUG_FILE="$R/$label.nccl.%h.%p" $envs timeout "${TMO:-1200}" \
    "${TORCHRUN:-torchrun}" --standalone --nproc_per_node=$np --master-port=$((29500 + RANDOM % 1000)) "$H/ddp_bench.py" "$@" 2>&1 \
    | grep -v -E '^(W|I)[0-9]{4} |torch.distributed.run|OMP_NUM_THREADS|^\*+$|Setting OMP'
  echo "# exit ${PIPESTATUS[0]}"
  echo "# nccl loaded:$(cat "$R/$label".nccl.* 2>/dev/null | grep -o 'NCCL version [^ ]*' | sort | uniq -c | awk '{printf " %s %s;", $1, $4}')"
  echo "# transports:$(cat "$R/$label".nccl.* 2>/dev/null | grep -o 'via [A-Za-z0-9/]*' | sort | uniq -c | awk '{printf " %s %s %s;", $1, $2, $3}')"
  cat "$R/$label".nccl.* 2>/dev/null | grep -E 'VRAMShare: (pair check|Simple buffer|CUDA device [0-9]+ pulls)|WARN' | grep -v rma_socket \
    | sed -E 's/^[^ ]+ [0-9]+:[0-9]+ \[[0-9]+\] //' | sort | uniq -c | head -12 | sed 's/^/# /'
} > "$out" 2>&1
grep -E '^# (exit|nccl loaded|transports)|wrong$|ms per step|Error|error' "$out" | grep -v ': 0 wrong$' | head -10
