#!/bin/bash
# One logged torchrun of train_gpt.py (GPT training, PyTorch DDP) with a chosen NCCL.
# usage: tbench.sh <label> <pip|build> "<VAR=value ...>" <gpus, e.g. 1,2> <train_gpt.py arguments...>
#   <build> as in dbench.sh; one process per GPU listed. Log: $RUNS/<label>.txt with the run's output (ms per step,
#   training tokens/s, the weights' hash), the NCCL version each process loaded and the transports.
H=$(cd "$(dirname "$0")" && pwd)
B=${NCCL_BUILDS:-$HOME/nccl-builds}
R=${RUNS:-$PWD/runs}
mkdir -p "$R"
label=$1 lib=$2 envs=$3 gpus=$4
shift 4
np=$(echo "$gpus" | tr ',' '\n' | wc -l)
out=$R/$label.txt
rm -f "$R/$label".nccl.*
pre=""
case $lib in pip) ;; /*) pre="LD_PRELOAD=$lib/libnccl.so.2" ;; *) pre="LD_PRELOAD=$B/$lib/lib/libnccl.so.2" ;; esac
{
  echo "# $(date '+%F %T') $label: nccl=$lib env=[$envs] GPUs $gpus: train_gpt.py $*"
  env $pre TRAIN_GPUS=$gpus CUDA_DEVICE_ORDER=PCI_BUS_ID NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,P2P,SHM \
    NCCL_DEBUG_FILE="$R/$label.nccl.%h.%p" $envs timeout "${TMO:-1200}" \
    "${TORCHRUN:-torchrun}" --standalone --nproc_per_node=$np --master-port=$((29500 + RANDOM % 1000)) "$H/train_gpt.py" "$@" 2>&1 \
    | grep -v -E '^(W|I)[0-9]{4} |torch.distributed.run|OMP_NUM_THREADS|^\*+$|Setting OMP'
  echo "# exit ${PIPESTATUS[0]}"
  echo "# nccl loaded:$(cat "$R/$label".nccl.* 2>/dev/null | grep -o 'NCCL version [^ ]*' | sort | uniq -c | awk '{printf " %s %s;", $1, $4}')"
  echo "# transports:$(cat "$R/$label".nccl.* 2>/dev/null | grep -o 'via [A-Za-z0-9/]*' | sort | uniq -c | awk '{printf " %s %s %s;", $1, $2, $3}')"
} > "$out" 2>&1
grep -E '^# [0-9.]+ ms per step|^# exit [^0]|Error|error|out of memory' "$out" | head -3
