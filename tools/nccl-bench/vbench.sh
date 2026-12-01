#!/bin/bash
# One logged vLLM run (vllm_ab.py) with a chosen NCCL on chosen GPUs.
# usage: vbench.sh <label> <pip|build> "<VAR=value ...>" <gpus, e.g. 0,1> <vllm_ab.py arguments after model/out...>
#   pip = vLLM's own NCCL; otherwise <build> as in bench.sh, given to PyTorch (LD_PRELOAD) and to vLLM's own NCCL
#   wrapper (VLLM_NCCL_SO_PATH). VLLM_PYTHON: the Python with vLLM (default python3). VLLM_MODEL: the model directory
#   (the published numbers: Qwen2.5-1.5B-Instruct). Log: $RUNS/<label>.txt, the answers in $RUNS/<label>.answers.json.
H=$(cd "$(dirname "$0")" && pwd)
B=${NCCL_BUILDS:-$HOME/nccl-builds}
R=${RUNS:-$PWD/runs}
M=${VLLM_MODEL:?set VLLM_MODEL to the model directory}
mkdir -p "$R"
label=$1 lib=$2 envs=$3 gpus=$4
shift 4
out=$R/$label.txt
rm -f "$R/$label".nccl.*
pre=""
case $lib in pip) ;; /*) so=$lib/libnccl.so.2 ;; *) so=$B/$lib/lib/libnccl.so.2 ;; esac
[ "$lib" != pip ] && pre="LD_PRELOAD=$so VLLM_NCCL_SO_PATH=$so"
{
  echo "# $(date '+%F %T') $label: nccl=$lib env=[$envs] GPUs $gpus: vllm_ab.py $*"
  env $pre CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$gpus VLLM_NO_USAGE_STATS=1 \
    NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,P2P,SHM NCCL_DEBUG_FILE="$R/$label.nccl.%h.%p" $envs timeout "${TMO:-1500}" \
    "${VLLM_PYTHON:-python3}" "$H/vllm_ab.py" "$M" "$R/$label.answers.json" "$@" 2>&1 \
    | grep -E 'RESULT|Error|error|Traceback|NCCL|nccl|all.reduce|allreduce|out of memory' | grep -v -E 'NCCL INFO' | tail -25
  echo "# exit ${PIPESTATUS[0]}"
  echo "# nccl loaded:$(cat "$R/$label".nccl.* 2>/dev/null | grep -o 'NCCL version [^ ]*' | sort | uniq -c | awk '{printf " %s %s;", $1, $4}')"
  echo "# transports:$(cat "$R/$label".nccl.* 2>/dev/null | grep -o 'via [A-Za-z0-9/]*' | sort | uniq -c | awk '{printf " %s %s %s;", $1, $2, $3}')"
  cat "$R/$label".nccl.* 2>/dev/null | grep -E 'VRAMShare: (pair check|Simple buffer|CUDA device [0-9]+ pulls)|WARN' | grep -v rma_socket \
    | sed -E 's/^[^ ]+ [0-9]+:[0-9]+ \[[0-9]+\] //' | sort | uniq -c | head -12 | sed 's/^/# /'
} > "$out" 2>&1
grep -E '^RESULT|^# (exit|nccl loaded|transports)' "$out"
