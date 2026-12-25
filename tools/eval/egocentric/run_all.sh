#!/bin/bash
# All metrics for one method, sharded over GPUs, with the benchmark settings.
#   bash run_all.sh <root> <method> [metrics=cam,hand,pix,vbench,fvd] [gpus=0] [extra args, e.g. --manifest M]
# Environment:
#   PY           python with torch / lpips / mediapipe / scikit-image / opencv (default: python)
#   VPY          python of the VBench env (default: $PY)
#   DA3_STREAMING, DA3_PY, DA3_CONFIG   see eval_cam.py
#   HAND_ARGS    extra args for eval_hand.py (default: "--conf 0.3")
#   VBENCH_DIMS  VBench dims (default: the 3 benchmark dims)
#   CAM_PER_GPU  DA3 shards per GPU (default 2); HAND_SHARDS CPU shards for hand (default 2 x #gpus)
# Logs: <root>/metrics/<method>/logs/. Every script resumes: finished clips are skipped.
# Per-GPU fan-out: cam CAM_PER_GPU shards/GPU (DA3 subprocess), pix/vbench/fvd 1 shard/GPU, hand on CPU.
set -u
ROOT=$(realpath "$1"); M=$2; METRICS=${3:-cam,hand,pix,vbench,fvd}; GPUS=${4:-0}; shift $(( $# < 4 ? $# : 4 )); EXTRA="$*"
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PY=${PY:-python}
VPY=${VPY:-$PY}
HAND_ARGS=${HAND_ARGS:---conf 0.3}
VBENCH_DIMS=${VBENCH_DIMS:-subject_consistency,dynamic_degree,aesthetic_quality}
CAM_PER_GPU=${CAM_PER_GPU:-2}
export PYTHONNOUSERSITE=1
IFS=, read -ra G <<< "$GPUS"; NG=${#G[@]}
HAND_SHARDS=${HAND_SHARDS:-$((2*NG))}
LOG=$ROOT/metrics/$M/logs; mkdir -p "$LOG"
cd "$CODE" || exit 1
run() {  # metric python script nshards_per_gpu [extra script args]
  local metric=$1 py=$2 script=$3 per=$4; shift 4; local xa="$*"; local n=$((NG*per)) pids=()
  for ((i=0;i<n;i++)); do
    g=${G[$((i/per))]}
    $py $script --root "$ROOT" --method $M --shard $i --nshards $n --gpu $g $EXTRA $xa > "$LOG/$metric.$i.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
  echo "$(date +%T) $metric done"
}
run_cpu() {  # hand: CPU only, keep MediaPipe's EGL context off the GPUs
  local pids=()
  for ((i=0;i<HAND_SHARDS;i++)); do
    CUDA_VISIBLE_DEVICES="" __EGL_VENDOR_LIBRARY_FILENAMES=/nonexistent \
      $PY eval_hand.py --root "$ROOT" --method $M --shard $i --nshards $HAND_SHARDS $EXTRA $HAND_ARGS > "$LOG/hand.$i.log" 2>&1 &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait $p; done
  echo "$(date +%T) hand done"
}
t0=$(date +%s)
[[ $METRICS == *cam* ]]    && run cam    $PY  eval_cam.py $CAM_PER_GPU &
[[ $METRICS == *hand* ]]   && run_cpu &
[[ $METRICS == *pix* ]]    && run pix    $PY  eval_pix.py 1 &
[[ $METRICS == *vbench* ]] && run vbench $VPY eval_vbench.py 1 --dims $VBENCH_DIMS &
[[ $METRICS == *fvd* ]]    && { run fvd  $PY  eval_fvd.py 1; $PY eval_fvd.py --root "$ROOT" --method $M --aggregate $EXTRA > "$LOG/fvd.aggregate.log" 2>&1; } &
wait
$PY summarize.py --root "$ROOT" --methods $M > "$LOG/summarize.log" 2>&1
echo "ALL DONE $M in $(( $(date +%s)-t0 ))s"
