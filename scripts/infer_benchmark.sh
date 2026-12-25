#!/bin/bash
# Inference on every row of one or more metadata CSVs, spread over GPUs. Defaults = the robot benchmark protocol
# (cfg 3.0, 30 fps, 81 frames, 640x480, 50 steps, seed 0); docs/benchmarks.md lists the settings of each benchmark.
#
#   MODEL=5b   CKPT=<ckpt> DATA_ROOT=<dir> OUT=<dir> GPUS=0,1 bash scripts/infer_benchmark.sh
#   MODEL=a14b HIGH=<high> LOW=<low> DATA_ROOT=<dir> OUT=<dir> GPUS=0,1 bash scripts/infer_benchmark.sh
#
# Env: SPLITS (eval_seen,eval_unseen): reads DATA_ROOT/metadata_<split>.csv, whose paths are relative to DATA_ROOT;
#      CFG (3.0), FPS (30), NUM_FRAMES (81), GPUS (0), BASE_MODEL_DIR (models/Wan2.2-TI2V-5B or models/Wan2.2-I2V-A14B).
# Writes OUT/metadata_<split>/idx<i>_pred.mp4 and skips existing predictions, so it can be resumed.
set -u
: "${MODEL:?5b or a14b}" "${DATA_ROOT:?}" "${OUT:?}"
MD=$DATA_ROOT; IFS=, read -ra SPL <<<"${SPLITS:-eval_seen,eval_unseen}"; CFG=${CFG:-3.0}; IFS=, read -ra G <<<"${GPUS:-0}"; n=${#G[@]}
W0_REPO=${W0_REPO:-$(cd "$(dirname "$0")/.." && pwd)}
export PYTHONPATH=$W0_REPO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ "$MODEL" = a14b ]; then
  : "${HIGH:?}" "${LOW:?}"
  M=(--model a14b --ckpt "$HIGH" --ckpt2 "$LOW" --ckpt_type full --camera_in_dim 32 --skeleton_in_dim 16
     --base_model_dir "${BASE_MODEL_DIR:-$W0_REPO/models/Wan2.2-I2V-A14B}")
else
  : "${CKPT:?}"
  M=(--model 5b --ckpt "$CKPT" --ckpt_type full --camera_in_dim 96 --skeleton_in_dim 48
     --base_model_dir "${BASE_MODEL_DIR:-$W0_REPO/models/Wan2.2-TI2V-5B}")
fi
nrows(){ python -c "import csv,sys; print(sum(1 for _ in csv.DictReader(open(sys.argv[1]))))" "$1"; }

# Round-robin the missing windows of all splits over the GPUs.
declare -A Q; k=0
for s in "${SPL[@]}"; do
  for i in $(seq 0 $(( $(nrows "$MD/metadata_$s.csv") - 1 ))); do
    [ -s "$OUT/metadata_$s/idx${i}_pred.mp4" ] && continue
    g=${G[$((k % n))]}; Q[$g]="${Q[$g]:-} $s:$i"; k=$((k + 1))
  done
done
echo "$k windows to run on ${n} GPU(s)"

work(){ # <gpu> "<split:idx ...>"
  for s in "${SPL[@]}"; do
    idxs=$(for w in $2; do [ "${w%%:*}" = "$s" ] && echo -n "${w#*:},"; done); [ -z "$idxs" ] && continue
    mkdir -p "$OUT/metadata_$s"
    CUDA_VISIBLE_DEVICES=$1 python "$W0_REPO/inference.py" --data_root "$DATA_ROOT" --metadata "$MD/metadata_$s.csv" --idx "${idxs%,}" "${M[@]}" \
      --height 480 --width 640 --num_frames "${NUM_FRAMES:-81}" --fps "${FPS:-30}" --scene_scale 1.0 \
      --cfg_scale "$CFG" --num_inference_steps 50 --seed 0 --output_dir "$OUT/metadata_$s" \
      < /dev/null >> "$OUT/infer_gpu$1.log" 2>&1
  done
}
mkdir -p "$OUT"
for g in "${!Q[@]}"; do work "$g" "${Q[$g]}" & done; wait
left=0
for s in "${SPL[@]}"; do
  for i in $(seq 0 $(( $(nrows "$MD/metadata_$s.csv") - 1 ))); do [ -s "$OUT/metadata_$s/idx${i}_pred.mp4" ] || left=$((left + 1)); done
done
[ $left = 0 ] || { echo "$left windows failed, see $OUT/infer_gpu*.log; run again to retry" >&2; exit 1; }
echo "done: all predictions are in $OUT"
