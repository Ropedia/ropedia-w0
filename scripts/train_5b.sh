#!/bin/bash
# Full-parameter fine-tune of the 5B model on a metadata CSV:
# lr 1e-5, AdamW, bf16, gradient checkpointing, plain DDP, 1 clip per GPU (global batch = number of GPUs), 480x640.
#
#   CKPT=weights/w0-5b-midtrain.safetensors DATA_ROOT=$PWD/my_data META=$PWD/my_data/metadata.csv \
#   OUT=runs/my_finetune_5b EPOCHS=5 [GPUS=0,1,2,3,4,5,6,7] bash scripts/train_5b.sh
#
# Env: CKPT (warm start; released checkpoint or a step-N.safetensors), DATA_ROOT, META, OUT, EPOCHS (default 1),
#      NUM_FRAMES (81), LR (1e-5), COND_LR (unset = one parameter group),
#      SAVE_STEPS (500; the final step is always saved), GPUS, PORT, BASE_MODEL_DIR (models/Wan2.2-TI2V-5B),
#      EXTRA (further train.py flags). See docs/post_training.md for the data format.
set -euo pipefail
: "${CKPT:?}" "${DATA_ROOT:?}" "${META:?}" "${OUT:?}"
W0_REPO=${W0_REPO:-$(cd "$(dirname "$0")/.." && pwd)}
IFS=, read -ra G <<<"${GPUS:-0,1,2,3,4,5,6,7}"; NP=${#G[@]}
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3,4,5,6,7} PYTHONPATH=$W0_REPO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
COND=(); [ -n "${COND_LR:-}" ] && COND=(--cond_learning_rate "$COND_LR")
mkdir -p "$OUT"
cd "$W0_REPO"
DIST=(); [ "$NP" -gt 1 ] && DIST=(--multi_gpu)   # accelerate rejects --multi_gpu with one process
exec accelerate launch ${DIST[@]+"${DIST[@]}"} --num_processes "$NP" --num_machines 1 --mixed_precision bf16 \
  --main_process_port "${PORT:-29541}" train.py \
  --model 5b --base_model_dir "${BASE_MODEL_DIR:-$W0_REPO/models/Wan2.2-TI2V-5B}" \
  --dit_checkpoint "$CKPT" \
  --dataset_base_path "$DATA_ROOT" --dataset_metadata_path "$META" \
  --height 480 --width 640 --num_frames "${NUM_FRAMES:-81}" \
  --learning_rate "${LR:-1e-5}" "${COND[@]}" --num_epochs "${EPOCHS:-1}" --save_steps "${SAVE_STEPS:-500}" \
  --use_gradient_checkpointing --dataset_num_workers 8 \
  --output_path "$OUT" ${EXTRA:-}
