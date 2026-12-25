#!/bin/bash
# Full-parameter fine-tune of one A14B expert on a metadata CSV. Run it twice, with EXPERT=high and EXPERT=low:
# lr 1e-5 (1e-4 for the two condition projectors), AdamW, bf16, gradient checkpointing, DeepSpeed ZeRO-2, 1 clip per GPU, 480x640.
# Needs `pip install deepspeed==0.19.5`.
#
#   EXPERT=high CKPT=weights/w0-a14b-midtrain-high.safetensors DATA_ROOT=$PWD/my_data META=$PWD/my_data/metadata.csv \
#   OUT=runs/my_finetune_a14b_high EPOCHS=5 bash scripts/train_a14b.sh
#
# Env: EXPERT, CKPT, DATA_ROOT, META, OUT, EPOCHS (default 1), NUM_FRAMES (81), LR (1e-5), COND_LR (1e-4),
#      SAVE_STEPS (500; the final step is always saved), GPUS, PORT, BASE_MODEL_DIR (models/Wan2.2-I2V-A14B),
#      DS_CONFIG (scripts/accelerate_zero2_1node.yaml), EXTRA (further train.py flags). See docs/post_training.md.
set -euo pipefail
: "${EXPERT:?high or low}" "${CKPT:?}" "${DATA_ROOT:?}" "${META:?}" "${OUT:?}"
W0_REPO=${W0_REPO:-$(cd "$(dirname "$0")/.." && pwd)}
IFS=, read -ra G <<<"${GPUS:-0,1,2,3,4,5,6,7}"; NP=${#G[@]}
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3,4,5,6,7} PYTHONPATH=$W0_REPO PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
mkdir -p "$OUT"
cd "$W0_REPO"
exec accelerate launch --config_file "${DS_CONFIG:-$W0_REPO/scripts/accelerate_zero2_1node.yaml}" \
  --num_processes "$NP" --num_machines 1 --main_process_port "${PORT:-29770}" train.py \
  --model a14b --expert "$EXPERT" --base_model_dir "${BASE_MODEL_DIR:-$W0_REPO/models/Wan2.2-I2V-A14B}" \
  --dit_checkpoint "$CKPT" \
  --dataset_base_path "$DATA_ROOT" --dataset_metadata_path "$META" \
  --height 480 --width 640 --num_frames "${NUM_FRAMES:-81}" \
  --learning_rate "${LR:-1e-5}" --cond_learning_rate "${COND_LR:-1e-4}" --num_epochs "${EPOCHS:-1}" --save_steps "${SAVE_STEPS:-500}" \
  --use_gradient_checkpointing --dataset_num_workers 8 \
  --output_path "$OUT" ${EXTRA:-}
