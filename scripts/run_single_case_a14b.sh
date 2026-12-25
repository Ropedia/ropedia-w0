#!/bin/bash
# Single-clip inference with the Ropedia W0 A14B model (two experts: high-noise + low-noise).
# A clip directory must contain: video.mp4 (its first frame conditions the model; the rest is the reference),
# data.npz (intrinsics + camera-to-world extrinsics), skeleton.mp4 (rendered skeleton condition) and prompt.txt.
# FPS (default 16) sets the fps of the written videos; CFG (default 5.0) the guidance scale (3.0 for robot data);
# NUM_FRAMES (default 81) the clip length;
# BASE_MODEL_DIR (default models/Wan2.2-I2V-A14B) the local download of the full Wan-AI/Wan2.2-I2V-A14B repository.
# Needs one GPU with at least 80 GB (73 GB peak with both experts loaded).
set -eu
W0_REPO=${W0_REPO:-$(cd "$(dirname "$0")/.." && pwd)}
export PYTHONPATH=$W0_REPO
SEG=${1:?usage: run_single_case_a14b.sh <clip_dir> <high.safetensors> <low.safetensors> [out_dir]}
HI=${2:?}; LO=${3:?}
OUT=${4:-./out_case_a14b}
if [ -z "${PROMPT:-}" ]; then
  if [ -s "$SEG/prompt.txt" ]; then PROMPT=$(cat "$SEG/prompt.txt")
  else PROMPT=$(python -c "import numpy as np,sys; z=np.load(sys.argv[1],allow_pickle=True); print(str(z['caption']) if 'caption' in z.files else '')" "$SEG/data.npz"); fi
fi
[ -n "$PROMPT" ] || { echo "no prompt: set PROMPT, or add $SEG/prompt.txt or a 'caption' field to data.npz" >&2; exit 1; }
python "$W0_REPO/inference.py" --model a14b \
  --video "$SEG/video.mp4" --camera_params "$SEG/data.npz" --skeleton_video "$SEG/skeleton.mp4" \
  --camera_in_dim 32 --skeleton_in_dim 16 \
  --ckpt "$HI" --ckpt2 "$LO" --ckpt_type full --base_model_dir "${BASE_MODEL_DIR:-$W0_REPO/models/Wan2.2-I2V-A14B}" \
  --height 480 --width 640 --num_frames "${NUM_FRAMES:-81}" --fps "${FPS:-16}" --start_frame 0 \
  --cfg_scale "${CFG:-5.0}" --num_inference_steps 50 --seed 0 \
  --prompt "$PROMPT" \
  --output_dir "$OUT"
