# Post-training (fine-tuning)

Fine-tune the released checkpoints on your own clips. All DiT weights are trained, including the camera and skeleton condition layers; the text encoder and the VAE stay frozen.

Set up the environment, the base model and the weights as described in the [README](../README.md); 5B training needs no extra packages, A14B training also needs DeepSpeed (`pip install deepspeed==0.19.5`).

## Data

Prepare your own clips in this layout (folder and file names are free; the CSV points to them):

```
my_data/
  metadata.csv
  clip_0001/
    video.mp4       RGB clip
    skeleton.mp4    rendered skeleton condition on a black background
    data.npz        camera parameters
  clip_0002/
    ...
```

`metadata.csv` has one row per clip, with paths relative to `DATA_ROOT` (here `my_data/`). Quote prompts that contain commas:

```csv
video,prompt,camera_plucker,hand_skeleton_video
clip_0001/video.mp4,"The robot reaches forward, then grasps the cup.",clip_0001/data.npz,clip_0001/skeleton.mp4
```

| Column | Content |
|---|---|
| `video` | RGB clip, 640x480 (or another 4:3 size, which is resized). Crop other aspect ratios to 4:3 beforehand and adjust the intrinsics to the crop: the loader would center-crop the frames but not correct the camera, which silently misaligns the two. The first `NUM_FRAMES` frames are used (default 81; must be 4k+1). Provide at least that many frames. The first frame conditions the model. |
| `prompt` | Text description of the clip. |
| `camera_plucker` | Path to an `.npz` with per-frame intrinsics `intrinsics` (T,3,3), in pixels at 640x480, and camera-to-world poses `extrinsics_c2w` (T,4,4), OpenCV convention, translation in meters. The Pluecker map is computed from them on the fly, relative to frame 0. If the intrinsics refer to another 4:3 resolution, pass `EXTRA="--camera_src_h H --camera_src_w W"`. |
| `hand_skeleton_video` | Skeleton video, frame-aligned with `video` and of the same size. For human hands, `tools/render_skeleton.py` renders it from `hand_kp` (T,2,21,2) pixel keypoints in `data.npz`. |
| `hand_skeleton_mask` | Optional. Path to a `.npy` of shape (T,), 1 = skeleton usable, 0 = not. Leave the cell empty or drop the column for no masking. |

These are the same files as for inference; the clip folders in `examples/` show what each one looks like. They are inference examples, not training data.

## Train

```bash
# 5B: 8 GPUs, 1 clip per GPU; add GPUS=0 to run on a single GPU
CKPT=weights/w0-5b-midtrain.safetensors DATA_ROOT=$PWD/my_data META=$PWD/my_data/metadata.csv \
  OUT=runs/my_finetune_5b EPOCHS=5 bash scripts/train_5b.sh

# A14B: the two experts are trained separately, on 8 GPUs each
EXPERT=high CKPT=weights/w0-a14b-midtrain-high.safetensors DATA_ROOT=$PWD/my_data META=$PWD/my_data/metadata.csv \
  OUT=runs/my_finetune_a14b_high EPOCHS=5 bash scripts/train_a14b.sh
EXPERT=low CKPT=weights/w0-a14b-midtrain-low.safetensors DATA_ROOT=$PWD/my_data META=$PWD/my_data/metadata.csv \
  OUT=runs/my_finetune_a14b_low EPOCHS=5 bash scripts/train_a14b.sh
```

| Variable | Default | Meaning |
|---|---|---|
| `EXPERT` | required for A14B | `high` or `low`; `CKPT` must be the matching expert |
| `CKPT` | required | Checkpoint to start from: a released one or a `step-N.safetensors` of an earlier run |
| `DATA_ROOT`, `META` | required | Data folder and CSV |
| `OUT` | required | Output folder |
| `EPOCHS` | 1 | Passes over the CSV |
| `SAVE_STEPS` | 500 | Save a checkpoint every N steps; the last step is always saved |
| `LR` | 1e-5 | Learning rate |
| `COND_LR` | 5B: same as `LR`; A14B: 1e-4 | Learning rate of the camera and skeleton condition layers |
| `NUM_FRAMES` | 81 | Frames per clip (4k+1) |
| `GPUS` | 0,1,2,3,4,5,6,7 | GPUs to use |
| `BASE_MODEL_DIR` | `models/Wan2.2-TI2V-5B` / `models/Wan2.2-I2V-A14B` | Base model download |
| `EXTRA` | | Further `train.py` flags, see `python train.py --help` |

- **Memory:** 5B takes about 62 GB on one GPU and about 72 GB per GPU on 8 GPUs (640x480, 81 frames, measured on H200). A14B takes about 97 GB per GPU on 8 GPUs (DeepSpeed ZeRO-2).
- **Interrupted runs:** the optimizer state is not saved. To continue, pass the last `step-N.safetensors` as `CKPT` and use a new `OUT`.

## Use the result

Each `step-N.safetensors` is a complete checkpoint in the format of the released weights (5B: about 10 GB, A14B: about 29 GB per expert):

```bash
CFG=3.0 FPS=30 bash scripts/run_single_case_5b.sh [CLIP_DIR] runs/my_finetune_5b/step-N.safetensors outputs/my_clip
CFG=3.0 FPS=30 bash scripts/run_single_case_a14b.sh [CLIP_DIR] runs/my_finetune_a14b_high/step-N.safetensors runs/my_finetune_a14b_low/step-N.safetensors outputs/my_clip_a14b
```
