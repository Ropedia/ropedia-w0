![](assets/banner.jpg)

# Ropedia W0: Scaling Loco-Manipulation World Models across Embodiments with Human Experience

<a href="https://arxiv.org/abs/2610.26855"><img src="https://img.shields.io/badge/arXiv-2610.26855-b31b1b.svg?logo=arxiv&logoColor=b31b1b" alt="arXiv"></a>
<a href="https://ropedia.github.io/ropedia-w0/"><img src="https://img.shields.io/badge/Project-Website-blue" alt="Project Page"></a>
<a href="https://youtu.be/5I3a1G-mDko"><img src="https://img.shields.io/badge/YouTube-Video-red?logo=youtube&logoColor=red" alt="YouTube Video"></a>
<a href="https://huggingface.co/ropedia-ai/Ropedia-W0"><img src="https://img.shields.io/badge/Hugging%20Face-Model-yellow" alt="Hugging Face Model"></a>
<a href="https://huggingface.co/spaces/hugging-apps/ropedia-w0"><img src="https://img.shields.io/badge/Hugging%20Face-Demo-blueviolet" alt="Hugging Face Demo"></a>
<a href="https://huggingface.co/datasets/ropedia-ai/Xp-Teleop"><img src="https://img.shields.io/badge/Hugging%20Face-Teleop%20Data-orange" alt="Xp-Teleop data"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-green" alt="License"></a>

https://github.com/user-attachments/assets/5c870c18-7bab-4433-91df-1da36e50c90c

**Ropedia W0** is an egocentric world foundation model that learns **loco-manipulation** from **10k hours of human experience** and transfers it across embodiments, from robot arms to humanoids and from grippers to dexterous hands, through **one shared kinematic interface** of camera poses and projected skeletons.

## 🔥 Highlights

- **Model: One World Model, Multiple Embodiments.** A unified egocentric loco-manipulation world foundation model spanning humans and diverse robots, from robotic arms to humanoids with grippers or dexterous hands, conditioned on camera poses and projected kinematic skeletons.
- **Data: 13K Hours of Unified Experience.** 10K hours of human and 3K hours of robot egocentric video, with metric camera trajectories, kinematic skeletons, and hierarchical captions.
- **Scaling: Scaling Human Experience to Robots.** More human pre-training data consistently improves world prediction for both humans and robots.
- **Performance: State of the Art Across Embodiments.** Leading results on five robot benchmarks and held-out human videos, spanning zero-shot, few-shot, and full-data post-training settings.
- **Applications: From Prediction to Interaction and Planning.** Supports real-time, minute-long interactive VR rollouts through distillation, alongside policy evaluation, model-based planning, and world-action modeling.

## 🤗 Models and Data

| Repository | What it is | Use it to |
|---|---|---|
| [Ropedia-W0](https://huggingface.co/ropedia-ai/Ropedia-W0) | Base models (5B and A14B), pre-trained and mid-trained | Run inference, or fine-tune on your own robot |
| [Ropedia-W0-Finetuned](https://huggingface.co/ropedia-ai/Ropedia-W0-Finetuned) | Models fine-tuned on Xp-Teleop, ω-HOME, Ψ0 and GR-1 | Run or evaluate on these benchmarks directly |
| [Ropedia-W0-Benchmarks](https://huggingface.co/datasets/ropedia-ai/Ropedia-W0-Benchmarks) | Processed benchmark data | Reproduce the evaluation |
| [Xp-Teleop](https://huggingface.co/datasets/ropedia-ai/Xp-Teleop) | Our G1 teleoperation dataset | Train or build your own benchmark |

## 📝 To-Do List

- [x] Release technical report
- [x] Release inference code (5B and A14B)
- [x] Release 5B checkpoints, pre-trained and mid-trained ([Hugging Face](https://huggingface.co/ropedia-ai/Ropedia-W0))
- [x] Release A14B checkpoints, pre-trained and mid-trained ([Hugging Face](https://huggingface.co/ropedia-ai/Ropedia-W0))
- [x] Release Xp-Teleop teleoperation data ([Hugging Face](https://huggingface.co/datasets/ropedia-ai/Xp-Teleop))
- [x] Release post-training code (5B and A14B)
- [x] Release benchmark fine-tuned checkpoints, 5B and A14B on Xp-Teleop, ω-HOME, Ψ0 and GR-1 ([Hugging Face](https://huggingface.co/ropedia-ai/Ropedia-W0-Finetuned))
- [x] Release evaluation code and benchmark data ([Hugging Face](https://huggingface.co/datasets/ropedia-ai/Ropedia-W0-Benchmarks))

## 🛠️ Installation

### Prerequisites
- **System:** Linux.
- **Hardware:** an NVIDIA GPU with at least 40 GB of memory for the 5B model (31 GB peak at 640×480, 81 frames), or 80 GB for the A14B model (73 GB peak with both experts loaded). The code has been verified on H200.
- **Software:**
  - [Conda](https://docs.anaconda.com/miniconda/install/#quick-command-line-install) with Python 3.12.
  - An NVIDIA driver supporting CUDA 12.8 (for CUDA 13 drivers see the note in step 2).
  - No custom CUDA extensions are needed; attention uses PyTorch SDPA.

### Installation Steps
1. Clone the repo:
    ```sh
    git clone https://github.com/Ropedia/ropedia-w0.git
    cd ropedia-w0
    ```
2. Create the environment and install the dependencies (torch 2.11 with CUDA 12.8):
    ```sh
    conda create -n ropedia-w0 python=3.12 -y
    conda activate ropedia-w0
    pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
    pip install -r requirements.txt
    ```
    - **CUDA 13 drivers (>= 580):** install the default PyPI wheels instead (`pip install torch==2.13.0 torchvision==0.28.0`), then `pip install -r requirements.txt`.
    - Install into a fresh environment (a venv works the same way). Swapping torch inside an existing one can leave two cuDNN versions behind, and the first convolution then fails with `CUDNN_STATUS_NOT_INITIALIZED`.
    - Check: `python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.
    - Tested on H200 with driver 570 / CUDA 12.8 (torch 2.11.0+cu128, transformers 5.13.1, safetensors 0.8.0, numpy 2.4.6).
3. Download the base model (the full repository). The 5B model needs Wan2.2-TI2V-5B, the A14B model needs Wan2.2-I2V-A14B:
    ```sh
    hf download Wan-AI/Wan2.2-TI2V-5B --local-dir models/Wan2.2-TI2V-5B      # for w0-5b-*
    hf download Wan-AI/Wan2.2-I2V-A14B --local-dir models/Wan2.2-I2V-A14B    # for w0-a14b-*
    ```
    Any other location works with `--base_model_dir` (or `BASE_MODEL_DIR` for the scripts).

## 📦 Pretrained Weights

The Ropedia W0 checkpoints are hosted on Hugging Face at [`ropedia-ai/Ropedia-W0`](https://huggingface.co/ropedia-ai/Ropedia-W0). Download them to `weights/` (or pass their paths to the scripts below):
```sh
hf download ropedia-ai/Ropedia-W0 w0-5b-midtrain.safetensors --local-dir weights             # 5B, 10 GB
hf download ropedia-ai/Ropedia-W0 w0-a14b-midtrain-high.safetensors w0-a14b-midtrain-low.safetensors --local-dir weights   # A14B, 57 GB
```

| Model | Parameters | Training data | Resolution | File |
|---|---|---|---|---|
| Ropedia W0 5B (mid-trained) | 5B | human + robot video | 640×480, 81 frames | `w0-5b-midtrain.safetensors` |
| Ropedia W0 5B (pre-trained) | 5B | human egocentric video | 640×480, 81 frames | `w0-5b-pretrain.safetensors` |
| Ropedia W0 A14B (mid-trained) | 14B × 2 experts | human + robot video | 640×480, 81 frames | `w0-a14b-midtrain-high.safetensors` + `w0-a14b-midtrain-low.safetensors` |
| Ropedia W0 A14B (pre-trained) | 14B × 2 experts | human egocentric video | 640×480, 81 frames | `w0-a14b-pretrain-high.safetensors` + `w0-a14b-pretrain-low.safetensors` |

The A14B model is a mixture of two experts, as in Wan2.2-I2V-A14B: the high-noise expert runs the early denoising steps and the low-noise expert the late ones, so every A14B run loads one `-high` and one `-low` file.

## 🚀 Inference
Run inference on one clip with the provided script. [`examples/`](examples/README.md) ships 18 ready-to-run clips from Xp-Teleop, ω-HOME, AgiBot World, GR-1 and human egocentric video (Xperience-10M, EgoDex, OpenAoE):
```bash
# 5B
CFG=3.0 FPS=30 bash scripts/run_single_case_5b.sh examples/xp_teleop_playdoh_tub weights/w0-5b-midtrain.safetensors outputs/playdoh_tub
# A14B: high-noise expert, then low-noise expert
CFG=3.0 FPS=30 bash scripts/run_single_case_a14b.sh examples/xp_teleop_playdoh_tub weights/w0-a14b-midtrain-high.safetensors weights/w0-a14b-midtrain-low.safetensors outputs/playdoh_tub_a14b
# robot clips: CFG=3.0 FPS=30 (GR-1 clips also NUM_FRAMES=49 FPS=10); human clips: the defaults (cfg 5.0, fps 16)
```
A clip directory holds `video.mp4` (its first frame conditions the model), `data.npz` (camera intrinsics and camera-to-world poses), `skeleton.mp4` (the rendered skeleton condition) and `prompt.txt`. To render `skeleton.mp4` from human hand keypoints, run `python tools/render_skeleton.py [CLIP_DIR]`.

The scripts run `inference.py` with the following arguments (`--model a14b` adds `--ckpt2 [LOW_CKPT]`):
```bash
python inference.py --model 5b \
    --video [CLIP_DIR]/video.mp4 \
    --camera_params [CLIP_DIR]/data.npz \
    --skeleton_video [CLIP_DIR]/skeleton.mp4 \
    --prompt [TEXT_PROMPT] \
    --ckpt [CKPT] \
    --num_frames 81 --height 480 --width 640 --fps [FPS] \
    --cfg_scale [CFG] --num_inference_steps 50 --seed 0 \
    --output_dir [OUTPUT_DIR]
```
#### Key Arguments:
🎥 Conditions
- `--camera_params`: `data.npz` with per-frame intrinsics and camera-to-world poses (OpenCV convention); poses are taken relative to the first frame of the window.
- `--skeleton_video`: skeleton condition video on a black background, frame-aligned with the window.
- `--scene_scale`: multiplier on the camera translation (default 1.0).
- `--disable_camera` / `--disable_skeleton`: run without one of the conditions.

🎬 Window and sampling
- `--num_frames`, `--height`, `--width`: 81 frames at 640×480 for the released checkpoints.
- `--start_frame`: first frame of the window in the source video (default 0).
- `--fps`: frame rate of the written videos (16 for human egocentric data, 30 for robot data).
- `--cfg_scale`, `--num_inference_steps`, `--seed`: sampling settings; we use 50 steps, seed 0, and cfg 5.0 on human video / 3.0 on robot data.
- `--chain` (CSV mode): long videos from consecutive windows, each starting from the last generated frame of the previous one; see [`docs/benchmarks.md`](docs/benchmarks.md#long-rollouts).

📦 Checkpoints
- `--ckpt`: the Ropedia W0 checkpoint (a full DiT state dict, `--ckpt_type full`). For A14B this is the high-noise expert and `--ckpt2` the low-noise expert.
- `--base_model_dir`: local download of the base repository (default `models/Wan2.2-TI2V-5B` for 5B, `models/Wan2.2-I2V-A14B` for A14B).
- `--camera_in_dim` / `--skeleton_in_dim`: 96 / 48 for 5B and 32 / 16 for A14B (the defaults of each CLI; they follow the latent channels of the respective VAE).
- A14B only: `--switch_boundary` (default 0.9) is the point in the timestep range where sampling hands over from the high-noise to the low-noise expert, and `--max_prompt_tokens` (default 320) truncates long prompts, which otherwise degrade the A14B output.

#### Input Format
A clip directory holds:

| File | Content |
|---|---|
| `video.mp4` | RGB, 640×480, 81 frames. Only the first frame conditions the model; the other frames are kept as the reference (`video_gt.mp4`). |
| `data.npz` | `extrinsics_c2w` (T,4,4): camera-to-world poses, OpenCV convention; `intrinsics` (T,3,3) in pixels. |
| `skeleton.mp4` | Skeleton condition video on a black background, frame-aligned with `video.mp4`. For human hands, store `hand_kp` (T,2,21,2) pixel keypoints in `data.npz` and run `python tools/render_skeleton.py [CLIP_DIR]`. |
| `prompt.txt` | Text prompt. |

Batch inference over a CSV (`--data_root`, `--metadata`, `--idx`) loads the model once per process; see `python inference.py --model 5b --help` or `python inference.py --model a14b --help`.

## 🔧 Post-training

`train.py` fine-tunes a released checkpoint on your own clips (full-parameter training of the DiT):

```bash
# 5B; 8 GPUs by default, GPUS=0 for a single GPU (about 62 GB)
CKPT=weights/w0-5b-midtrain.safetensors DATA_ROOT=$PWD/my_data META=$PWD/my_data/metadata.csv \
  OUT=runs/my_finetune_5b EPOCHS=5 bash scripts/train_5b.sh
```

[`docs/post_training.md`](docs/post_training.md) describes the data format, the options and A14B training. The saved checkpoints have the format of the released ones.

## 📊 Evaluation

[`docs/benchmarks.md`](docs/benchmarks.md) shows how to run and score a checkpoint on Xp-Teleop, ω-HOME, Ψ0, AgiBot World, GR-1 and the human egocentric test set.

## ⚖️ License

- **Code:** [Apache License 2.0](LICENSE).
- **Model weights:** [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
- **Xp-Teleop data:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The Wan2.2 base model and the source datasets of the example clips remain subject to their original licenses.

## 📚 Citation

```bibtex
@article{liu2026ropedia,
  title={{Ropedia W0}: Scaling Loco-Manipulation World Models across Embodiments with Human Experience},
  author={Liu, Tianqi and Zhao, Hanfei and Liang, Qifeng and Pang, Hui En and Xu, Jiarui and Mu, Sayang and Qiu, Penghao and Zhang, YingSheng and Wang, Jun and Cao, Ziang and Sun, Mingze and Cao, Yukang and Hong, Fangzhou and Chen, Zhaoxi and Liu, Ziwei},
  journal={arXiv preprint arXiv:2610.26855},
  year={2026}
}
```

## 🙏 Acknowledgments

We thank the authors of the following projects and datasets.

<details>
<summary><b>Base model and code</b> — click to expand</summary>

- [Wan2.2](https://github.com/Wan-Video/Wan2.2)
- [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio)
- [Depth Anything 3](https://github.com/ByteDance-Seed/Depth-Anything-3)
- [WiLoR](https://github.com/rolpotamias/WiLoR)

</details>

<details>
<summary><b>Human egocentric datasets</b> — click to expand</summary>

- [Xperience-10M](https://huggingface.co/datasets/ropedia-ai/xperience-10m)
- [Ego4D](https://ego4d-data.org/)
- [Ego-Exo4D](https://ego-exo4d-data.org/)
- [EgoDex](https://github.com/apple/ml-egodex)
- [EPIC-KITCHENS](https://epic-kitchens.github.io/)
- [HoloAssist](https://holoassist.github.io/)
- [Egocentric-10K](https://huggingface.co/datasets/builddotai/Egocentric-10K)
- [EgoVerse](https://arxiv.org/abs/2604.07607)
- [HOI4D](https://hoi4d.github.io/)
- [EgoPAT3Dv2](https://github.com/ai4ce/EgoPAT3Dv2)
- [ARCTIC](https://arctic.is.tue.mpg.de/)
- [H2O](https://taeinkwon.com/projects/h2o/)
- [TACO](https://taco2024.github.io/)
- [FPHA](https://guiggh.github.io/publications/first-person-hands/)
- [EgoSuite](https://huggingface.co/collections/LightwheelAI/egosuite-open100k)
- [OpenAoE](https://huggingface.co/datasets/inclusionAI/OpenAoE-2000h)

</details>

<details>
<summary><b>Robot datasets</b> — click to expand</summary>

- [AgiBot World](https://github.com/OpenDriveLab/AgiBot-World)
- [DROID](https://droid-dataset.github.io/)
- [RH20T](https://rh20t.github.io/)
- [Fourier ActionNet](https://huggingface.co/datasets/FourierIntelligence/ActionNet)
- [GR00T-Teleop-GR1](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-Teleop-GR1)
- [Humanoid Everyday](https://humanoideveryday.github.io/)
- [UnifoLM-WBT](https://huggingface.co/collections/unitreerobotics/unifolm-wbt-dataset)
- [HumanPlus](https://humanoid-ai.github.io/)
- [HIW-500](https://bitrobot-foundation.github.io/humanoids-in-the-wild-500-hours/)
- [Dexora](https://arxiv.org/abs/2605.18722)
- [DECO](https://arxiv.org/abs/2602.05513)
- [T-Rex](https://arxiv.org/abs/2606.17055)
- [VTouch++](https://arxiv.org/abs/2604.20444)
- [Ψ0](https://huggingface.co/datasets/USC-PSI-Lab/psi-data)
- [ω-HOME](https://huggingface.co/datasets/keycharon/omega-HOME)
- [DreamDojo](https://github.com/NVIDIA/DreamDojo)
- [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO)

</details>
