#!/usr/bin/env python
"""Ropedia W0 inference.

    --model 5b     Wan2.2-TI2V-5B, one DiT. --ckpt is a ``w0-5b-*.safetensors`` checkpoint.
    --model a14b   Wan2.2-I2V-A14B, two experts. --ckpt is the high-noise expert (``w0-a14b-*-high.safetensors``),
                   --ckpt2 the low-noise expert (``w0-a14b-*-low.safetensors``); sampling switches at
                   --switch_boundary 0.9. Both experts are resident on the GPU (73 GB peak), so a single 80 GB GPU
                   is required.

Weights: the released full DiT state dicts from ropedia-ai/Ropedia-W0. They already contain the camera and skeleton
condition branches; the defaults (--ckpt_type full, 640x480, 81 frames, and --camera_in_dim / --skeleton_in_dim of
96 / 48 for 5B and 32 / 16 for A14B) match them. ``--base_model_dir`` points at a local download of the full
Wan-AI/Wan2.2-TI2V-5B or Wan-AI/Wan2.2-I2V-A14B repository (default models/Wan2.2-TI2V-5B or models/Wan2.2-I2V-A14B).

A14B prompts are truncated to 320 umT5 tokens by default (--max_prompt_tokens, 0 disables): training captions
were at most about 330 tokens, and the A14B output degrades on longer prompts.

Each sample is a window ``[s, s+num_frames)`` of the source clip; the RGB video, skeleton video,
camera parameters and skeleton mask are all sliced with the same window. Only the first frame of
the window conditions the model; the rest is saved as the GT reference. ``--start_frame N`` picks
``s`` (default 0); ``--random_start`` draws it uniformly, seeded by ``--seed``.

Single-clip mode (explicit files):
    python inference.py --model 5b \\
        --video <clip>/video.mp4 --camera_params <clip>/data.npz --skeleton_video <clip>/skeleton.mp4 \\
        --prompt "<caption>" --ckpt w0-5b-midtrain.safetensors --output_dir ./outputs
    python inference.py --model a14b \\
        --video <clip>/video.mp4 --camera_params <clip>/data.npz --skeleton_video <clip>/skeleton.mp4 \\
        --prompt "<caption>" \\
        --ckpt w0-a14b-midtrain-high.safetensors --ckpt2 w0-a14b-midtrain-low.safetensors --output_dir ./outputs
    Writes <output_dir>/<output_name or "video">_pred.mp4 (+ GT / overlay / concat videos).

CSV mode (rows of a metadata CSV; paths in the CSV are relative to --data_root):
    python inference.py --model 5b \\
        --data_root <DATA_ROOT> --metadata <DATA_ROOT>/metadata.csv --idx 0,1,2,3 \\
        --ckpt w0-5b-midtrain.safetensors --output_dir ./outputs
    Writes <output_dir>/idx<i>_pred.mp4 for every requested row i.

Options that exist for one model only (--ckpt2, --switch_boundary) are listed by ``--model a14b --help``.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # repo root, so `import ropedia_w0` works from anywhere
from ropedia_w0.cli import main  # noqa: E402

if __name__ == "__main__":
    main(__doc__)
