# Human egocentric evaluation

These scripts compute 15 metrics for videos predicted on the human egocentric eval clips:

| Group | Columns | Script | Per-clip field |
|---|---|---|---|
| Camera | ATE (cm), RPE (cm), RRE (°) | `eval_cam.py` | `cam.pred.{ate_se3_m×100, rpe_se3_m×100, rre_deg}` |
| Hand | HandL2 (px), PCK@.1, PCKm@.1, Det (%) | `eval_hand.py --conf 0.3` | `hand.pred.gt.{l2_px, pck@0.1, pck_matched@0.1, det_rate}` |
| Pixel | PSNR, SSIM, LPIPS | `eval_pix.py` | `pix.{psnr, ssim, lpips}` |
| VBench | Cons., Dyn., Aes. (%) | `eval_vbench.py` | `vbench.{subject_consistency, dynamic_degree, aesthetic_quality}×100` |
| FVD | FVD16, FVDfull | `eval_fvd.py` | `fvd.json: all.{fvd_w16, fvd_full}` |

Each column is the mean over the clips of the manifest. FVD is a set statistic computed once over all clips of the manifest. `print_table.py` prints the table.

## Files
| File | Purpose |
|---|---|
| `common.py` | Manifest, paths, video I/O and cache setup shared by all scripts |
| `eval_cam.py` | Camera poses with DA3-Streaming (subprocess in its own env), ATE / RPE / RRE vs the conditioning trajectory |
| `da3_nested_eval.yaml` | The DA3-Streaming config |
| `eval_hand.py` | MediaPipe HandLandmarker keypoints vs the projected dataset hand annotations (CPU) |
| `eval_pix.py` | PSNR / SSIM / LPIPS vs the GT video |
| `eval_vbench.py` | VBench 0.1.5 dimensions (run with the VBench env) |
| `eval_fvd.py`, `fvd_lib.py` | I3D features and FVD (StyleGAN-V convention) |
| `summarize.py` | Merges per-shard jsons into `metrics/<method>/<metric>.json`; writes `metrics/summary*.csv` with all fields |
| `run_all.sh` | Runs every metric for one method, sharded over GPUs, with the benchmark settings |
| `print_table.py` | Prints the 15 metrics for a manifest |

The clip list is `tools/eval/egocentric/manifest_100.csv`: 100 OpenAoE clips.

## Data layout
All paths are relative to one eval root (`--root`, or `$EGO_EVAL_ROOT`, default: the current directory):
```
<root>/
  evalset/<dataset>/<clip_id>/
    video.mp4          GT video, 81 frames, 640x480, 16 fps (frame 0 = conditioning frame)
    data.npz           intrinsics (81,3,3); extrinsics_c2w (81,4,4): OpenCV convention (x right, y down, z forward),
                       metric, re-anchored so that frame 0 = identity
    hands.npz          gt_uv (81,2,21,2) projected hand keypoints in px (hand 0 = left, 1 = right, MediaPipe joint order),
                       gt_valid (81,2), gt_kp3d_cam (81,2,21,3) keypoints in the camera frame (m)
    skeleton.mp4, first_frame.png   inputs for inference (not read by the metrics; first_frame.png = frame 0 of video.mp4)
  outputs/<method>/<dataset>/<clip_id>/
    pred.mp4           prediction, 81 frames, 640x480, 16 fps
    run.json           optional; {"valid_frames": n} with n < 81 scores only the first n frames of pred and GT
  metrics/             written by the scripts
    <method>/{cam,hand,pix,vbench}.json   per clip, key "<dataset>/<clip_id>"
    <method>/fvd.json                     set-level FVD (+ per-dataset split, clip bootstrap std)
    <method>/_campose/, _fvdfeat/         cached DA3 poses / I3D features
    _gtcache/{cam,hand,fvd}/              GT-side estimates (DA3 floor, GT-video detections, GT I3D features)
```
`evalset/` is the `egocentric/` folder of the benchmark data release (after building its clips), linked in place: `mkdir -p <root> && ln -s <egocentric folder> <root>/evalset`. `outputs/` is filled from the inference CLI outputs with `collect_preds.py` (see "Running the evaluation").

`<dataset>` and `<clip_id>` are the first two columns of the manifest. Missing inputs are recorded instead of failing: no `pred.mp4` gives `{"skipped": "missing_pred"}`, no `data.npz` skips the camera metrics, no `hands.npz` reports only the secondary hand reference (`det_gt`).

Every script resumes. Clips already in the output json are skipped (camera failures are retried). Pass `--overwrite` to recompute.

## Setup
Three Python environments are used. The metric code itself only needs the main one; DA3 and VBench run in their own envs because their pinned dependencies conflict.

**1. Main env** (camera wrapper, hand, pixel, FVD, summaries): Python ≥ 3.10 with
`torch`, `numpy`, `scipy`, `opencv-python`, `scikit-image`, `lpips==0.1.4`, `mediapipe`, `imageio`, `imageio-ffmpeg`.
Tested with Python 3.12, torch 2.11 (cu128), numpy 2.4, scipy 1.18, scikit-image 0.26, opencv 5.0, lpips 0.1.4, mediapipe 1.0.0.

**2. DA3-Streaming** (camera poses):
```bash
git clone https://github.com/ByteDance-Seed/Depth-Anything-3
# create an env following the repo's instructions, plus da3_streaming/requirements.txt
# DA3NESTED-GIANT-LARGE-1.1 weights (~6.8 GB) into <checkout>/weights_nested/
mkdir -p Depth-Anything-3/weights_nested
huggingface-cli download depth-anything/DA3NESTED-GIANT-LARGE-1.1 config.json model.safetensors \
  --local-dir Depth-Anything-3/weights_nested
export DA3_STREAMING=$PWD/Depth-Anything-3/da3_streaming     # required
export DA3_PY=<python of the DA3 env>                         # default: python
```
`eval_cam.py` runs `da3_streaming.py` from `$DA3_STREAMING` with `PYTHONPATH=<checkout>/src`, and passes `da3_nested_eval.yaml` (override with `$DA3_CONFIG`). That config is upstream `base_config.yaml` with the nested weights, `loop_enable: False` and `align_lib: 'torch'`. Its weight paths are relative to `da3_streaming/`. Tested with upstream commit `3fe327a6`; DA3 poses are metric, so ATE / RPE use SE(3) alignment without a scale fit.

**3. VBench env** (VBench 0.1.5 = Vchitect/VBench commit `fd18b3d`):
```bash
conda create -p envs/vbench python=3.10 -y && conda activate envs/vbench
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install "setuptools<81" wheel cython        # openai-clip needs pkg_resources
git clone https://github.com/Vchitect/VBench && cd VBench && git checkout fd18b3d && pip install --no-build-isolation -e .
```
Tested versions: torch 2.4.1+cu121, vbench 0.1.5, pyiqa 0.1.10, timm 1.0.12, transformers 4.33.2, numpy 1.26.4, openai-clip 1.0.1. VBench downloads its checkpoints into `$VBENCH_CACHE_DIR` (default `<cache>/vbench`) on first use. For the 3 benchmark dims these are DINO ViT-B/16, RAFT and CLIP ViT-L/14 + the LAION aesthetic head.

**4. Model files** (put them in the cache dir, or point the env var at them):
| File | Default location | Override | Source |
|---|---|---|---|
| MediaPipe `hand_landmarker.task` (md5 `15318430ea3851670fe9914116a9cfad`) | `<cache>/mediapipe/hand_landmarker.task` | `HAND_TASK` | https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task |
| StyleGAN-V `i3d_torchscript.pt` (md5 `8d45542982dc92282a73cb852e3c53d4`) | `<cache>/fvd/i3d_torchscript.pt` | `I3D_PATH` | https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt?dl=1 |
| LPIPS AlexNet | downloaded by torchvision into `<cache>/torch` | `TORCH_HOME` | automatic |

The cache dir is `--cache`, else `$EGO_EVAL_CACHE`, else `<root>/metrics/cache`. `TORCH_HOME`, `HF_HOME`, `TMPDIR`, `XDG_CACHE_HOME`, `MPLCONFIGDIR` and `VBENCH_CACHE_DIR` default to sub-directories of it (values already set in the environment win). Temporary frames for DA3 and VBench are written under `<cache>/tmp` and deleted afterwards.

## Running the evaluation
1. Link the data and generate predictions for the 100 clips (`docs/benchmarks.md`, "Human egocentric video": cfg 5.0, fps 16, seed 0, 81 frames at 640×480). The CLI conditions on frame 0 of each clip's `video.mp4`; `first_frame.png` is the same frame stored losslessly. Then place the predictions as `outputs/<method>/<dataset>/<clip_id>/pred.mp4` with `collect_preds.py`:
```bash
mkdir -p <root> && ln -s <egocentric folder> <root>/evalset
python tools/eval/egocentric/collect_preds.py --preds <infer_benchmark.sh OUT>/metadata_ego_100 \
  --manifest tools/eval/egocentric/manifest_100.csv --root <root> --method <method>
```
2. Run all metrics for each method:
```bash
cd tools/eval/egocentric
export PYTHONNOUSERSITE=1
export PY=<main env python> VPY=<vbench env python>
export DA3_STREAMING=<checkout>/da3_streaming DA3_PY=<da3 env python>
MANIFEST=$(realpath manifest_100.csv)
bash run_all.sh <root> <method> cam,hand,pix,vbench,fvd 0,1,2,3 --manifest $MANIFEST
```
   `run_all.sh` applies the benchmark settings: hand with `--conf 0.3` on CPU (`HAND_ARGS`), VBench with `--dims subject_consistency,dynamic_degree,aesthetic_quality` (`VBENCH_DIMS`), and FVD aggregated over the manifest. The equivalent single-process commands are:
```bash
$PY  eval_cam.py    --root <root> --method <m> --manifest $MANIFEST --gpu 0
CUDA_VISIBLE_DEVICES= __EGL_VENDOR_LIBRARY_FILENAMES=/nonexistent \
$PY  eval_hand.py   --root <root> --method <m> --manifest $MANIFEST --conf 0.3
$PY  eval_pix.py    --root <root> --method <m> --manifest $MANIFEST --gpu 0
$VPY eval_vbench.py --root <root> --method <m> --manifest $MANIFEST --gpu 0 \
     --dims subject_consistency,dynamic_degree,aesthetic_quality
$PY  eval_fvd.py    --root <root> --method <m> --manifest $MANIFEST --gpu 0          # I3D features
$PY  eval_fvd.py    --root <root> --method <m> --manifest $MANIFEST --aggregate      # -> fvd.json
```
   Every script accepts `--shard i --nshards n` (merge the shard files with `summarize.py --root <root>`).
   `__EGL_VENDOR_LIBRARY_FILENAMES=/nonexistent` stops MediaPipe from opening an EGL context on GPU 0 even when running on CPU.
3. Print the table:
```bash
$PY print_table.py --root <root> --methods <method>,<method>
```
   `--manifest` defaults to `manifest_100.csv`. `--{cam,hand,pix,vbench,fvd}_dir` read a metric from another directory (e.g. a separate hand run). `print_table.py` warns if `hand.json` was not computed with `--conf 0.3` or if `fvd.json` was aggregated over a different number of clips than the manifest.

The GT-video estimates (`gt_floor` in `cam.json` / `hand.json`) give the estimator-noise floor. For VBench, run `eval_vbench.py --method _gt`, which scores the GT videos.

## Runtime (one H200 per process)
| Metric | Per clip | Notes |
|---|---|---|
| cam | ~45–50 s per DA3 run | First run per clip also estimates the GT video (floor; cached). DA3 reloads its 6.8 GB weights in every subprocess. Two shards per GPU fit easily. |
| hand | ~1–4 s (CPU, stride 4) | GT-video detections are cached once per clip |
| pix | ~3–8 s | SSIM on CPU dominates |
| vbench | ~13–17 s for all 6 dims | plus ~20 s model loading per process |
| fvd | ~0.3–2 s features | aggregation with 200 bootstrap resamples takes ~30 s |


## Notes
- **FVD.** Compare FVD only between methods scored on exactly the same clips. The aggregation uses the clips that have `_fvdfeat` files and are in the manifest; `fvd.json` stores `n_clips`. Bootstrap re-sampling inflates the FVD value itself, so read `boot_std` as spread only.
- **VBench.** Raw per-video scores, no leaderboard normalisation. `dynamic_degree` is 0/1 per video, so on 100 clips it moves in steps of 1.
