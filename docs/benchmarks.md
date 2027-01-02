# Benchmarks and evaluation

Run a checkpoint on the benchmark test windows and score it. The benchmark data (test and fine-tuning splits with cameras, skeletons and captions) is at [ropedia-ai/Ropedia-W0-Benchmarks](https://huggingface.co/datasets/ropedia-ai/Ropedia-W0-Benchmarks), one archive per benchmark. Each folder below is used as `DATA_ROOT`:

```bash
hf download ropedia-ai/Ropedia-W0-Benchmarks --repo-type dataset --include "teleop.tar" --local-dir benchmarks
tar xf benchmarks/teleop.tar -C benchmarks      # creates benchmarks/teleop/
```

| Folder | Benchmark | Test splits (`SPLITS`) | Windows | Frames | `CFG` | `FPS` | Scorer |
|---|---|---|---|---|---|---|---|
| `teleop/` | Xp-Teleop | `eval_seen,eval_unseen` | 50 + 50 | 81 | 3.0 | 30 | `score_f40.py` |
| `omega_home/` | ω-HOME | `val_seen,val_unseen` | 50 + 50 | 81 | 3.0 | 30 | `score_f40.py` |
| `psi0/` | Ψ0 | `eval_seen,eval_unseen` | 50 + 50 | 81 | 3.0 | 30 | `score_f40.py` |
| `agibot/` | AgiBot World | `test` | 50 | 81 | 3.0 | 30 | `score_f40.py` |
| `gr1_dreamdojo/` | GR-1 | `eval_inlab49f`, `eval_egodex49f`, `eval_hv49f` | 100, 65, 68 | 49 | 5.0 | 10 | `score_gr1.py` |
| `egocentric/` | Human egocentric video | `ego_100` | 100 | 81 | 5.0 | 16 | `egocentric/` |

All benchmarks use 640×480, 50 steps and seed 0, and the first frame conditions the model.

## 1. Rebuild the third-party videos

`teleop/` is complete. The other folders come without the RGB videos, which we do not redistribute (`egocentric/` also without hands and cameras); one script per folder downloads the source files and rebuilds the clips, see [`tools/data_rebuild/`](../tools/data_rebuild/README.md):

```bash
python tools/data_rebuild/omega_home.py --src <download folder> --dst <omega_home folder> --download --workers 16
```

## 2. Run inference

```bash
# 5B
MODEL=5b CKPT=weights/w0-5b-midtrain.safetensors DATA_ROOT=<teleop folder> OUT=preds/teleop_5b GPUS=0,1,2,3 \
  bash scripts/infer_benchmark.sh
# A14B
MODEL=a14b HIGH=weights/w0-a14b-midtrain-high.safetensors LOW=weights/w0-a14b-midtrain-low.safetensors \
  DATA_ROOT=<teleop folder> OUT=preds/teleop_a14b GPUS=0,1,2,3 bash scripts/infer_benchmark.sh
```

For the other benchmarks, set `SPLITS`, `CFG`, `FPS` and `NUM_FRAMES` from the table, e.g. `SPLITS=eval_inlab49f CFG=5.0 FPS=10 NUM_FRAMES=49` for GR-1. Predictions go to `OUT/metadata_<split>/idx<i>_pred.mp4`; finished windows are skipped when the script is run again. On one H200 a window takes about 25 s with 5B and 4 min with A14B.

## 3. Score

```bash
pip install -r tools/eval/requirements.txt

# Xp-Teleop, ω-HOME, Ψ0, AgiBot World: PSNR / SSIM / LPIPS on frames 2, 4, ..., 80 (pass the same --splits as SPLITS)
python tools/eval/score_f40.py --data_root <teleop folder> --splits eval_seen,eval_unseen \
  --pred "5B=preds/teleop_5b" --pred "A14B=preds/teleop_a14b"

# GR-1: PSNR / SSIM / LPIPS on all 49 frames; --n is the number of windows of the split
python tools/eval/score_gr1.py --pred_dir preds/gr1_5b/metadata_eval_inlab49f --gt_root <gr1_dreamdojo folder>/eval/inlab --n 100 --out metrics/inlab
```

The human egocentric benchmark also measures camera, hand, VBench and FVD metrics and needs extra models; see [`tools/eval/egocentric/`](../tools/eval/egocentric/README.md).

## Long rollouts

With `--chain`, consecutive rows of a CSV form one long video: each window starts from the last generated frame of the previous one.

| Sequences | Windows | Flags | Scoring |
|---|---|---|---|
| `omega_home/long32s/` (≈32 s) | 12 | `--chain --chain_len 12 --chain_seed_increment` | `tools/eval/score_long.py`, all 961 frames |
| `teleop/long30s/` (≈30 s) | 11 | `--chain --chain_len 11` | `tools/eval/score_f40.py`, per window |

The `omega_home/long32s/` sequences come from episodes of the training split, so use them only for models that were not fine-tuned on the full ω-HOME training split. The `teleop/long30s/` sequences come from held-out takes.

```bash
python inference.py --model 5b --data_root <omega_home folder> --metadata <sequence.csv> --idx $(seq -s, 0 11) \
  --chain --chain_len 12 --chain_seed_increment --ckpt weights/w0-5b-midtrain.safetensors \
  --fps 30 --cfg_scale 3.0 --output_dir preds/long_5b
python tools/eval/score_long.py --data_root <omega_home folder> --csv <sequence.csv> --pred_dir preds/long_5b
```
