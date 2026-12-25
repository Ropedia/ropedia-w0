# Rebuilding third-party RGB for the benchmark data

The benchmark data release ships our annotations: camera parameters, skeleton renders, prompts, splits and masks (for the egocentric clips, prompts and frame indices only). RGB frames from third-party datasets are **not** redistributed. Each script below fetches exactly the source files it needs from Hugging Face at the revision we used (`--download`; `--fetch` for AgiBot), then regenerates the clips. Every script:
- reads the folder's `rebuild_index.csv`, which holds per-clip source paths relative to the dataset root, the frame indices and the hashes below;
- downloads at a pinned revision: `--revision` defaults to the exact revision we used (table below), and downloads resume when re-run;
- writes `video.mp4` (and `first_frame.png` where used) into the released folder;
- skips clips that already exist, so an interrupted run can be resumed;
- checks each source file and each rebuilt clip against the hashes in `rebuild_index.csv`, and reports mismatches without failing.

Example (any dataset; see each dataset folder's README for its exact command):

```bash
python tools/data_rebuild/omega_home.py --src <SRC> --dst <released omega_home folder> --download --workers 16
```

`gr1_dreamdojo.py` and `agibot.py` also need PyAV, which `requirements.txt` does not install: `pip install av`.

If a Hugging Face download stalls, set `HF_HUB_DISABLE_XET=1`. AgiBotWorld-Beta is gated and needs its terms accepted on the dataset page and `hf auth login`.

| Dataset (HF) | Pinned revision |
|---|---|
| `keycharon/omega-HOME` | `78790401180fef781e2e25d2143fbfb3043a0341` |
| `USC-PSI-Lab/psi-data` | `f51bca1a2c0156e0016e46b37d20d4c0d03bae6d` |
| `nvidia/PhysicalAI-Robotics-GR00T-Teleop-GR1` | `9f68429ad12535d30d1aae33b7945c79c830c8c4` |
| `inclusionAI/OpenAoE-2000h` | `8a61176ec60e8f498e67b25baa7c5ddb8e2633be` |
| `agibot-world/AgiBotWorld-Beta` | `2252b3fdc88dc67fa5d5e4b771e1b86f5e71c278` |

## Integrity hashes

Two kinds of hash in every `rebuild_index.csv`:
- **`source_sha256`: is my source file the one we used?** The SHA-256 of the source file at the pinned revision, which equals its Git LFS sha256 on Hugging Face. Where the source sits inside an archive (psi-data `real/<task>.zip`, AgiBot tar bundles), `source_container` and `source_container_sha256` name the archive and give its LFS sha256, `source_container_member` the file inside it, and `source_sha256` is the hash of the extracted file. The scripts hash each source once before building (cached in `.source_sha256_cache.json` in the output folder) and print "source differs from the pinned revision" for any file that does not match. `--skip_source_check` turns this off.
- **`yuv_sha256`: is my rebuilt clip identical to ours?** The SHA-256 of the decoded yuv420p frames of the clip we used (`ffmpeg -i video.mp4 -map 0:v:0 -f hash -hash sha256 -`). It does not depend on the decoder or on the mp4 container bytes. A match means the rebuilt clip is pixel-identical to ours.

**What to do on a mismatch.**
- If the source check fails, your copy is not the file of the pinned revision (the dataset was updated, or the download is incomplete or damaged). Re-download it at the pinned revision with `--download` (the default `--revision`). If that revision is no longer available on Hugging Face, the clips cannot be rebuilt exactly: contact the dataset authors or us.
- If the sources match but `yuv_sha256` does not, the cause is the encoder (libx264 build or thread count, see below). The clip is still usable.

## Scripts

| Script | Dataset (HF) |
|---|---|
| `omega_home.py` | `keycharon/omega-HOME` |
| `psi0.py` | `USC-PSI-Lab/psi-data` (sources inside `real/<task>.zip`; `--download` extracts them) |
| `gr1_dreamdojo.py` | `nvidia/PhysicalAI-Robotics-GR00T-Teleop-GR1` |
| `egocentric.py` | `inclusionAI/OpenAoE-2000h`; also generates the hands and cameras, which needs the MANO models (`--mano_dir`) |
| `agibot.py` | `agibot-world/AgiBotWorld-Beta` (gated) |

## Encoder notes
- **x264 version and threads:** x264 output depends on its version and on its thread count. The scripts pin the settings our clips were encoded with, and pick the matching ffmpeg build when several are available. With another x264 build, a small fraction of clips may differ slightly in pixel values; frames are never misaligned.
- **GR-1 eval sets:** the frames are matched by parquet timestamp, as in DreamDojo's loader. Seven samples have irregular timestamps; their exact frames are stored in `rebuild_index.csv` (`video_frames=[...]`).
