#!/usr/bin/env python
"""VBench quality dimensions on custom videos.

Runs the official VBench (Vchitect/VBench @ fd18b3d, package version 0.1.5) in
custom_input mode, in-process via vbench.VBench.evaluate(local=True), on (default):
  subject_consistency, background_consistency, motion_smoothness,
  dynamic_degree, aesthetic_quality, imaging_quality
The benchmark uses only subject_consistency, dynamic_degree, aesthetic_quality
(`--dims subject_consistency,dynamic_degree,aesthetic_quality`; per-video values are
identical to a 6-dim run). Checkpoints are read from / downloaded to
VBENCH_CACHE_DIR (default <cache>/vbench). Per-video raw scores are stored
(dynamic_degree is 0/1 per video; the method-level number is the fraction of dynamic
videos). No VBench leaderboard normalisation.

If valid_frames < 81 the first valid_frames frames are re-encoded losslessly
(libx264 -qp 0) into a scratch dir; otherwise pred.mp4 is symlinked. The scratch
dir is deleted afterwards. Run with the python of the separate VBench env:
  <vbench env>/bin/python eval_vbench.py --root R --method M --dims ...
"""
import os, subprocess, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

DIMS = ["subject_consistency", "background_consistency", "motion_smoothness",
        "dynamic_degree", "aesthetic_quality", "imaging_quality"]


def ffmpeg_bin():
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def main():
    ap = C.base_parser(__doc__)
    ap.add_argument("--dims", default=",".join(DIMS))
    args = C.parse(ap)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    dims = args.dims.split(",")
    rows = C.shard_rows(C.load_manifest(args), args)
    outp = C.out_path(args, "vbench")
    done = {} if args.overwrite else C.load_json(outp)
    todo = []
    for r in rows:
        k = C.key(r)
        if k in done and all(d in done[k] for d in dims):
            continue
        if not os.path.exists(C.pred_video(args.root, args.method, r)):
            done[k] = {"skipped": "missing_pred"}
            continue
        todo.append(r)
    C.dump_json(done, outp)
    if not todo:
        print("nothing to do", flush=True); return

    import torch
    from vbench import VBench
    work = C.mkwork("vbench_")
    try:
        vdir = os.path.join(work, "videos")
        os.makedirs(vdir)
        name_of = {}
        for r in todo:
            fn = f"{r['dataset']}__{r['clip_id']}.mp4"
            src = C.pred_video(args.root, args.method, r)
            n = C.valid_frames(args.root, args.method, r)
            dst = os.path.join(vdir, fn)
            if n < C.N_FRAMES:
                subprocess.run([ffmpeg_bin(), "-y", "-loglevel", "error", "-i", src, "-frames:v", str(n),
                                "-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p", dst], check=True)
            else:
                os.symlink(os.path.abspath(src), dst)
            name_of[os.path.abspath(dst)] = (C.key(r), n)
        t0 = time.time()
        vb = VBench(torch.device("cuda"), None, os.path.join(work, "results"))
        vb.evaluate(videos_path=vdir, name="run", dimension_list=dims, local=True,
                    read_frame=False, mode="custom_input", imaging_quality_preprocessing_mode="longer")
        res = C.load_json(os.path.join(work, "results", "run_eval_results.json"))
        sec = time.time() - t0
        for d in dims:
            avg, per = res[d]
            for v in per:
                k, n = name_of[os.path.abspath(v["video_path"])]
                val = v["video_results"]
                done.setdefault(k, {"valid_frames": n})[d] = float(val) if not isinstance(val, bool) else float(val)
        for r in todo:
            done[C.key(r)]["sec_per_clip_all_dims"] = round(sec / len(todo), 2)
        C.dump_json(done, outp)
        print(f"[{args.shard}] {len(todo)} videos, {sec:.0f}s", flush=True)
    finally:
        C.rmwork(work)
    print("DONE", outp, flush=True)


if __name__ == "__main__":
    main()
