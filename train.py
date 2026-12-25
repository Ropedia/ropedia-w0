"""Post-training (fine-tuning) of Ropedia W0 on a metadata CSV.

Full-parameter flow-matching SFT of one DiT with the camera and hand-skeleton conditions.
Launch with ``accelerate``:

  5B (one DiT, plain DDP, 8 GPUs):
    accelerate launch --multi_gpu --num_processes 8 --mixed_precision bf16 train.py --model 5b \\
      --base_model_dir models/Wan2.2-TI2V-5B --dit_checkpoint weights/w0-5b-midtrain.safetensors \\
      --dataset_base_path <data root> --dataset_metadata_path <data root>/metadata_train.csv \\
      --height 480 --width 640 --num_frames 81 --learning_rate 1e-5 --num_epochs 1 --save_steps 500 \\
      --use_gradient_checkpointing --output_path runs/my_finetune

  A14B (two experts = two runs, DeepSpeed ZeRO-2):
    accelerate launch --config_file scripts/accelerate_zero2_1node.yaml train.py --model a14b --expert high \\
      --base_model_dir models/Wan2.2-I2V-A14B --dit_checkpoint weights/w0-a14b-midtrain-high.safetensors ...

The CSV needs the columns ``video, prompt, camera_plucker, hand_skeleton_video`` (optionally ``hand_skeleton_mask``),
with paths relative to --dataset_base_path (see docs/post_training.md).
Saved checkpoints (``step-N.safetensors``) are full DiT state dicts in the same format as the released weights, so
``inference.py`` loads them with ``--ckpt_type full``.
"""
import os, sys, glob, argparse, warnings
import torch
import accelerate
from safetensors.torch import load_file

from ropedia_w0.core import UnifiedDataset, ModelConfig
from ropedia_w0.core.data.operators import ToAbsolutePath, LoadCameraPlucker, LoadFrameMaskNpy
from ropedia_w0.pipelines.wan_video import WanVideoPipeline
from ropedia_w0.cli import MODELS, get_dits, attach_condition_branches
from ropedia_w0.diffusion.training_module import DiffusionTrainingModule
from ropedia_w0.diffusion.loss import FlowMatchSFTLoss
from ropedia_w0.diffusion.runner import launch_training_task
from ropedia_w0.diffusion.logger import ModelLogger

# A14B experts split the 1000-step training schedule at index 358 (sigma 0.9, the same point as
# --switch_boundary 0.9 at inference): the high-noise expert trains on [0, 0.358), the low-noise one on [0.358, 1).
EXPERT_TIMESTEPS = {"high": (0.0, 0.358), "low": (0.358, 1.0)}
PROJECTORS = ("camera_patch_embed", "skeleton_patch_embed")


def build_pipeline(model: str, base_model_dir: str, expert: str, device):
    """Load text encoder + VAE + one DiT from a local download of the base repository (no download here)."""
    os.environ.setdefault("DIFFSYNTH_SKIP_DOWNLOAD", "true")
    cfg = MODELS[model]
    base = os.path.abspath(base_model_dir)
    sub = {"high": "high_noise_model", "low": "low_noise_model"}[expert] if model == "a14b" else ""
    dit_files = sorted(glob.glob(os.path.join(base, sub, "diffusion_pytorch_model*.safetensors")))
    missing = [p for p in cfg["base_files"] if not os.path.exists(os.path.join(base, p))]
    if not dit_files:
        missing.append(os.path.join(sub, "diffusion_pytorch_model*.safetensors"))
    if missing:
        sys.exit(f"{cfg['base_repo']} base model not found at {base} (missing: {missing}).\n"
                 f"Download it with\n  hf download {cfg['base_repo']} --local-dir {cfg['base_model_dir']}\n"
                 f"and pass the directory with --base_model_dir.")
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16, device=device,
        model_configs=[ModelConfig(path=os.path.join(base, "models_t5_umt5-xxl-enc-bf16.pth")),
                       ModelConfig(path=dit_files),
                       ModelConfig(path=os.path.join(base, cfg["base_files"][0]))],
        tokenizer_config=ModelConfig(path=os.path.join(base, "google", "umt5-xxl")),
        redirect_common_files=False,
    )
    if pipe.dit is None:
        sys.exit(f"no DiT loaded from {dit_files}")
    return pipe


class W0TrainingModule(DiffusionTrainingModule):
    def __init__(self, pipe, camera_in_dim, skeleton_in_dim, dit_checkpoint=None,
                 use_gradient_checkpointing=True, use_gradient_checkpointing_offload=False,
                 min_timestep_boundary=0.0, max_timestep_boundary=1.0,
                 cam_drop_prob=0.0, skel_drop_prob=0.0, both_drop_prob=0.0):
        super().__init__()
        if not use_gradient_checkpointing:
            warnings.warn("Gradient checkpointing is disabled. Make sure you have enough VRAM.")
        self.pipe = pipe
        # Zero-init camera / skeleton projectors on the DiT (same modules as at inference). They must exist before
        # the warm start below, otherwise the checkpoint's projector weights would be dropped as unexpected keys.
        attach_condition_branches(self.pipe, camera_in_dim=camera_in_dim, skeleton_in_dim=skeleton_in_dim)
        if dit_checkpoint is not None:
            self.load_dit_checkpoint(dit_checkpoint)

        self.switch_pipe_to_training_mode(self.pipe, "dit")   # all DiT weights train; text encoder and VAE stay frozen
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.min_timestep_boundary = min_timestep_boundary
        self.max_timestep_boundary = max_timestep_boundary
        # Condition dropout (off by default): zero the encoded camera / skeleton latents so the
        # zero-init, bias-free projectors contribute exactly nothing -> a clean null branch for CFG.
        self.cam_drop_prob, self.skel_drop_prob, self.both_drop_prob = cam_drop_prob, skel_drop_prob, both_drop_prob
        if cam_drop_prob + skel_drop_prob + both_drop_prob > 1.0 + 1e-6:
            raise ValueError("cam_drop_prob + skel_drop_prob + both_drop_prob must be <= 1")

    def load_dit_checkpoint(self, ckpt_path):
        """Warm start from a full DiT checkpoint (the released weights or a file saved by this trainer).

        Keys may carry the ``pipe.dit.`` prefix or not. Loads with strict=False (a warm start may legitimately
        add modules), skips shape-mismatched tensors, and refuses to continue when the checkpoint has no
        camera / skeleton projector: training would then silently start from untrained conditioning.
        """
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
        sd = load_file(ckpt_path) if ckpt_path.endswith(".safetensors") else torch.load(ckpt_path, map_location="cpu")
        sd = {(k.split("pipe.dit.", 1)[1] if "pipe.dit." in k else k): v for k, v in sd.items()}
        for name, dit in get_dits(self.pipe):
            cur = dit.state_dict()
            skipped = [k for k, v in sd.items() if k in cur and tuple(cur[k].shape) != tuple(v.shape)]
            if skipped:
                print(f"[dit-warmstart] `{name}`: skipping {len(skipped)} shape-mismatched tensors "
                      f"(fresh init): {skipped[:4]}{'...' if len(skipped) > 4 else ''}", flush=True)
            sd_ok = {k: v for k, v in sd.items() if k not in skipped}
            result = dit.load_state_dict(sd_ok, strict=False)
            print(f"[dit-warmstart] `{name}` <- {ckpt_path}: loaded {len(sd_ok) - len(result.unexpected_keys)}/{len(sd)} "
                  f"tensors, missing={len(result.missing_keys)} unexpected={len(result.unexpected_keys)}", flush=True)
            absent = [f"{p}.weight" for p in PROJECTORS if f"{p}.weight" in result.missing_keys]
            if absent:
                raise RuntimeError(
                    f"{ckpt_path} has no {absent}. Training would start from untrained condition projectors "
                    f"and silently ignore that conditioning. Check --camera_in_dim / --skeleton_in_dim "
                    f"(5B: 96 / 48, A14B: 32 / 16) and that this is a Ropedia W0 checkpoint.")

    def get_pipeline_inputs(self, data):
        video = data["video"]
        inputs_shared = {
            "input_video": video,
            "input_image": video[0],
            "height": video[0].size[1], "width": video[0].size[0], "num_frames": len(video),
            "camera_plucker": data.get("camera_plucker"),
            "hand_skeleton_video": data.get("hand_skeleton_video"),
            "hand_skeleton_mask": data.get("hand_skeleton_mask"),
            # Do not change: training-mode pipeline settings.
            "cfg_scale": 1, "tiled": False, "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "cfg_merge": False,
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
        }
        return inputs_shared, {"prompt": data["prompt"]}, {}

    def _apply_cond_dropout(self, inputs_shared):
        if self.cam_drop_prob == 0 and self.skel_drop_prob == 0 and self.both_drop_prob == 0:
            return inputs_shared
        r = torch.rand(1).item()
        thr_cam = self.cam_drop_prob
        thr_skel = thr_cam + self.skel_drop_prob
        thr_both = thr_skel + self.both_drop_prob
        drop_cam = (r < thr_cam) or (thr_skel <= r < thr_both)
        drop_skel = thr_cam <= r < thr_both
        for drop, key in ((drop_cam, "camera_latents"), (drop_skel, "skeleton_latents")):
            if drop and inputs_shared.get(key) is not None:
                inputs_shared[key] = torch.zeros_like(inputs_shared[key])
        return inputs_shared

    def forward(self, data, inputs=None):
        if inputs is None:
            inputs = self.get_pipeline_inputs(data)
        inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
        for unit in self.pipe.units:
            inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        inputs_shared, inputs_posi, inputs_nega = inputs
        inputs_shared = self._apply_cond_dropout(inputs_shared)
        return FlowMatchSFTLoss(self.pipe, **inputs_shared, **inputs_posi)


def build_parser():
    p = argparse.ArgumentParser(description="Ropedia W0 post-training (flow-matching SFT with camera + skeleton conditions)")
    g = p.add_argument_group("model")
    g.add_argument("--model", choices=list(MODELS), required=True, help="5b (Wan2.2-TI2V-5B) or a14b (Wan2.2-I2V-A14B, one expert per run)")
    g.add_argument("--base_model_dir", type=str, default=None, help="local download of the base repository (default: models/Wan2.2-TI2V-5B or models/Wan2.2-I2V-A14B)")
    g.add_argument("--expert", choices=list(EXPERT_TIMESTEPS), default=None, help="A14B only: which expert to train; sets the timestep range (high [0, 0.358), low [0.358, 1))")
    g.add_argument("--dit_checkpoint", type=str, default=None, help="warm start: a released checkpoint or a step-N.safetensors of this trainer (full DiT incl. projectors). Omit to start from the base model with zero-init projectors")
    g.add_argument("--camera_in_dim", type=int, default=None, help="camera projector input channels (default by model: 5B 96, A14B 32)")
    g.add_argument("--skeleton_in_dim", type=int, default=None, help="skeleton projector input channels (default by model: 5B 48, A14B 16)")
    g.add_argument("--max_timestep_boundary", type=float, default=None, help="override the expert timestep range (fraction of the 1000-step schedule)")
    g.add_argument("--min_timestep_boundary", type=float, default=None)
    g = p.add_argument_group("data")
    g.add_argument("--dataset_base_path", type=str, required=True, help="root the CSV paths are relative to")
    g.add_argument("--dataset_metadata_path", type=str, required=True, help="CSV with columns video, prompt, camera_plucker, hand_skeleton_video[, hand_skeleton_mask]")
    g.add_argument("--dataset_repeat", type=int, default=1)
    g.add_argument("--dataset_num_workers", type=int, default=8)
    g.add_argument("--height", type=int, default=480)
    g.add_argument("--width", type=int, default=640)
    g.add_argument("--num_frames", type=int, default=81, help="frames per clip, must be 4k+1")
    g.add_argument("--camera_src_h", type=int, default=None, help="resolution the intrinsics were calibrated at, if not --height/--width (same aspect ratio only)")
    g.add_argument("--camera_src_w", type=int, default=None)
    g.add_argument("--camera_relative_first_frame", default=True, action=argparse.BooleanOptionalAction, help="express the camera relative to frame 0 (as at inference)")
    g.add_argument("--camera_scene_scale", type=float, default=1.0)
    g.add_argument("--no_shuffle", action="store_true", help="read the CSV in row order (for a pre-shuffled CSV)")
    g.add_argument("--dataset_start_row", type=int, default=0, help="skip the first N rows (with --no_shuffle: the rows an interrupted run already used; the optimizer state is not restored)")
    g = p.add_argument_group("training")
    g.add_argument("--learning_rate", type=float, default=1e-5)
    g.add_argument("--cond_learning_rate", type=float, default=None, help="separate learning rate for the two condition projectors (unset: one parameter group)")
    g.add_argument("--weight_decay", type=float, default=0.01)
    g.add_argument("--num_epochs", type=int, default=1)
    g.add_argument("--save_steps", type=int, default=None, help="save step-N.safetensors every N steps and at the end (unset: epoch-N.safetensors per epoch)")
    g.add_argument("--output_path", type=str, required=True)
    g.add_argument("--gradient_accumulation_steps", type=int, default=1)
    g.add_argument("--use_gradient_checkpointing", action="store_true")
    g.add_argument("--use_gradient_checkpointing_offload", action="store_true")
    g.add_argument("--find_unused_parameters", action="store_true")
    g.add_argument("--cam_drop_prob", type=float, default=0.0, help="condition dropout: drop the camera only")
    g.add_argument("--skel_drop_prob", type=float, default=0.0, help="condition dropout: drop the skeleton only")
    g.add_argument("--both_drop_prob", type=float, default=0.0, help="condition dropout: drop both")
    return p


if __name__ == "__main__":
    args = build_parser().parse_args()
    cfg = MODELS[args.model]
    if args.base_model_dir is None:
        args.base_model_dir = cfg["base_model_dir"]
    if args.camera_in_dim is None:
        args.camera_in_dim = cfg["camera_in_dim"]
    if args.skeleton_in_dim is None:
        args.skeleton_in_dim = cfg["skeleton_in_dim"]
    if args.model == "a14b" and args.expert is None:
        sys.exit("--expert high|low is required for --model a14b (one expert per run)")
    t_min, t_max = EXPERT_TIMESTEPS[args.expert] if args.expert else (0.0, 1.0)
    if args.min_timestep_boundary is not None:
        t_min = args.min_timestep_boundary
    if args.max_timestep_boundary is not None:
        t_max = args.max_timestep_boundary
    if args.num_frames % 4 != 1:
        sys.exit(f"--num_frames must be 4k+1 for the video VAE, got {args.num_frames}")

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)],
    )

    cam_src_hw = (args.camera_src_h, args.camera_src_w) if args.camera_src_h and args.camera_src_w else None
    dataset = UnifiedDataset(
        base_path=args.dataset_base_path,
        metadata_path=args.dataset_metadata_path,
        repeat=args.dataset_repeat,
        data_file_keys=["video", "hand_skeleton_video", "camera_plucker", "hand_skeleton_mask"],
        main_data_operator=UnifiedDataset.default_video_operator(
            base_path=args.dataset_base_path, height=args.height, width=args.width,
            height_division_factor=16, width_division_factor=16,
            num_frames=args.num_frames, time_division_factor=4, time_division_remainder=1,
        ),
        special_operator_map={
            "camera_plucker": ToAbsolutePath(args.dataset_base_path) >> LoadCameraPlucker(
                height=args.height, width=args.width, num_frames=args.num_frames, src_hw=cam_src_hw,
                relative_first_frame=args.camera_relative_first_frame, scene_scale=args.camera_scene_scale),
            "hand_skeleton_mask": LoadFrameMaskNpy(num_frames=args.num_frames, base_path=args.dataset_base_path),
        },
    )
    if args.dataset_start_row > 0:
        n0 = len(dataset.data)
        dataset.data = dataset.data[args.dataset_start_row:]
        print(f"[start-row] dropped the first {args.dataset_start_row} rows: {n0} -> {len(dataset.data)}")
    if accelerator.is_main_process:
        n = len(dataset.data)
        print(f"[data] {n} rows x {args.dataset_repeat} -> about {n * args.dataset_repeat // accelerator.num_processes} steps/epoch "
              f"at 1 clip per GPU ({accelerator.num_processes} GPUs); {args.width}x{args.height}x{args.num_frames}", flush=True)
        print(f"[model] {args.model}{' ' + args.expert if args.expert else ''} from {args.base_model_dir}, timesteps [{t_min}, {t_max}), "
              f"camera_in_dim={args.camera_in_dim} skeleton_in_dim={args.skeleton_in_dim}, warm start: {args.dit_checkpoint}", flush=True)

    pipe = build_pipeline(args.model, args.base_model_dir, args.expert, accelerator.device)
    model = W0TrainingModule(
        pipe, camera_in_dim=args.camera_in_dim, skeleton_in_dim=args.skeleton_in_dim,
        dit_checkpoint=args.dit_checkpoint,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        min_timestep_boundary=t_min, max_timestep_boundary=t_max,
        cam_drop_prob=args.cam_drop_prob, skel_drop_prob=args.skel_drop_prob, both_drop_prob=args.both_drop_prob,
    )
    # Saved files hold the trainable tensors with the ``pipe.dit.`` prefix removed: the same key layout as the
    # released checkpoints (827 tensors for 5B, 1097 per A14B expert), loadable with --ckpt_type full.
    model_logger = ModelLogger(args.output_path, remove_prefix_in_ckpt="pipe.dit.")
    launch_training_task(accelerator, dataset, model, model_logger, args=args)
