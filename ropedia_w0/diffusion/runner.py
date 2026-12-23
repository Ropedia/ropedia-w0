import torch
from tqdm import tqdm
from accelerate import Accelerator
from .training_module import DiffusionTrainingModule
from .logger import ModelLogger


def launch_training_task(
    accelerator: Accelerator,
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    learning_rate: float = 1e-5,
    weight_decay: float = 1e-2,
    num_workers: int = 1,
    save_steps: int = None,
    num_epochs: int = 1,
    args = None,
):
    if args is not None:
        learning_rate = args.learning_rate
        weight_decay = args.weight_decay
        num_workers = args.dataset_num_workers
        save_steps = args.save_steps
        num_epochs = args.num_epochs

    cond_lr = getattr(args, "cond_learning_rate", None) if args is not None else None
    if cond_lr is not None:
        # The zero-init conditioning projectors (camera_patch_embed / skeleton_patch_embed)
        # barely move at the backbone lr, so give them their own, larger lr.
        cond_keys = ("camera_patch_embed", "skeleton_patch_embed")
        cond_params, base_params, cond_names = [], [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if any(k in name for k in cond_keys):
                cond_params.append(p); cond_names.append(name)
            else:
                base_params.append(p)
        print(f"[cond-lr] {len(cond_params)} cond params @ lr={cond_lr}, "
              f"{len(base_params)} backbone params @ lr={learning_rate}")
        for n in cond_names:
            print(f"[cond-lr]   {n}")
        optimizer = torch.optim.AdamW(
            [{"params": base_params, "lr": learning_rate},
             {"params": cond_params, "lr": cond_lr}],
            lr=learning_rate, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.AdamW(model.trainable_modules(), lr=learning_rate, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer)
    # --no_shuffle: iterate the metadata csv in row order (the csv itself is
    # expected to be pre-shuffled). With the sequential sampler, N completed
    # global steps consume exactly the first N*world_size rows, so
    # --dataset_start_row can continue without repeating or skipping rows (the optimizer state is not restored).
    shuffle = not (args is not None and getattr(args, "no_shuffle", False))
    dataloader = torch.utils.data.DataLoader(dataset, shuffle=shuffle, collate_fn=lambda x: x[0], num_workers=num_workers)
    model.to(device=accelerator.device)
    model, optimizer, dataloader, scheduler = accelerator.prepare(model, optimizer, dataloader, scheduler)
    for epoch_id in range(num_epochs):
        for data in tqdm(dataloader):
            with accelerator.accumulate(model):
                if dataset.load_from_cache:
                    loss = model({}, inputs=data)
                else:
                    loss = model(data)
                accelerator.backward(loss)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                model_logger.on_step_end(accelerator, model, save_steps, loss=loss)
                # per-step loss, rank 0 only (grep TRAIN_LOSS)
                if accelerator.is_main_process:
                    print(f"TRAIN_LOSS step={model_logger.num_steps} epoch={epoch_id} loss={loss.item():.6f}", flush=True)
        if save_steps is None:
            model_logger.on_epoch_end(accelerator, model, epoch_id)
    model_logger.on_training_end(accelerator, model, save_steps)
