from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Tuple, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split

from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

from Config import CFG, get_device, get_paths, get_exp_dir
from dataset import CacaWindowDataset, build_pairs_from_dirs
from utils import set_seed, save_checkpoint, load_checkpoint, build_optimizer, build_scheduler, build_fixed_val_subset
from model import CacaPredictor

from torch.utils.data import SubsetRandomSampler
import pandas as pd
from torch.utils.data import Subset


# ----------------------------
# Dataloaders (7:3 split)
# ----------------------------

def make_video_split_datasets_from_cfg(cfg: CFG):
    """
    비디오 단위로 split
    """
    all_pairs = build_pairs_from_dirs(cfg.trainval_video_dir, cfg.trainval_label_dir)

    train_pairs, val_pairs = train_test_split(
        all_pairs,
        test_size=getattr(cfg, 'val_ratio', 0.3), 
        random_state=cfg.seed,
        shuffle=True,
    )
    # Generate global clip pool to align indices across sets
    train_ds = CacaWindowDataset(
        train_pairs,
        seq_len=cfg.seq_len, stride=cfg.stride, resize=cfg.resize,
        is_train=True,
        adversarial_noise=cfg.adversarial_noise,
        noise_std=cfg.noise_std, noise_prob=cfg.noise_prob,
    )

    val_ds = CacaWindowDataset(
        val_pairs,
        seq_len=cfg.seq_len, stride=cfg.stride, resize=cfg.resize,
        is_train=False,
        adversarial_noise=False,
    )

    return train_ds, val_ds


def build_fraction_loader(dataset, fraction, batch_size, num_workers, pin_memory, drop_last, seed, epoch):
    
    """
    Sample a random fraction of the train window pool every epoch
    
    """
    n = len(dataset)
    k = max(1, int(n * fraction))

    # Set epoch-dependent seeds to change samples every epoch
    g = torch.Generator()
    g.manual_seed(seed + epoch)

    indices = torch.randperm(n, generator=g)[:k].tolist()
    sampler = SubsetRandomSampler(indices)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=False,              # sample -> shuffle False
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
    )


def save_losses_to_csv(exp_dir: Path, epochs_hist, train_hist, val_hist):
    df = pd.DataFrame({
        "epoch": epochs_hist,
        "train_loss": train_hist,
        "val_loss": val_hist
    })
    csv_path = exp_dir / "training_losses.csv"
    df.to_csv(csv_path, index=False)
    return csv_path

# ----------------------------
# Validation
# ----------------------------
@torch.no_grad()
def run_validation_clip(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    amp: bool,
) -> float:
    """
    Fast validation: per-clip calculation

    """
    model.eval()
    total_loss = 0.0
    total_count = 0

    for frames, labels, *_ in loader:
        frames = frames.to(device, non_blocking=True)   # [B,T,3,H,W]
        labels = labels.to(device, non_blocking=True)   # [B,T]

        with torch.cuda.amp.autocast(enabled=(amp and device.type == "cuda")):
            preds = model(frames)                       # [B,T]
            loss = criterion(preds, labels)

        bsz = frames.size(0)
        total_loss += float(loss.item()) * bsz
        total_count += bsz

    return total_loss / max(1, total_count)


def build_fast_val_loader(cfg: CFG, val_ds) -> DataLoader:
    subset = build_fixed_val_subset(cfg, val_ds)
    return DataLoader(
        subset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=max(0, cfg.val_full_num_workers // 2),
        pin_memory=cfg.pin_memory,
        drop_last=False,
    )

@torch.no_grad()
def run_validation_video(
    model: nn.Module,
    loader: DataLoader,
    dataset: CacaWindowDataset,
    device: torch.device,
    amp: bool,
) -> float:
    """
        Full validation: Video-level evaluation.

        Reconstructs the full video timeline by taking the frame-wise average 
        of overlapping clip predictions.

        Process:
        - Performs video-level validation by sliding windows across the timeline.
        - Aggregates results using frame-wise averaging (sum/count) over overlapping regions.

        Returns:
            A single scalar loss representing the average over all frames across all videos.
    """
    model.eval()
    num_videos = len(dataset.pairs)

    # prepare accumulation buffers per video
    sums = [None] * num_videos
    cnts = [None] * num_videos
    labels_full = dataset.labels_cache  # list of [L] tensors on CPU

    for v in range(num_videos):
        L = int(labels_full[v].numel())
        sums[v] = torch.zeros(L, dtype=torch.float32)  # CPU
        cnts[v] = torch.zeros(L, dtype=torch.float32)  # CPU

    for frames, _labels_clip, vid_idx, start in loader:
        frames = frames.to(device, non_blocking=True)
        vid_idx_cpu = vid_idx.cpu()
        start_cpu = start.cpu()

        with torch.cuda.amp.autocast(enabled=amp):
            preds = model(frames)  # [B, T] expected

        preds_cpu = preds.detach().float().cpu()
        T = preds_cpu.size(1)

        for b in range(preds_cpu.size(0)):
            v = int(vid_idx_cpu[b].item())
            s = int(start_cpu[b].item())
            e = s + T
            sums[v][s:e] += preds_cpu[b]
            cnts[v][s:e] += 1.0

    # compute loss over full sequences
    total_se = 0.0
    total_n = 0

    for v in range(num_videos):
        mask = cnts[v] > 0
        if not torch.any(mask):
            continue
        pred_full = torch.zeros_like(sums[v])
        pred_full[mask] = sums[v][mask] / cnts[v][mask]

        gt = labels_full[v].float()
        se = (pred_full[mask] - gt[mask]) ** 2

        total_se += float(se.sum().item())
        total_n += int(mask.sum().item())

    return total_se / max(1, total_n)

# ----------------------------
# Train
# ----------------------------

def train(cfg: CFG):
    set_seed(cfg)
    device = get_device(cfg)

    paths = get_paths(cfg)
    exp_dir = get_exp_dir(cfg)
    log_dir = exp_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(log_dir=str(log_dir))

    # datasets 
    train_ds, val_ds = make_video_split_datasets_from_cfg(cfg)

    # full validation loader 
    val_loader_full = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.val_full_num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=False,
    )

    # fast val loader
    fast_val_loader = build_fast_val_loader(cfg, val_ds) if cfg.debug_validation else None

    model = CacaPredictor().to(device)
    optimizer = build_optimizer(cfg, model)
    scheduler = build_scheduler(cfg, optimizer)

    if cfg.task != "regression":
        raise ValueError(f"train.py expects regression, got cfg.task={cfg.task}")
    criterion = nn.MSELoss()

    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.amp and device.type == "cuda"))

    start_epoch, best_val_loss, train_hist, val_hist, epoch_hist = load_checkpoint(
        cfg, model, optimizer
    )

    best_epoch = None
    
    global_step = 0
    last_val_loss = None  

    print(f"✅ Device: {device} | AMP={cfg.amp and device.type=='cuda'}")
    print(f"✅ Full Val iters: {len(val_loader_full)} | val_size={len(val_ds)}")
    print(f"✅ train_fraction={cfg.train_fraction}")

    for epoch in range(start_epoch, cfg.epochs + 1):
        # ----------------------------
        # (1) Recreate train fraction loader per epoch
        # ----------------------------
        train_loader = build_fraction_loader(
            dataset=train_ds,
            fraction=cfg.train_fraction,
            batch_size=cfg.batch_size,
            num_workers=cfg.num_workers,
            pin_memory=cfg.pin_memory,
            drop_last=cfg.drop_last,
            seed=cfg.seed,
            epoch=epoch,
        )

        model.train()
        epoch_loss_sum = 0.0
        epoch_count = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.epochs}", dynamic_ncols=True)
        optimizer.zero_grad(set_to_none=True)

        for it, (frames, labels, *_) in enumerate(pbar, start=1):
            frames = frames.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.cuda.amp.autocast(enabled=(cfg.amp and device.type == "cuda")):
                preds = model(frames)
                loss = criterion(preds, labels)
                loss = loss / max(1, cfg.accum_steps)

            scaler.scale(loss).backward()

            if it % cfg.accum_steps == 0:
                if cfg.max_grad_norm is not None and cfg.max_grad_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)

                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            bsz = frames.size(0)
            raw_loss = loss.item() * max(1, cfg.accum_steps)
            epoch_loss_sum += raw_loss * bsz
            epoch_count += bsz

            global_step += 1
            if global_step % cfg.log_every == 0:
                lr = optimizer.param_groups[0]["lr"]
                writer.add_scalar("train/loss", raw_loss, global_step)
                writer.add_scalar("train/lr", lr, global_step)

            pbar.set_postfix(loss=f"{raw_loss:.6f}")

        train_epoch_loss = epoch_loss_sum / max(1, epoch_count)

        # ----------------------------
        # (2) validation: fast or full
        # ----------------------------
        should_validate = (epoch % cfg.validate_every == 0) or (epoch == cfg.epochs)
        should_full_validate = (epoch % cfg.full_validate_every == 0) or (epoch == cfg.epochs)

        val_loss = None
        val_tag = None

        if should_validate:
            if should_full_validate:
                # full val
                val_loss = run_validation_video(model, val_loader_full, val_ds, device, cfg.amp)
                val_tag = "full"
                writer.add_scalar("val/full_loss", val_loss, epoch)
                print(f"🧪 Full Val | epoch={epoch} | loss={val_loss:.6f}")

                # Best model is updated only during full validation
                if val_loss < best_val_loss:
                    best_val_loss = float(val_loss)
                    best_epoch = epoch
                    torch.save(model.state_dict(), paths["best_model"])
                    print(f"🏆 Best(updated@FULL)!" f"epoch = {best_epoch}, val_loss={best_val_loss:.6f} -> {paths['best_model'].name}")

                    # (Optional) Save epoch checkpoints only during full validation
                from utils.checkpoint import save_epoch_checkpoint
                save_epoch_checkpoint(
                    cfg=cfg, model=model, optimizer=optimizer, epoch=epoch,
                    best_val_loss=best_val_loss,
                    train_losses_history=train_hist,
                    val_losses_history=val_hist,
                    epochs_history=epoch_hist,
                )

            else:
                # ✅ fast val
                if fast_val_loader is not None:
                    val_loss = run_validation_clip(model, fast_val_loader, device, criterion, cfg.amp)
                    writer.add_scalar("val/fast_loss", val_loss, epoch)
                    print(f"🧪 Fast Val(FIXED) | epoch={epoch} | loss={val_loss:.6f} (no best save)")

            # scheduler
            if scheduler is not None:
                if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                    if val_loss is not None:
                        scheduler.step(val_loss)
                else:
                    scheduler.step()

            last_val_loss = float(val_loss)

            # Record history only on validation
            train_hist.append(float(train_epoch_loss))
            val_hist.append(float(val_loss))
            epoch_hist.append(int(epoch))

        else:
            # epoch without validation 
            if scheduler is not None and not isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step()

        # ----------------------------
        # (3) checkpoint saving (latest)
        # ----------------------------
        if (epoch % cfg.save_every == 0) or (epoch == start_epoch) or (epoch == cfg.epochs):
            save_checkpoint(
                cfg=cfg,
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                best_val_loss=best_val_loss,
                train_losses_history=train_hist,
                val_losses_history=val_hist,
                epochs_history=epoch_hist,
            )

        # ----------------------------
        # (4) CSV saving
        # ----------------------------
        if (epoch % cfg.csv_save_every == 0) and len(epoch_hist) > 0:
            csv_path = save_losses_to_csv(exp_dir, epoch_hist, train_hist, val_hist)
            print(f"📊 CSV updated: {csv_path.name} (rows={len(epoch_hist)})")

        writer.add_scalar("train/epoch_loss", train_epoch_loss, epoch)
        print(f"📌 Epoch {epoch} done | train_loss={train_epoch_loss:.6f}")

    writer.close()
    print("✅ Training finished.")
    if best_epoch is not None:
        print(
            f"🏁 Best model was achieved at epoch {best_epoch} "
            f"(val_loss={best_val_loss:.6f})"
        )
    else:
        print("⚠️ Best model was never updated.")

if __name__ == "__main__":
    cfg = CFG()
    train(cfg)

#tensorboard --logdir /home/yejin/nas01/yejin/poop_detection/code_yejin/Models/TCN/logs
