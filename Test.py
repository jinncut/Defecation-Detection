from __future__ import annotations 

import json
from pathlib import Path
from typing import Dict, List, Tuple, Any, Union, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from Config import CFG, get_device, get_paths, get_exp_dir
from dataset import CacaWindowDataset, build_pairs_from_dirs  
from model import CacaPredictor


# ----------------------------
# Frame-level metrics
# ----------------------------
def frame_count_accuracy(
    gt: np.ndarray,
    pred: np.ndarray,
    clip_max: int = 4,
) -> Tuple[float, int, int, int, int, int]:
    """
        Count-level frame accuracy for integer counts (0..clip_max).
        Assumption: GT > clip_max frames are already filtered out in evaluate_event_level().
    """
    if gt.size == 0:
        return (float("nan"), 0, 0, 0, 0, 0)

    gt_i = np.clip(np.rint(gt).astype(np.int32), 0, clip_max)
    pr_i = np.clip(np.rint(pred).astype(np.int32), 0, clip_max)

    is_zero = (gt_i == 0)
    is_nonzero = (gt_i > 0)

    correct_zero = int(((pr_i == 0) & is_zero).sum())
    correct_nonzero = int(((pr_i == gt_i) & is_nonzero).sum())

    correct_total = correct_zero + correct_nonzero
    over = int((pr_i > gt_i).sum())
    under = int((pr_i < gt_i).sum())

    acc = correct_total / max(1, gt_i.size)

    return (
        float(acc),
        correct_total,
        correct_zero,
        correct_nonzero,
        over,
        under,
    )

# ----------------------------
# MSE metrics (per-frame)
# ----------------------------

def mean_sd_from_abs_sums(abs_sum: float, abs2_sum: float, n: int) -> Tuple[float, float]: #overall micro-level
    if n <= 0:
        return float("nan"), float("nan")
    mean = abs_sum / n
    ex2 = abs2_sum / n
    var = max(0.0, ex2 - mean * mean)
    return float(mean), float(np.sqrt(var))


# ----------------------------
# Model loading
# ----------------------------
def pick_model_path(cfg: CFG) -> Path:
    paths = get_paths(cfg)  # State dictionary for model checkpoints 

    if paths["best_model"].exists():
        return paths["best_model"]

    raise FileNotFoundError("best_model not found.")

# Load best_model state_dict into the model instance for evaluation
def load_model_for_test(cfg: CFG, device: torch.device) -> Tuple[nn.Module, Path]:
    model = CacaPredictor().to(device)
    model_path = pick_model_path(cfg)

    obj = torch.load(model_path, map_location="cpu") #ckpt file load  
    if isinstance(obj, dict) and "model_state_dict" in obj:
        state_dict = obj["model_state_dict"]
    elif isinstance(obj, dict):
        state_dict = obj
    else:
        raise ValueError(f"Unsupported checkpoint format: {type(obj)}")

    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, model_path


# ----------------------------
# Test loader
# ----------------------------
def make_test_dataset_and_loader(cfg: CFG):
    test_pairs = build_pairs_from_dirs(cfg.test_video_dir, cfg.test_label_dir)

    test_ds = CacaWindowDataset(
        test_pairs,
        seq_len=cfg.seq_len,
        stride=cfg.stride,
        resize=cfg.resize,
        is_train=False,
        adversarial_noise=False,
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.val_full_num_workers,
        pin_memory=cfg.pin_memory,
        drop_last=False,
    )
    return test_ds, test_loader


# ----------------------------
# Evaluation
# ----------------------------
@torch.no_grad()
def evaluate_event_level(
    cfg,
    model: nn.Module,
    test_ds,
    loader: DataLoader,
    device: torch.device,
):
    # --- per-video GT ---
    n_videos = len(test_ds.pairs)
    gt_full = [
        test_ds.labels_cache[i].detach().cpu().numpy().astype(np.float32)
        for i in range(n_videos)
    ]

    # --- stitching buffers ---
    pred_sum = [np.zeros_like(gt_full[i], dtype=np.float32) for i in range(n_videos)]
    pred_cnt = [np.zeros_like(gt_full[i], dtype=np.int32) for i in range(n_videos)]

    pbar = tqdm(loader, desc="Testing (stitching)", dynamic_ncols=True)
    for frames, labels, vid_idx, start in pbar:
        frames = frames.to(device, non_blocking=True)
        vid_idx = vid_idx.detach().cpu().numpy().astype(np.int64)
        start = start.detach().cpu().numpy().astype(np.int64)

        with torch.cuda.amp.autocast(enabled=(getattr(cfg, "amp", False) and device.type == "cuda")):
            preds = model(frames)  # [B, T]

        preds_np = preds.detach().float().cpu().numpy()
        B, T = preds_np.shape

        for b in range(B):
            v = int(vid_idx[b])
            s = int(start[b])
            e = min(s + T, pred_sum[v].shape[0])
            tt = e - s
            if tt <= 0:
                continue
            pred_sum[v][s:e] += preds_np[b, :tt]
            pred_cnt[v][s:e] += 1

    # --- finalize timelines (average overlap) ---
    pred_full: List[np.ndarray] = []
    valid_mask: List[np.ndarray] = []
    for v in range(n_videos):
        cnt = pred_cnt[v]
        mask = (cnt > 0)
        out = np.zeros_like(pred_sum[v], dtype=np.float32)
        out[mask] = pred_sum[v][mask] / cnt[mask].astype(np.float32)
        pred_full.append(out)
        valid_mask.append(mask)

    use_valid_only = True
    clip_max = int(getattr(cfg, "clip_max", 4))

    # =========================================================
    # (1) frame-level confusion totals (overall)
    # =========================================================
    total_correct = 0
    total_correct_zero = 0
    total_correct_nonzero = 0
    total_over = 0
    total_under = 0

    total_frames = 0
    total_zero_frames = 0
    total_nonzero_frames = 0

    # =========================================================
    # (2) overall MAE + SD (micro over ALL frames)
    # =========================================================
    abs_sum_all = 0.0
    abs2_sum_all = 0.0
    n_all = 0

    # =========================================================
    # (3) GT 0..clip_max MAE + SD (micro)
    # =========================================================
    abs_sum_by_k =  {k: 0.0 for k in range(clip_max + 1)}
    abs2_sum_by_k = {k: 0.0 for k in range(clip_max + 1)}
    n_by_k = {k: 0 for k in range(clip_max + 1)}

    # =========================================================
    # (4) per-video results
    # =========================================================
    per_video: List[Dict[str, Any]] = []

    for v in range(n_videos):
        gt = gt_full[v]
        pr = pred_full[v]

        if use_valid_only:
            m = valid_mask[v]
            gt_eval = gt[m]
            pr_eval = pr[m]
        else:
            gt_eval = gt
            pr_eval = pr

        video_id = Path(test_ds.pairs[v][0]).stem

        if gt_eval.size == 0:
            per_video.append(
                {
                    "video_id": video_id,
                    "n_frames": 0,
                    "used_valid_only": bool(use_valid_only),
                    "count_accuracy": float("nan"),
                    "n_correct": 0,
                    "n_correct_zero": 0,
                    "n_correct_nonzero": 0,
                    "n_over": 0,
                    "n_under": 0,
                    "mae": float("nan"),
                    "sd_abs": float("nan"),
                }
            )
            continue

        gt_f = gt_eval.astype(np.float32)
        pr_f = pr_eval.astype(np.float32)

        # =====================================================
        # ✅ GT > clip_max frame exclusion for evaluation
        # =====================================================
        gt_round = np.rint(gt_f).astype(np.int32)
        valid_gt = (gt_round <= clip_max)

        gt_f = gt_f[valid_gt]
        pr_f = pr_f[valid_gt]

        if gt_f.size == 0:
            per_video.append(
                {
                    "video_id": video_id,
                    "n_frames": 0,
                    "used_valid_only": bool(use_valid_only),
                    "count_accuracy": float("nan"),
                    "n_correct": 0,
                    "n_correct_zero": 0,
                    "n_correct_nonzero": 0,
                    "n_over": 0,
                    "n_under": 0,
                    "mae": float("nan"),
                    "sd_abs": float("nan"),
                }
            )
            continue

        # --- per-video abs error (filtered frames only) ---
        abs_err_v = np.abs(pr_f - gt_f)
        mae_v = float(np.mean(abs_err_v))
        sd_abs_v = float(np.std(abs_err_v, ddof=0))
        n_v_frames = int(abs_err_v.shape[0])

        # (1) per-video confusion + accumulate
        acc_c, n_corr, n_corr_zero, n_corr_nonzero, n_ov, n_un = frame_count_accuracy(
            gt=gt_f, pred=pr_f, clip_max=clip_max
        )

        total_correct += n_corr
        total_correct_zero += n_corr_zero
        total_correct_nonzero += n_corr_nonzero
        total_over += n_ov
        total_under += n_un

        total_frames += n_v_frames
        total_zero_frames += int((gt_f == 0).sum())
        total_nonzero_frames += int((gt_f > 0).sum())

        # (2) overall micro MAE+SD sums
        abs_sum_all += float(np.sum(abs_err_v))
        abs2_sum_all += float(np.sum(abs_err_v ** 2))
        n_all += n_v_frames

        # (3) by GT 0..clip_max micro sums
        gt_i = np.rint(gt_f).astype(np.int32)  # already <= clip_max
        for k in range(clip_max + 1):
            mk = (gt_i == k)
            nk = int(mk.sum())
            if nk <= 0:
                continue
            x = abs_err_v[mk]
            abs_sum_by_k[k] += float(np.sum(x))
            abs2_sum_by_k[k] += float(np.sum(x ** 2))
            n_by_k[k] += nk

        # (4) per-video row
        per_video.append(
            {
                "video_id": video_id,
                "n_frames": int(n_v_frames),
                "used_valid_only": bool(use_valid_only),
                "count_accuracy": float(acc_c),
                "n_correct": int(n_corr),
                "n_correct_zero": int(n_corr_zero),
                "n_correct_nonzero": int(n_corr_nonzero),
                "n_over": int(n_ov),
                "n_under": int(n_un),
                "mae": float(mae_v),
                "sd_abs": float(sd_abs_v),
            }
        )

    overall_count_acc = float(total_correct / max(1, n_all))
    overall_mae_micro, overall_sd_abs_micro = mean_sd_from_abs_sums(abs_sum_all, abs2_sum_all, n_all)

    overall_mae_by_k: Dict[int, float] = {}
    overall_sd_by_k: Dict[int, float] = {}
    for k in range(clip_max + 1):
        m, s = mean_sd_from_abs_sums(abs_sum_by_k[k], abs2_sum_by_k[k], n_by_k[k])
        overall_mae_by_k[k] = float(m)
        overall_sd_by_k[k] = float(s)

    summary = {
        "n_videos": int(n_videos),
        "total_frames": int(total_frames),
        "used_valid_only": bool(use_valid_only),

        "overall_count_accuracy": float(overall_count_acc),
        "total_correct": int(total_correct),
        "total_correct_zero": int(total_correct_zero),
        "total_correct_nonzero": int(total_correct_nonzero),
        "total_over": int(total_over),
        "total_under": int(total_under),

        "total_zero_frames": int(total_zero_frames),
        "total_nonzero_frames": int(total_nonzero_frames),

        "overall_mae": float(overall_mae_micro),
        "overall_sd_abs": float(overall_sd_abs_micro),

        "overall_mae_by_gt_0to4": {str(k): float(overall_mae_by_k[k]) for k in range(clip_max + 1)},
        "overall_sd_abs_by_gt_0to4": {str(k): float(overall_sd_by_k[k]) for k in range(clip_max + 1)},
        "frame_counts_by_gt_0to4": {str(k): int(n_by_k[k]) for k in range(clip_max + 1)},
    }

    raw = {
        "gt_full": gt_full,
        "pred_full": pred_full,
        "valid_mask": valid_mask,
    }

    return summary, per_video, raw

# ----------------------------
# Saving utilities
# ----------------------------
def _flatten_summary(summary: Dict[str, Any]) -> Dict[str, Any]:
    """
        Flatten nested dictionaries inside the summary into 1D columns for CSV export.
        e.g., summary['overall_mae_by_gt_0to4']['0'] -> summary['overall_mae_by_gt_0to4_0']
        flattened_summary = flatten_dict(summary_dict)
            """
    flat: Dict[str, Any] = {}
    for k, v in summary.items():
        if isinstance(v, dict):
            for kk, vv in v.items():
                flat[f"{k}_{kk}"] = vv
        else:
            flat[k] = v
    return flat


def save_eval_outputs(
    out_dir: Union[str, Path],
    summary: Dict[str, Any],
    per_video: List[Dict[str, Any]],
    raw: Optional[Dict[str, Any]] = None,
    prefix: str = "test",
    save_raw_npz: bool = False,
) -> Dict[str, Path]:
    """
    Save Evaluation Results:
    {prefix}_summary.csv: Summary metrics in a single-row format.

    {prefix}_per_video.csv: Detailed metrics for each video (multi-row).

    {prefix}_summary.json: Optional JSON version of the summary metrics.

    {prefix}_raw.npz: Optional raw data storage (GT, predictions, and masks). Note: Large file size.

    Returns:
        A dictionary containing the file paths of the saved results.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # summary CSV (1 row)
    summary_csv = out_dir / f"{prefix}_summary.csv"
    flat = _flatten_summary(summary)
    try:
        import pandas as pd  # Optional, but recommended for a better user experience
        pd.DataFrame([flat]).to_csv(summary_csv, index=False)
    except Exception:
        
        import csv
        with summary_csv.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(flat.keys()))
            w.writeheader()
            w.writerow(flat)

    # summary JSON
    summary_json = out_dir / f"{prefix}_summary.json"
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # per-video CSV
    per_video_csv = out_dir / f"{prefix}_per_video.csv"
    try:
        import pandas as pd
        pd.DataFrame(per_video).to_csv(per_video_csv, index=False)
    except Exception:
        import csv
        if len(per_video) == 0:
            # Create an empty file without a header
            per_video_csv.write_text("", encoding="utf-8")
        else:
            fieldnames = list(per_video[0].keys())
            with per_video_csv.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                for row in per_video:
                    w.writerow(row)

    # raw NPZ (optional)
    raw_npz = out_dir / f"{prefix}_raw.npz"
    if save_raw_npz and (raw is not None):
        # Use dtype=object for storing variable-length sequences
        gt_obj = np.array(raw["gt_full"], dtype=object)
        pred_obj = np.array(raw["pred_full"], dtype=object)
        mask_obj = np.array(raw["valid_mask"], dtype=object)
        np.savez_compressed(raw_npz, gt_full=gt_obj, pred_full=pred_obj, valid_mask=mask_obj)

    paths = {
        "summary_csv": summary_csv,
        "summary_json": summary_json,
        "per_video_csv": per_video_csv,
    }
    if save_raw_npz and (raw is not None):
        paths["raw_npz"] = raw_npz

    return paths


# ----------------------------
# Main (example)
# ----------------------------
def run_test_and_save(cfg: CFG, save_raw_npz: bool = True) -> Dict[str, Path]:
    device = get_device(cfg)

    test_ds, test_loader = make_test_dataset_and_loader(cfg)
    model, model_path = load_model_for_test(cfg, device)

    summary, per_video, raw = evaluate_event_level(cfg, model, test_ds, test_loader, device)

    exp_dir = Path(get_exp_dir(cfg))
    out_dir = exp_dir / "eval_outputs"
    prefix = "test"

    saved = save_eval_outputs(
        out_dir=out_dir,
        summary=summary,
        per_video=per_video,
        raw=raw,
        prefix=prefix,
        save_raw_npz=save_raw_npz,
    )

    # Log model metadata for reproducibility
    meta = {
        "model_path": str(model_path),
        "out_dir": str(out_dir),
    }
    meta_path = out_dir / f"{prefix}_meta.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    saved["meta_json"] = meta_path

    return saved


if __name__ == "__main__":
    cfg = CFG()
    paths = run_test_and_save(cfg, save_raw_npz=True)
    print("Saved files:")
    for k, v in paths.items():
        print(f"  {k}: {v}")

"""
    
*summary columns

n_videos
total_frames
used_valid_only

overall_count_accuracy
total_correct
total_correct_zero
total_correct_nonzero
total_over
total_under

overall_mae
overall_sd_abs

overall_mae_by_gt_0to4_0
overall_mae_by_gt_0to4_1
overall_mae_by_gt_0to4_2
overall_mae_by_gt_0to4_3
overall_mae_by_gt_0to4_4

overall_sd_abs_by_gt_0to4_0
overall_sd_abs_by_gt_0to4_1
overall_sd_abs_by_gt_0to4_2
overall_sd_abs_by_gt_0to4_3
overall_sd_abs_by_gt_0to4_4

frame_counts_by_gt_0to4_0
frame_counts_by_gt_0to4_1
frame_counts_by_gt_0to4_2
frame_counts_by_gt_0to4_3
frame_counts_by_gt_0to4_4


 """