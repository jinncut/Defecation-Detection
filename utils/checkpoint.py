from pathlib import Path
import torch
from Config import CFG, get_paths

#last_checkpoint.pt -> every 100 epoch 
def save_checkpoint(
    cfg: CFG,
    model,
    optimizer,
    epoch: int,
    best_val_loss: float,
    train_losses_history: list[float],
    val_losses_history: list[float],
    epochs_history: list[int],
):
    paths = get_paths(cfg)
    ckpt_path = paths["latest_ckpt"]

    ckpt = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_loss": best_val_loss,
        "train_losses_history": train_losses_history,
        "val_losses_history": val_losses_history,
        "epochs_history": epochs_history,
        "cfg": cfg.__dict__,
    }

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, ckpt_path)
    print(f"💾 checkpoint saved: {ckpt_path}")

#every epoch: train log
def save_epoch_checkpoint(
    cfg: CFG,
    model,
    optimizer,
    epoch: int,
    best_val_loss: float,
    train_losses_history: list[float],
    val_losses_history: list[float],
    epochs_history: list[int],
):
    """
    Save backup checkpoints for each epoch
    ex: checkpoint_0100.pt
    """
    paths = get_paths(cfg)
    ckpt_dir = paths["ckpt_dir"]
    ckpt_path = ckpt_dir / f"checkpoint_{epoch:04d}.pt"

    ckpt = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_loss": best_val_loss,
        "train_losses_history": train_losses_history,
        "val_losses_history": val_losses_history,
        "epochs_history": epochs_history,
        "cfg": cfg.__dict__,
    }

    torch.save(ckpt, ckpt_path)
    print(f"📦 epoch checkpoint saved: {ckpt_path.name}")

#retrain
def load_checkpoint(cfg: CFG, model, optimizer):
    """
    Load checkpoint
    Priority
      1) cfg.resume_path (if specified)
      2) latest_checkpoint.pt based on the current config

    Returns:
        start_epoch, best_val_loss, train_hist, val_hist, epoch_hist
    """
    paths = get_paths(cfg)

    if cfg.resume_path is not None:
        ckpt_path = Path(cfg.resume_path)
    else:
        ckpt_path = paths["latest_ckpt"]

    if not ckpt_path.exists():
        print("📂 No checkpoint found. Training from scratch.")
        return 1, float("inf"), [], [], []

    ckpt = torch.load(ckpt_path, map_location="cpu")

    model.load_state_dict(ckpt["model_state_dict"])
    optimizer.load_state_dict(ckpt["optimizer_state_dict"])

    start_epoch = int(ckpt["epoch"]) + 1
    best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
    train_hist = ckpt.get("train_losses_history", [])
    val_hist = ckpt.get("val_losses_history", [])
    epoch_hist = ckpt.get("epochs_history", [])

    print(f"📂 checkpoint loaded: {ckpt_path}")
    print(f"▶ resume from epoch {start_epoch}")

    return start_epoch, best_val_loss, train_hist, val_hist, epoch_hist