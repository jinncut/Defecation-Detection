# config.py (or train.py 상단에 그대로)
from dataclasses import dataclass
from pathlib import Path
import torch

@dataclass
class CFG:
    # -----------------
    # Paths
    # -----------------
    trainval_video_dir: str = "/home/yejin/nas01/yejin/poop_detection/data/trainval/videos_resized"
    trainval_label_dir: str = "/home/yejin/nas01/yejin/poop_detection/data/trainval/videos_resized_label"

    test_video_dir: str = "/home/yejin/nas01/yejin/poop_detection/data/test/Non_training_videos_resized"
    test_label_dir: str = "/home/yejin/nas01/yejin/poop_detection/data/test/Labels"  

    out_dir = "/home/yejin/nas01/yejin/poop_detection/code_yejin/Models"
    exp_name: str = "TCN"
    resume_path: str | None = None            # 예: "outputs/exp001/checkpoints/last.pth"

    # -----------------
    # Repro / Device
    # -----------------
    seed: int = 42
    device:  str = "auto"                      # "auto" | "cuda" | "cpu"
    amp: bool = False                         # FP32 + FP 16 (single precision + half precision) (Recommended for CUDA only) 

    #학습이 안정되면 True/False
    deterministic: bool = False   
    benchmark: bool = True       
    
    # -----------------
    # Data (Window)
    # -----------------
    seq_len: int = 32
    stride: int = 28                          
    resize: tuple[int, int] = (224, 224)

    # -----------------
    # DataLoader
    # -----------------
    batch_size: int = 16
    num_workers: int =  4                   
    val_full_num_workers: int = 2
    pin_memory: bool = True                  
    drop_last: bool = False    

    val_ratio: float = 0.3

    # -----------------
    # Aug / Noise (train only)
    # -----------------
    adversarial_noise: bool = True
    noise_std: float = 0.01
    noise_prob: float = 0.3

    # -----------------
    # Optimization
    # -----------------
    optimizer: str = "Adam"
    epochs: int = 10000                   
    lr: float = 5e-5
    weight_decay: float = 0.0              

    accum_steps: int = 1                     
    max_grad_norm: float = None     

    # -----------------
    # Scheduler
    # -----------------
    """
    1) None:learning rate 고정
    2) Cosine: epoch이 지날수록 lr을 부드럽게 감소
    3) one cycle: lr을 먼저 크게 올렸다가, 이후 급격히 낮춤
    4) plateau: 검증 성능이 멈췄을 때만 lr 감소

    """
    scheduler: str = "plateau"                
    plateau_patience: int = 10
    plateau_factor: float = 0.5


    # =========================
    # Long training strategy 
    # =========================

    train_fraction: float = 0.002
    val_fraction: float = 0.01

    validate_every: int = 50 
    full_validate_every: int = 100

    save_every: int = 100
    csv_save_every: int = 50
    debug_validation: bool = True

    # -----------------
    # Logging / Saving
    # -----------------
    log_every: int = 50
    save_best_only: bool = False              

    # =========================
    # Task / Metric (train/test 공용)
    # =========================
    task: str = "regression" 

# =========================
# Helpers
# =========================

def get_device(cfg: CFG) -> torch.device:
    if cfg.device == "cuda":
        return torch.device("cuda")
    if cfg.device == "cpu":
        return torch.device("cpu")
    # auto
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_exp_dir(cfg: CFG) -> Path:
    exp_dir = Path(cfg.out_dir) / cfg.exp_name
    (exp_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    (exp_dir / "logs").mkdir(parents=True, exist_ok=True)
    return exp_dir

def get_paths(cfg: CFG) -> dict[str, Path]:
    """
    ✅ Maintain existing train.py naming conventions:
# - Best model: best_model_{epochs}_epochs.pt
# - Latest state: latest_checkpoint.pt
# - Validation checkpoints: checkpoint_{step/epoch}.pt
    """
    exp_dir = get_exp_dir(cfg)
    save_dir = exp_dir 

    return {
        "exp_dir": exp_dir,
        "save_dir": save_dir,
        "best_model": save_dir / "best_model_10000_epochs.pt",
        "latest_ckpt": save_dir / "latest_checkpoint.pt",
        "ckpt_dir": save_dir,  
        "loss_csv": save_dir / "training_losses.csv",
    }