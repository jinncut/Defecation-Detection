# utils/seed.py
import random
import numpy as np
import torch
from Config import CFG

#python, numpy, PyTorch seeding

def set_seed(cfg: CFG):
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)

    # Reproducibility Options
    torch.backends.cudnn.deterministic = cfg.deterministic
    torch.backends.cudnn.benchmark = cfg.benchmark

    print(
        f"🔁 Seed set to {cfg.seed} | "
        f"deterministic={cfg.deterministic}, "
        f"benchmark={cfg.benchmark}"
    )
