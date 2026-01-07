import torch
import torch.optim as optim
from Config import CFG


def build_optimizer(cfg: CFG, model):
    """
    
    | Optimizer | stability   | convergence rate | generalization  | lr sensitiveness | 
| --------- | ----- | ----- | ---- | ------ | -- |
| SGD       | ⭐⭐⭐   | ⭐     | ⭐⭐⭐⭐ | ⭐⭐⭐⭐   | 
| SGD+Mom   | ⭐⭐⭐⭐  | ⭐⭐    | ⭐⭐⭐⭐ | ⭐⭐⭐    | 
| RMSprop   | ⭐⭐⭐⭐  | ⭐⭐⭐   | ⭐⭐⭐  | ⭐⭐     | 
| Adam      | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐  | ⭐⭐   | ⭐      | 
| AdamW     | ⭐⭐⭐⭐⭐ | ⭐⭐⭐⭐  | ⭐⭐⭐⭐ | ⭐     |

    
    """

    if cfg.optimizer == "Adam":
        return optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    
    if cfg.optimizer == "AdamW":
        return optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    
    if cfg.optimizer == "SGD":
        return optim.SGD(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    
    if cfg.optimizer == "RMSProp":
        return optim.RMSProp(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    
    raise ValueError(f"Unknown optimizer: {cfg.optimizer}")


def build_scheduler(cfg: CFG, optimizer):
    """
"none": No scheduler. The learning rate remains fixed throughout training.

"cosine": Epoch-based cosine annealing. Gradually lowers the learning rate following a smooth cosine curve.

"plateau": Reduces the learning rate based on validation loss. It drops the rate when the loss stops improving (can be unstable if validation is inconsistent).

"onecycle": OneCycleLR scheduler. Increases the learning rate in the beginning and sharply decreases it toward the end.

Note: Requires total_steps; recommended to be defined in train.py.
    """
    
    #epoch based
    if cfg.scheduler == "none":
        return None

    if cfg.scheduler == "plateau":
        return optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=cfg.plateau_patience, factor=cfg.plateau_factor
        )

    if cfg.scheduler == "cosine":
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    if cfg.scheduler == "onecycle":
        raise ValueError("onecycle requires total_steps and should be instantiated in train.py.") #step-based

    raise ValueError(f"Unknown scheduler: {cfg.scheduler}")
