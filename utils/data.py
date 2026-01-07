import torch
from torch.utils.data import Subset
from Config import CFG


def build_fixed_val_subset(cfg: CFG, val_dataset):
    
    """
    Build a fixed (deterministic) validation subset based on the config.

    This is used when the full validation set is too large to evaluate
    at every epoch.

    Without a fixed subset, fast validation would sample different
    validation data at each epoch, making validation metrics unstable
    and unfair to compare across epochs.

    By fixing the random seed, the same validation subset is used
    throughout training, enabling fair and consistent comparison
    of model performance over time.

    Args:
        cfg.val_fraction (float): Fraction of the validation dataset to use.
        cfg.seed (int): Random seed for deterministic subset sampling.
        val_dataset (Dataset): Full validation dataset.

    Returns:
        Subset: A fixed validation subset.
    """

    n = len(val_dataset)
    k = max(1, int(n * cfg.val_fraction))

    g = torch.Generator()
    g.manual_seed(cfg.seed)

    indices = torch.randperm(n, generator=g)[:k].tolist() #permutation
    return Subset(val_dataset, indices)
