# src/main_utils/helper_utils/set_seed.py


import torch
import numpy as np
import random

def set_seed(config):
    """
    Set random seeds across various libraries for reproducible experiments.

    Args:
        config (Any): Configuration object with attribute `training.seed` (seed number)
        and attribute `misc.deterministic` (bool: whether adhere to deterministic training at the cost of speed).
    """
    # 1) PyTorch CPU seed
    seed = config.training.seed
    deterministic = config.misc.deterministic

    torch.manual_seed(seed)
    
    # 2) PyTorch CUDA seeds (for single- and multi-GPU)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # 3) NumPy seed
    np.random.seed(seed)
    
    # 4) Python built-in random module seed
    random.seed(seed)
    
    # 5) Configure CuDNN for reproducibility:
    #    - deterministic: forces cuDNN to use only deterministic convolution algorithms
    #    - benchmark=False: disables the auto-tuner that selects best algorithm at runtime
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


