# src/utils/seed.py
import random, os
import numpy as np

def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
    except ImportError:
        pass
    try:
        import cv2
        # cv2 doesn't have a seed, but RNG-based ops use numpy
        pass
    except ImportError:
        pass