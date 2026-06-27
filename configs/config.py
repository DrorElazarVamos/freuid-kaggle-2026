# configs/base_config.py
from pathlib import Path

class Config:
    ROOT        = Path(__file__).parent.parent
    DATA_DIR    = ROOT / "data/processed"
    RAW_DIR     = ROOT / "data/raw"
    MODEL_DIR   = ROOT / "models"
    SUB_DIR     = ROOT / "submissions"
    LOG_DIR     = ROOT / "logs"

    SEED        = 42
    N_FOLDS     = 5
    IMG_SIZE    = 224          # change per competition
    BATCH_SIZE  = 32
    EPOCHS      = 30
    LR          = 1e-4
    EARLY_STOP  = 5

    CV_STRATEGY = "stratified"  # or "group", "time"
    METRIC      = "auc"