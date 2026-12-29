"""Settings shared by every phase."""
from pathlib import Path

DATA_DIR = Path("data")          # must contain Training/ and Testing/
OUT_DIR = Path("outputs")
MODEL_PATH = OUT_DIR / "best_model.pt"
CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]

IMG_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 2
VAL_FRACTION = 0.15
HEAD_EPOCHS = 3                  # classifier only, backbone frozen
FINETUNE_EPOCHS = 12             # whole network
PATIENCE = 4
PRETRAINED = True
SEED = 42

OUT_DIR.mkdir(exist_ok=True)
