from pathlib import Path

PROJECT_ROOT = Path(r"r:\TARP")
DATA_ROOT = PROJECT_ROOT / "BLADE Banana Leaf Agricultural Disease Evaluation" / "BLADE Banana Leaf Agricultural Disease Evaluation"
IMAGE_ROOT = DATA_ROOT / "Banana Leafs" / "Banana Leafs"
PROVENANCE_XLSX = DATA_ROOT / "BLADE_Dataset_Image_Provenance_and_Annotation_Metadata.xlsx"
FEATURES_XLSX = DATA_ROOT / "Metadata_banana_leaf_features.xlsx"

OUTPUT_DIR = PROJECT_ROOT / "outputs"
SPLITS_DIR = OUTPUT_DIR / "splits"
CHECKPOINTS_DIR = OUTPUT_DIR / "checkpoints"
RESULTS_DIR = OUTPUT_DIR / "results"
FIGURES_DIR = OUTPUT_DIR / "figures"
HISTORY_PATH = OUTPUT_DIR / "history.json"

ALL_CLASSES = ["Healthy", "Pestalotiopsis", "Sigatoka", "Cordana"]
DEFAULT_KNOWN_CLASSES = ["Healthy", "Pestalotiopsis", "Sigatoka"]
DEFAULT_UNKNOWN_CLASS = "Cordana"

ENV_DOMAIN_FEATURES = [
    "Brightness",
    "Mean_V",
    "Mean_H",
    "Mean_S",
    "Contrast",
    "Leaf_Area_Percentage",
]

SEED = 42
IMG_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 0  # Safe on Windows

