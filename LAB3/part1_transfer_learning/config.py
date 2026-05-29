from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data" / "splits" / "flower-splits"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"

CHECKPOINT_DIR = BASE_DIR / "checkpoints"
PLOTS_DIR = BASE_DIR / "outputs" / "plots"
METRICS_DIR = BASE_DIR / "outputs" / "metrics"

NUM_CLASSES = 5

IMAGE_SIZE = 224
NORMALIZE_MEAN = [0.485, 0.456, 0.406]
NORMALIZE_STD = [0.229, 0.224, 0.225]

BATCH_SIZE = 16
NUM_EPOCHS = 30
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4

SEED = 42
NUM_WORKERS = 2
DEVICE = "cuda"

EXPERIMENTS = [
{
    "name": "efficientnet_b0_feature_extraction_without_augmentation",
    "model": "efficientnet_b0",
    "augmentation": False,
    "fine_tune": False,
    "learning_rate": 1e-3,
    "batch_size": 32,
    "num_epochs": 30,
    "weight_decay": 1e-4,
},

{
    "name": "efficientnet_b0_feature_extraction_with_augmentation",
    "model": "efficientnet_b0",
    "augmentation": True,
    "fine_tune": False,
    "learning_rate": 1e-3,
    "batch_size": 32,
    "num_epochs": 30,
    "weight_decay": 1e-4,
},
]
