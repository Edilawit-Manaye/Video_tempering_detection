"""Configuration for video tampering detection pipeline."""
import os

# Paths (project root = parent of 'src')
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_ROOT = os.path.join(PROJECT_ROOT, "data")
RAW_DIR = os.path.join(DATA_ROOT, "raw")
REAL_DIR = os.path.join(RAW_DIR, "real")
FAKE_DIR = os.path.join(RAW_DIR, "fake")
PROCESSED_DIR = os.path.join(DATA_ROOT, "processed")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "outputs")
CKPT_DIR = os.path.join(OUTPUT_DIR, "ckpts")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")

# Preprocessing
FRAMES_PER_VIDEO = 10
IMG_SIZE = 224
NORMALIZE_TO_01 = True  # scale pixels [0,255] -> [0,1]

# Split
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SEED = 42

# Training (2 = less heat on laptop/MX450; 4 if cooling is good)
BATCH_SIZE = 2
EPOCHS = 80
# Fine-tuning pretrained ResNet: head learns faster than backbone
LEARNING_RATE = 2e-4
BACKBONE_LR_MULT = 0.1  # backbone LR = LEARNING_RATE * this
DROPOUT = 0.3
EARLY_STOPPING_PATIENCE = 22  # allow more time to improve after plateau
# Reduce LR when val loss stalls
SCHEDULER_PATIENCE = 5
SCHEDULER_FACTOR = 0.5
SCHEDULER_MIN_LR = 1e-7

# Labels
LABEL_REAL = 0
LABEL_FAKE = 1
NUM_CLASSES = 2
