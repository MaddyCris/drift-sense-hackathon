"""
Central configuration for the Drift-Sense Siamese correlation network.
"""
from pathlib import Path
import torch

# ── Paths ──────────────────────────────────────────────────────────────
ALGO_DIR     = Path(__file__).resolve().parent
PROJECT_ROOT = ALGO_DIR.parent

# Default dataset location (used by train.py)
DATA_DIR = PROJECT_ROOT / "dataset_generation" / "bishal_roy_dram_dataset" / "dataset"
REFERENCE_DIR = DATA_DIR / "reference"
SEARCH_DIR    = DATA_DIR / "search"
LABELS_CSV    = DATA_DIR / "labels" / "labels.csv"

# Checkpoints
CHECKPOINT_DIR = ALGO_DIR / "outputs" / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# ── Image parameters ───────────────────────────────────────────────────
SEARCH_SIZE         = 1000
REFERENCE_DOWNSCALE = 100
IN_CHANNELS         = 1

# ── Heatmap ────────────────────────────────────────────────────────────
HEATMAP_SIZE       = 1000
GAUSSIAN_SIGMA     = 12.0
GAUSSIAN_AMPLITUDE = 1.0

# ── Model ──────────────────────────────────────────────────────────────
FEATURE_CHANNELS = [32, 64, 128]

# ── Training ───────────────────────────────────────────────────────────
BATCH_SIZE      = 2
LEARNING_RATE   = 1e-3
NUM_EPOCHS      = 100
WEIGHT_DECAY    = 1e-5
VAL_SPLIT       = 0.2
NUM_WORKERS     = 0

# ── Loss ───────────────────────────────────────────────────────────────
LOSS_ALPHA       = 100.0

# ── Post-processing ────────────────────────────────────────────────────
SCORE_TOLERANCE  = 0.05
TOP_K_PEAKS      = 10
MIN_PEAK_DISTANCE = 15
CENTER           = (SEARCH_SIZE // 2, SEARCH_SIZE // 2)

# ── Device ─────────────────────────────────────────────────────────────
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"