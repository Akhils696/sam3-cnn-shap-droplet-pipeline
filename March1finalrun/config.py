"""
Configuration file for the droplet analysis pipeline.
"""

import os
from pathlib import Path

# Dataset paths
DATASET_ROOT = Path(r"C:\Users\Akhil's-OMEN\Desktop\sam3 extraction on april 8\AkhilGanapathyDataset")
SCRIPT_DIR = Path(__file__).resolve().parent
RUN_DIR_BASE = SCRIPT_DIR / "runs"
RUN_DIR = RUN_DIR_BASE / f"run_{Path(__file__).stem}"
RESULTS_DIR = RUN_DIR / "results"
PREVIOUS_RUN_SUMMARY = RESULTS_DIR / "run_summary.json"

# Device and seeds
import torch
# Force CUDA if available, with explicit check
try:
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        DEVICE = torch.device("cuda:0")
        print(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
    else:
        DEVICE = torch.device("cpu")
        print("CUDA not available, using CPU")
except:
    DEVICE = torch.device("cpu")
    print("Error detecting CUDA, using CPU")

DEVICE = str(DEVICE)  # Convert to string for compatibility
REQUIRE_CUDA = os.getenv("MARCH1_REQUIRE_CUDA", "1").strip().lower() not in {"0", "false", "no"}
SEED = 42

# Logging
LOG_LEVEL = "INFO"
LOG_FILE = RUN_DIR / "pipeline.log"

# Candidate and geometry settings
CANDIDATE_GRID = {
    "min_area": [8, 16],
    "max_area": [2500],
    "min_circularity": [0.10, 0.25],
    "sam_score": [0.01, 0.03],
}

MAX_TUNING_IMAGES_PER_CLASS = 2
MAX_TRAIN_PATCHES_PER_CLASS = 120
MAX_TUNING_PROMPT_CANDIDATES = 4
MAX_TRAIN_PROMPT_CANDIDATES = 6
MAX_INFERENCE_PROMPT_CANDIDATES = 2
MAX_TOTAL_TRAIN_SAMPLES_PER_LABEL = 900
PATCH_SIZE = 64
SAM_PROCESSOR_CONFIDENCE = 0.01
FAST_CPU_MODE = DEVICE == "cpu"
MIN_OVERLAP_WITH_CANDIDATE = 0.18
SHAP_HIGH_CONFIDENCE_BYPASS = 0.80
MAX_SHAP_SAMPLES_PER_IMAGE = 4
MAX_SHAP_HEATMAPS_PER_IMAGE = 1 if FAST_CPU_MODE else 3
MAX_SAM_CANDIDATES_PER_IMAGE = 90
MAX_FINAL_DETECTIONS_PER_IMAGE = 35
MAX_TOTAL_SHAP_VIS = 96 if FAST_CPU_MODE else 600
MAX_SHAP_VIS_PER_CLASS = 4 if FAST_CPU_MODE else 60
DUPLICATE_IOU_THRESHOLD = 0.55
MIN_SOLIDITY = 0.72
MIN_EXTENT = 0.32
MAX_ASPECT_RATIO = 2.40
MIN_GEOM_QUALITY = 0.52
FINAL_PROB_FLOOR = 0.48 if FAST_CPU_MODE else 0.62
CNN_MIN_PRECISION_TARGET = 0.88
SAVE_REJECTED_DROPLETS = False

# Optional fast test mode
TEST_CLASS_LIMIT = int(os.getenv("MARCH1_TEST_CLASS_LIMIT", "0"))
TEST_IMAGE_LIMIT = int(os.getenv("MARCH1_TEST_IMAGE_LIMIT", "0"))

# CNN training grid
CNN_GRID = [
    {"lr": 1e-3, "weight_decay": 1e-4, "batch_size": 64, "epochs": 14},
    {"lr": 7e-4, "weight_decay": 1e-4, "batch_size": 64, "epochs": 16},
    {"lr": 5e-4, "weight_decay": 5e-5, "batch_size": 96, "epochs": 18},
]

# Physics constants (example values, to be adjusted)
GRAVITY = 9.81  # m/s^2
AIR_DENSITY = 1.225  # kg/m^3
WATER_DENSITY = 1000  # kg/m^3
SURFACE_TENSION_WATER = 0.072  # N/m
WATER_DYNAMIC_VISCOSITY = 1e-3  # Pa.s
PIXEL_TO_METER = 1e-6  # m / px
NOZZLE_RADIUS_M = 5e-4  # m
MIN_REFERENCE_VELOCITY = 5.0  # m/s
RPM_TO_VELOCITY_DIVISOR = 250.0

# Predictive model settings
PREDICTIVE_MODEL_CONFIG = {
    "input_features": [
        "pressure",
        "rpm",
        "droplet_density",
        "mean_area_px",
        "mean_circularity",
        "mean_solidity",
        "mean_extent",
        "mean_aspect_ratio",
        "mean_diameter_px",
        "Re",
        "We",
        "Oh",
        "We_c",
        "smd_prior_px",
    ],
    "targets": ["smd_pred", "spray_regime_pred"],
    "hidden_dims": [128, 64],
    "lr": 1e-3,
    "epochs": 100,
}
