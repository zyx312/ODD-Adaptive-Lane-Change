"""
Configuration for highD vs AD4CHE lane change comparison analysis.
"""
import os

# ============================================================
# Dataset Paths
# ============================================================
HIGHD_DATA_DIR = os.path.expanduser("~/highD-dataset/Python/data")
AD4CHE_DATA_DIR = "/Users/zyx/Desktop/DRIVEResearch/泛亚场景定义与分析 及 SOTIF开发技术讨论/AD4CHE_V1.0/AD4CHE_Data_V1.0"
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")

# ============================================================
# Dataset Parameters
# ============================================================
HIGHD_FPS = 25
AD4CHE_FPS = 30
HIGHD_RECORDING_IDS = list(range(1, 61))    # 01..60
AD4CHE_RECORDING_IDS = list(range(1, 69))   # 01..68

# ============================================================
# Class Name Normalization (highD uses capitalised names)
# ============================================================
CLASS_MAP = {"Car": "car", "Truck": "truck", "Bus": "bus"}

# ============================================================
# Lane Change Detection Parameters
# ============================================================
LC_CONTEXT_SECONDS = 3.0        # seconds of context before/after LC
LC_Y_VELOCITY_COEFF = 2.0       # Travia-style threshold: |yVel| >= mean(|yVel|) / c
MIN_LC_DURATION_FRAMES = 3      # discard micro-transitions shorter than this

# ============================================================
# AD4CHE Ramp / Auxiliary Lane Threshold
# ============================================================
AD4CHE_RAMP_LANE_THRESHOLD = 100  # laneId >= 100 → ramp/merge/auxiliary

# ============================================================
# Safety Metric Sentinel Values
# ============================================================
SENTINEL_NO_PRECEDING = 0  # dhw/thw/ttc = 0 when precedingId == 0

# ============================================================
# Visualisation Defaults
# ============================================================
FIGURE_DPI = 300
FIGURE_FORMAT = "pdf"
DATASET_COLORS = {"highD": "#2196F3", "AD4CHE": "#FF5722"}
DATASET_LABELS = {
    "highD": "highD (Germany, Free-flow)",
    "AD4CHE": "AD4CHE (China, Congestion)",
}

# Feature columns used in statistical comparison
FEATURE_COLUMNS = [
    "duration_seconds",
    "max_abs_yVelocity",
    "mean_abs_yVelocity",
    "max_abs_yAcceleration",
    "mean_abs_yAcceleration",
    "speed_at_start",
    "speed_at_end",
    "speed_change",
    "speed_change_pct",
    "mean_speed_during",
    "max_abs_xAcceleration",
    "min_dhw_during",
    "min_thw_during",
    "min_ttc_during",
    "mean_dhw_during",
    "mean_thw_during",
]
