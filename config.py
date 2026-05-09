# ============================================================
# config.py  –  SmartVision Assistant Configuration
# Edit this file to customise behaviour without touching code.
# ============================================================

import os

# ── Paths ────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR   = os.path.join(BASE_DIR, "models")
LOG_DIR     = os.path.join(BASE_DIR, "logs")

# Path to your NCNN model folder (contains .param and .bin files)
# Change to .pt path if you want to run the raw PyTorch model (slower)
MODEL_PATH  = os.path.join(MODEL_DIR, "best_ncnn_model")

# Fallback: use .pt model if NCNN folder missing
MODEL_PT_FALLBACK = os.path.join(MODEL_DIR, "best.pt")

# ── Camera ───────────────────────────────────────────────────
CAMERA_INDEX     = 0        # 0 = first connected camera
FRAME_WIDTH      = 640      # Capture resolution
FRAME_HEIGHT     = 480
INFERENCE_SIZE   = 320      # YOLO input size (smaller = faster on Pi)
FPS_TARGET       = 5        # Limit to 5 fps to reduce CPU heat on Pi 3B

# ── Detection ────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.50   # Minimum confidence to announce an object
NMS_IOU_THRESHOLD    = 0.45   # Non-max suppression overlap threshold

# Your 9 trained class names — edit to match your training labels exactly
CLASS_NAMES = [
    "person",
    "chair",
    "table",
    "door",
    "stairs",
    "car",
    "bicycle",
    "bottle",
    "phone",
]

# ── Direction thresholds ──────────────────────────────────────
# Frame is divided into thirds: |  LEFT  |  FRONT  |  RIGHT  |
# You can tighten the front zone (e.g. 0.35–0.65) to reduce false fronts
LEFT_BOUNDARY  = 0.33   # bbox center x < this  → LEFT
RIGHT_BOUNDARY = 0.67   # bbox center x > this  → RIGHT

# Distance estimation (rough, based on bounding box height ratio)
# bbox_height / frame_height:
DISTANCE_NEAR   = 0.50   # > 50% of frame height → "very close"
DISTANCE_MEDIUM = 0.20   # 20–50%               → "nearby"
#                          < 20%                → "far away"

# ── Voice / TTS ───────────────────────────────────────────────
TTS_RATE        = 155     # Words per minute (150–170 recommended)
TTS_VOLUME      = 1.0     # 0.0 – 1.0
TTS_VOICE_ID    = None    # None = system default; set to voice id string to override

# Cooldown: don't announce the same object more often than this (seconds)
ANNOUNCE_COOLDOWN = 3.0

# Max objects announced per frame (avoid speech pile-up)
MAX_ANNOUNCES_PER_FRAME = 2

# ── Phase 2: OCR / Book reading ───────────────────────────────
OCR_LANGUAGE         = "eng"          # Tesseract language code
OCR_DPI              = 300            # Effective DPI for preprocessing
OCR_THRESHOLD_METHOD = "adaptive"     # "adaptive" or "otsu"
OCR_MIN_CONFIDENCE   = 60            # Skip words below this Tesseract confidence
READ_SPEED_DELAY     = 0.05          # Pause between sentences (seconds)

# ── GPIO button pins (BCM numbering) ──────────────────────────
# Set to None to disable GPIO buttons (useful during dev on PC)
BTN_MODE_SWITCH = 17     # Short press: toggle detection / OCR mode
BTN_CAPTURE_OCR = 27     # Short press: capture + read page (Phase 2)
BTN_REPEAT      = 22     # Repeat last announcement

# ── Logging ──────────────────────────────────────────────────
LOG_LEVEL   = "INFO"     # DEBUG | INFO | WARNING | ERROR
LOG_TO_FILE = True
