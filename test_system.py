"""
test_system.py  –  System verification script
==============================================
Run this before deploying to confirm each component
is correctly installed and configured.

Usage:
    python test_system.py
"""

import sys
import time
import logging

logging.basicConfig(level=logging.WARNING)
print("=" * 50)
print("  SmartVision – System Check")
print("=" * 50)

PASS = "  ✓"
FAIL = "  ✗"
WARN = "  !"
errors = 0


# ── 1. Python version ─────────────────────────────────────────
v = sys.version_info
if v.major == 3 and v.minor >= 9:
    print(f"{PASS} Python {v.major}.{v.minor}.{v.micro}")
else:
    print(f"{WARN} Python {v.major}.{v.minor} – recommend 3.9+")


# ── 2. OpenCV ─────────────────────────────────────────────────
try:
    import cv2
    print(f"{PASS} OpenCV {cv2.__version__}")
except ImportError:
    print(f"{FAIL} OpenCV not found  →  sudo apt install python3-opencv")
    errors += 1


# ── 3. Ultralytics / YOLO ─────────────────────────────────────
try:
    from ultralytics import YOLO
    import ultralytics
    print(f"{PASS} Ultralytics {ultralytics.__version__}")
except ImportError:
    print(f"{FAIL} Ultralytics not found  →  pip install ultralytics")
    errors += 1


# ── 4. pyttsx3 / espeak ───────────────────────────────────────
try:
    import pyttsx3
    engine = pyttsx3.init()
    rate = engine.getProperty("rate")
    engine.stop()
    print(f"{PASS} pyttsx3 (speech rate: {rate})")
except Exception as e:
    print(f"{FAIL} pyttsx3 error: {e}  →  sudo apt install espeak-ng && pip install pyttsx3")
    errors += 1


# ── 5. Tesseract OCR ─────────────────────────────────────────
try:
    import pytesseract
    ver = pytesseract.get_tesseract_version()
    print(f"{PASS} Tesseract {ver}")
except Exception as e:
    print(f"{FAIL} Tesseract: {e}  →  sudo apt install tesseract-ocr")
    errors += 1


# ── 6. Pillow ─────────────────────────────────────────────────
try:
    from PIL import Image
    import PIL
    print(f"{PASS} Pillow {PIL.__version__}")
except ImportError:
    print(f"{FAIL} Pillow not found  →  pip install Pillow")
    errors += 1


# ── 7. NumPy ──────────────────────────────────────────────────
try:
    import numpy as np
    print(f"{PASS} NumPy {np.__version__}")
except ImportError:
    print(f"{FAIL} NumPy not found  →  pip install numpy")
    errors += 1


# ── 8. RPi.GPIO ──────────────────────────────────────────────
try:
    import RPi.GPIO as GPIO
    print(f"{PASS} RPi.GPIO {GPIO.VERSION}")
except ImportError:
    print(f"{WARN} RPi.GPIO not found (OK if testing on PC)")
except RuntimeError:
    print(f"{WARN} RPi.GPIO: not running on Pi hardware (OK on PC)")


# ── 9. Camera ─────────────────────────────────────────────────
try:
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print(f"{PASS} Camera: {frame.shape[1]}×{frame.shape[0]} frame captured")
        else:
            print(f"{WARN} Camera opened but no frame – check connection")
        cap.release()
    else:
        print(f"{WARN} Camera not detected (run: v4l2-ctl --list-devices)")
except Exception as e:
    print(f"{WARN} Camera check error: {e}")


# ── 10. Model files ───────────────────────────────────────────
import os, config
if os.path.isdir(config.MODEL_PATH):
    files = os.listdir(config.MODEL_PATH)
    print(f"{PASS} NCNN model found: {files}")
elif os.path.isfile(config.MODEL_PT_FALLBACK):
    print(f"{WARN} Only .pt model found (slower on Pi) – run export_model.py")
else:
    print(f"{FAIL} No model found at {config.MODEL_PATH}")
    print(f"      Copy your NCNN model folder to: {config.MODEL_DIR}/")
    errors += 1


# ── Summary ───────────────────────────────────────────────────
print()
print("=" * 50)
if errors == 0:
    print("  All checks passed! Run:  python main.py --preview")
else:
    print(f"  {errors} issue(s) found. Fix above, then re-run.")
print("=" * 50)


# ── Quick voice test ──────────────────────────────────────────
answer = input("\nRun quick voice test? [y/N]: ").strip().lower()
if answer == "y":
    from voice import VoiceEngine
    tts = VoiceEngine()
    tts.speak("SmartVision system check complete. All systems ready.")
    time.sleep(3)
    tts.stop()
    print("Voice test done.")
