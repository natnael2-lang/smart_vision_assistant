"""
Step 2: export_model.py
========================
Run this on your PC/laptop (not the Pi) after training your YOLO model.
It converts your trained best.pt to NCNN format for fast ARM inference.

Usage:
    python export_model.py --model path/to/best.pt

Then copy the generated  best_ncnn_model/  folder to your Pi at:
    /home/pi/smartvision/models/
"""

import argparse
import os
import sys

def export_to_ncnn(model_path: str):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics not installed.")
        print("Run: pip install ultralytics")
        sys.exit(1)

    if not os.path.exists(model_path):
        print(f"ERROR: Model file not found: {model_path}")
        sys.exit(1)

    print(f"Loading model: {model_path}")
    model = YOLO(model_path)

    print("Exporting to NCNN (optimised for ARM/Raspberry Pi)...")
    # imgsz=320 is the sweet spot for Pi 3B: good accuracy, fast inference
    model.export(
        format="ncnn",
        imgsz=320,
        half=False,       # Pi 3B does not support FP16
        optimize=True,
    )

    ncnn_dir = model_path.replace(".pt", "_ncnn_model")
    print(f"\n✓ Exported to: {ncnn_dir}/")
    print("\nFiles to copy to Pi:")
    for f in os.listdir(ncnn_dir):
        print(f"  {ncnn_dir}/{f}")

    print("\nCopy command:")
    print(f"  scp -r {ncnn_dir} pi@<PI_IP>:/home/pi/smartvision/models/")

    # Also export TFLite as backup
    print("\nExporting TFLite backup...")
    model.export(format="tflite", imgsz=320)
    print("✓ TFLite backup exported")


def export_to_tflite_only(model_path: str):
    """Fallback if NCNN export fails."""
    from ultralytics import YOLO
    model = YOLO(model_path)
    model.export(format="tflite", imgsz=320, int8=True)  # INT8 = faster on Pi
    print("✓ INT8 TFLite model exported")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export YOLO model for Raspberry Pi")
    parser.add_argument("--model", default="best.pt", help="Path to your trained best.pt")
    parser.add_argument("--tflite-only", action="store_true", help="Export TFLite only (skip NCNN)")
    args = parser.parse_args()

    if args.tflite_only:
        export_to_tflite_only(args.model)
    else:
        export_to_ncnn(args.model)
