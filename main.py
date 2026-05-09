"""
main.py  –  SmartVision Assistant  (entry point)
=================================================
Orchestrates camera loop, YOLO detection, direction feedback,
mode switching, and Phase 2 OCR reading.

Run on Pi:
    python main.py

Debug on PC (no camera hardware):
    python main.py --debug --no-camera
"""

import argparse
import logging
import os
import sys
import time
from collections import defaultdict

import cv2
import numpy as np

import config
from voice       import VoiceEngine
from detector    import ObjectDetector
from ocr_reader  import OCRReader
from buttons     import ButtonHandler

# ── Logging setup ─────────────────────────────────────────────

def setup_logging(debug: bool = False):
    level  = logging.DEBUG if debug else getattr(logging, config.LOG_LEVEL)
    handlers = [logging.StreamHandler(sys.stdout)]

    if config.LOG_TO_FILE:
        os.makedirs(config.LOG_DIR, exist_ok=True)
        handlers.append(logging.FileHandler(
            os.path.join(config.LOG_DIR, "smartvision.log")
        ))

    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-7s  %(name)s  %(message)s",
        datefmt="%H:%M:%S",
        handlers=handlers,
    )

log = logging.getLogger(__name__)


# ── App modes ─────────────────────────────────────────────────

MODE_DETECT = "detect"
MODE_OCR    = "ocr"


# ── Main application class ────────────────────────────────────

class SmartVisionApp:

    def __init__(self, no_camera: bool = False, show_preview: bool = False):
        self.no_camera    = no_camera
        self.show_preview = show_preview
        self.mode         = MODE_DETECT
        self.running      = True

        # Cooldown tracker: class_name → last_announced_time
        self._last_announced: dict = defaultdict(float)
        self._last_message: str = ""

        log.info("Initialising SmartVision...")

        # Components
        self.voice    = VoiceEngine()
        self.detector = ObjectDetector()
        self.ocr      = OCRReader(self.voice)

        # Physical buttons
        self.buttons = ButtonHandler(
            on_mode    = self._on_mode_button,
            on_capture = self._on_capture_button,
            on_repeat  = self._on_repeat_button,
        )

        # Camera
        self.cap = None
        if not no_camera:
            self._open_camera()

        log.info("SmartVision ready.")

    # ── Camera ────────────────────────────────────────────────

    def _open_camera(self):
        log.info("Opening camera %d...", config.CAMERA_INDEX)
        self.cap = cv2.VideoCapture(config.CAMERA_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, config.FPS_TARGET)

        if not self.cap.isOpened():
            log.error("Camera could not be opened. Check connection and /boot/config.txt.")
            self.voice.speak("Camera not found. Please check connection.")
            sys.exit(1)

        log.info("Camera opened ✓")

    def _read_frame(self):
        """Return the next frame (or a blank frame if no_camera)."""
        if self.no_camera:
            return True, np.zeros((config.FRAME_HEIGHT, config.FRAME_WIDTH, 3), dtype=np.uint8)
        ret, frame = self.cap.read()
        return ret, frame

    # ── Button callbacks ──────────────────────────────────────

    def _on_mode_button(self):
        if self.mode == MODE_DETECT:
            self.mode = MODE_OCR
            self.voice.speak("Book reading mode.", priority=True)
        else:
            self.mode = MODE_DETECT
            self.ocr.stop_reading()
            self.voice.speak("Object detection mode.", priority=True)
        log.info("Mode → %s", self.mode)

    def _on_capture_button(self):
        if self.mode == MODE_OCR:
            # Phase 2: read the page currently in view
            ret, frame = self._read_frame()
            if ret:
                self.ocr.capture_and_read(frame)
        else:
            # In detect mode: announce current frame immediately
            self.voice.speak("Scanning now.", priority=True)

    def _on_repeat_button(self):
        if self._last_message:
            self.voice.speak(self._last_message, priority=True)

    # ── Announcement logic ────────────────────────────────────

    def _should_announce(self, label: str) -> bool:
        """Return True if enough time has passed since we last announced this object."""
        elapsed = time.time() - self._last_announced[label]
        return elapsed >= config.ANNOUNCE_COOLDOWN

    def _announce_detections(self, detections: list):
        """Build natural-language phrases and speak top detections."""
        announced = 0
        for det in detections:
            if announced >= config.MAX_ANNOUNCES_PER_FRAME:
                break

            label     = det["label"]
            direction = det["direction"]
            distance  = det["distance"]

            if not self._should_announce(label):
                continue

            phrase = self._build_phrase(label, direction, distance)
            log.info("Announcing: %s", phrase)
            self.voice.speak(phrase)
            self._last_announced[label] = time.time()
            self._last_message = phrase
            announced += 1

    def _build_phrase(self, label: str, direction: str, distance: str) -> str:
        """
        Build a natural, concise speech phrase.
        Examples:
            "Person on your left, very close."
            "Chair in front of you, nearby."
            "Car on your right."
        """
        if direction == "front":
            loc = "in front of you"
        else:
            loc = f"on your {direction}"

        phrase = f"{label} {loc}"

        # Only add distance for objects close enough to matter
        if distance in ("very close", "nearby"):
            phrase += f", {distance}"

        return phrase + "."

    # ── Main loop ─────────────────────────────────────────────

    def run(self):
        self.voice.speak("SmartVision ready. Detection mode.", priority=True)
        log.info("Main loop started")

        frame_interval = 1.0 / config.FPS_TARGET
        last_frame_time = 0.0

        try:
            while self.running:
                now = time.time()

                # Throttle to FPS_TARGET
                if (now - last_frame_time) < frame_interval:
                    time.sleep(0.01)
                    continue
                last_frame_time = now

                ret, frame = self._read_frame()
                if not ret:
                    log.warning("Frame read failed – retrying")
                    time.sleep(0.2)
                    continue

                # ── Detection mode ──────────────────────────
                if self.mode == MODE_DETECT:
                    t0 = time.time()
                    detections = self.detector.detect(frame)
                    ms = (time.time() - t0) * 1000
                    log.debug("Inference %.0fms | %d detections", ms, len(detections))

                    self._announce_detections(detections)

                    if self.show_preview:
                        preview = self.detector.draw_detections(frame, detections)
                        cv2.putText(preview, f"{ms:.0f}ms  {config.FPS_TARGET}fps target",
                                    (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                        cv2.imshow("SmartVision [Q=quit]", preview)

                # ── OCR mode ────────────────────────────────
                elif self.mode == MODE_OCR:
                    if self.show_preview:
                        overlay = frame.copy()
                        cv2.putText(overlay, "OCR MODE - Press button to read page",
                                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
                        cv2.imshow("SmartVision [Q=quit]", overlay)

                # ── Preview key handling ─────────────────────
                if self.show_preview:
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        self.running = False
                    elif key == ord("m"):
                        self._on_mode_button()
                    elif key == ord("c"):
                        self._on_capture_button()
                    elif key == ord("r"):
                        self._on_repeat_button()

        except KeyboardInterrupt:
            log.info("Interrupted by user")

        finally:
            self.cleanup()

    # ── Cleanup ───────────────────────────────────────────────

    def cleanup(self):
        log.info("Shutting down...")
        self.voice.speak("SmartVision shutting down.", priority=True)
        time.sleep(1.5)

        self.buttons.stop()
        self.ocr.stop_reading()
        self.voice.stop()

        if self.cap:
            self.cap.release()
        cv2.destroyAllWindows()
        log.info("Shutdown complete.")


# ── Entry point ───────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="SmartVision Assistant for the Blind")
    parser.add_argument("--debug",       action="store_true", help="Enable debug logging")
    parser.add_argument("--preview",     action="store_true", help="Show live camera preview")
    parser.add_argument("--no-camera",   action="store_true", help="Run without camera (testing)")
    args = parser.parse_args()

    setup_logging(args.debug)
    log.info("Starting SmartVision – model=%s  fps=%d", config.MODEL_PATH, config.FPS_TARGET)

    app = SmartVisionApp(
        no_camera    = args.no_camera,
        show_preview = args.preview,
    )
    app.run()


if __name__ == "__main__":
    main()
