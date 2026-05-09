"""
ocr_reader.py  –  Phase 2: Book / text reading via Tesseract OCR
=================================================================
Captures a still image, preprocesses it, extracts text,
and returns it sentence-by-sentence for the TTS engine.

Usage:
    from ocr_reader import OCRReader
    reader = OCRReader(voice_engine)
    reader.capture_and_read(frame)   # pass the current camera frame
"""

import re
import logging
import threading
from typing import List

import cv2
import numpy as np

try:
    import pytesseract
    from PIL import Image
    TESSERACT_OK = True
except ImportError:
    TESSERACT_OK = False

import config
from voice import VoiceEngine

log = logging.getLogger(__name__)


class OCRReader:

    def __init__(self, voice: VoiceEngine):
        self.voice = voice
        self._reading = False   # True while speaking a page
        self._stop_flag = False

        if not TESSERACT_OK:
            log.error("pytesseract / Pillow not installed. Run: pip install pytesseract Pillow")

    # ── Public API ────────────────────────────────────────────

    def capture_and_read(self, frame: np.ndarray):
        """
        Process a camera frame as a book page:
        1. Preprocess image for best OCR accuracy
        2. Extract text with Tesseract
        3. Speak the text sentence by sentence
        """
        if self._reading:
            log.info("Already reading, press button again to stop")
            self.stop_reading()
            return

        if not TESSERACT_OK:
            self.voice.speak("OCR not available. Please install pytesseract.", priority=True)
            return

        # Run in background thread so main loop stays responsive
        thread = threading.Thread(target=self._process_and_speak, args=(frame,), daemon=True)
        thread.start()

    def stop_reading(self):
        """Stop mid-read."""
        self._stop_flag = True
        self._reading   = False
        log.info("OCR reading stopped by user")

    # ── Processing pipeline ───────────────────────────────────

    def _process_and_speak(self, frame: np.ndarray):
        self._reading   = True
        self._stop_flag = False

        self.voice.speak("Scanning page, please hold still.", priority=True)

        try:
            preprocessed = self._preprocess(frame)
            text = self._run_ocr(preprocessed)

            if not text.strip():
                self.voice.speak("No text found on the page. Please try again.")
                return

            sentences = self._split_sentences(text)
            word_count = len(text.split())
            self.voice.speak(f"Reading {word_count} words.")

            for sentence in sentences:
                if self._stop_flag:
                    self.voice.speak("Reading stopped.")
                    break
                if sentence.strip():
                    log.debug("Reading: %s", sentence[:60])
                    self.voice.speak(sentence)

        except Exception as e:
            log.error("OCR error: %s", e)
            self.voice.speak("An error occurred while reading the page.")
        finally:
            self._reading = False

    def _preprocess(self, frame: np.ndarray) -> np.ndarray:
        """
        Image pipeline for best Tesseract accuracy on book pages.
        Steps: grayscale → denoise → deskew → threshold → sharpen
        """
        # 1. Grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 2. Denoise (mild – preserves thin strokes)
        gray = cv2.fastNlMeansDenoising(gray, h=10)

        # 3. Deskew (straighten tilted page)
        gray = self._deskew(gray)

        # 4. Threshold
        if config.OCR_THRESHOLD_METHOD == "adaptive":
            binary = cv2.adaptiveThreshold(
                gray, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                blockSize=31,  # larger block for book pages
                C=10,
            )
        else:
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # 5. Sharpen edges
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        sharpened = cv2.filter2D(binary, -1, kernel)

        return sharpened

    def _deskew(self, gray: np.ndarray) -> np.ndarray:
        """Correct small rotation angles common when hand-holding a page."""
        try:
            coords = np.column_stack(np.where(gray < 128))
            if len(coords) < 10:
                return gray
            angle = cv2.minAreaRect(coords)[-1]
            if angle < -45:
                angle = 90 + angle
            if abs(angle) < 0.5:   # Not worth rotating
                return gray
            (h, w) = gray.shape
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            return cv2.warpAffine(gray, M, (w, h), flags=cv2.INTER_CUBIC,
                                  borderMode=cv2.BORDER_REPLICATE)
        except Exception:
            return gray

    def _run_ocr(self, image: np.ndarray) -> str:
        """Run Tesseract on a preprocessed image and return extracted text."""
        pil_img = Image.fromarray(image)

        # PSM 6 = assume a single uniform block of text (good for books)
        custom_config = (
            f"--oem 3 --psm 6 "
            f"-l {config.OCR_LANGUAGE} "
        )
        text = pytesseract.image_to_string(pil_img, config=custom_config)
        log.debug("OCR raw output (%d chars)", len(text))
        return text

    def _split_sentences(self, text: str) -> List[str]:
        """
        Clean OCR output and split into speakable sentences.
        Removes hyphenated line breaks, extra whitespace, and symbols.
        """
        # Merge hyphenated word-breaks common in justified book text
        text = re.sub(r"-\n", "", text)
        # Collapse whitespace
        text = re.sub(r"\s+", " ", text)
        # Remove non-speakable characters
        text = re.sub(r"[^\w\s.,!?;:'\"-]", "", text)

        # Split on sentence endings
        raw = re.split(r"(?<=[.!?])\s+", text)

        sentences = []
        current = ""
        for part in raw:
            current += " " + part
            # Group short fragments into one sentence for natural pacing
            if len(current.split()) >= 8 or part.endswith((".", "!", "?")):
                sentences.append(current.strip())
                current = ""
        if current.strip():
            sentences.append(current.strip())

        return sentences


# ── Quick test ───────────────────────────────────────────────
if __name__ == "__main__":
    import time
    logging.basicConfig(level=logging.DEBUG)

    from voice import VoiceEngine
    voice = VoiceEngine()
    reader = OCRReader(voice)

    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  config.FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.FRAME_HEIGHT)

    print("Press SPACE to capture and read. Press Q to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imshow("OCR Test - Press SPACE to read", frame)
        key = cv2.waitKey(30) & 0xFF
        if key == ord(" "):
            reader.capture_and_read(frame)
        elif key == ord("q"):
            break

    reader.stop_reading()
    cap.release()
    cv2.destroyAllWindows()
    voice.stop()
