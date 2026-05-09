"""
voice.py  –  Text-to-Speech engine (offline, non-blocking)
===========================================================
Uses pyttsx3 + espeak-ng backend.
All speech runs in a background thread so detection never pauses.

Usage:
    from voice import VoiceEngine
    tts = VoiceEngine()
    tts.speak("Person on your left")
    tts.speak("Chair in front of you", priority=True)  # jumps the queue
"""

import threading
import queue
import logging
import time

import pyttsx3

import config

log = logging.getLogger(__name__)


class VoiceEngine:
    """
    Non-blocking TTS engine.
    Messages are queued and spoken by a dedicated background thread.
    Setting priority=True clears the queue and speaks immediately.
    """

    def __init__(self):
        self._queue: queue.Queue = queue.Queue(maxsize=5)
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True, name="tts-worker")
        self._thread.start()
        log.info("VoiceEngine started")

    # ── Public API ────────────────────────────────────────────

    def speak(self, text: str, priority: bool = False):
        """Queue a message for speaking. Priority messages clear the queue first."""
        if not text:
            return
        if priority:
            # Drain the queue
            while not self._queue.empty():
                try:
                    self._queue.get_nowait()
                except queue.Empty:
                    break
        try:
            self._queue.put_nowait(text)
        except queue.Full:
            log.debug("TTS queue full, dropping: %s", text)

    def stop(self):
        """Gracefully stop the TTS thread."""
        self._stop_event.set()
        self._thread.join(timeout=3)
        log.info("VoiceEngine stopped")

    # ── Internal ──────────────────────────────────────────────

    def _worker(self):
        """Background thread: one pyttsx3 engine instance, processes queue."""
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate",   config.TTS_RATE)
            engine.setProperty("volume", config.TTS_VOLUME)

            if config.TTS_VOICE_ID:
                engine.setProperty("voice", config.TTS_VOICE_ID)

            log.debug("pyttsx3 engine initialised in TTS thread")
        except Exception as e:
            log.error("Failed to init pyttsx3: %s", e)
            return

        while not self._stop_event.is_set():
            try:
                text = self._queue.get(timeout=0.5)
            except queue.Empty:
                continue

            try:
                log.debug("Speaking: %s", text)
                engine.say(text)
                engine.runAndWait()
            except Exception as e:
                log.warning("TTS error: %s", e)

        engine.stop()


# ── Quick test ───────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(level=logging.DEBUG)
    tts = VoiceEngine()
    tts.speak("SmartVision is ready.")
    time.sleep(0.5)
    tts.speak("Person detected on your left.")
    time.sleep(0.5)
    tts.speak("Chair in front of you, very close.", priority=True)
    time.sleep(4)
    tts.stop()
    print("Voice test complete.")
