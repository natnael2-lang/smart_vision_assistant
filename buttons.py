"""
buttons.py  –  Physical button handler (GPIO)
==============================================
Handles 3 physical push-buttons connected to GPIO pins.
Falls back to keyboard input when run on a PC for testing.

Wiring (all buttons: one leg to GPIO pin, other leg to GND):
    GPIO 17  →  Mode switch (detection ↔ book reading)
    GPIO 27  →  Capture / read page (Phase 2)
    GPIO 22  →  Repeat last announcement

Usage:
    from buttons import ButtonHandler
    btn = ButtonHandler(on_mode=..., on_capture=..., on_repeat=...)
    # runs in background thread
"""

import logging
import threading
import time
from typing import Callable, Optional

import config

log = logging.getLogger(__name__)


class ButtonHandler:

    def __init__(
        self,
        on_mode:    Optional[Callable] = None,
        on_capture: Optional[Callable] = None,
        on_repeat:  Optional[Callable] = None,
    ):
        self.on_mode    = on_mode    or (lambda: None)
        self.on_capture = on_capture or (lambda: None)
        self.on_repeat  = on_repeat  or (lambda: None)

        self._gpio_ok = False
        self._stop    = threading.Event()

        self._init_gpio()

    # ── Initialisation ────────────────────────────────────────

    def _init_gpio(self):
        if config.BTN_MODE_SWITCH is None:
            log.info("GPIO disabled in config – buttons unavailable")
            return

        try:
            import RPi.GPIO as GPIO
            self._GPIO = GPIO
            GPIO.setmode(GPIO.BCM)
            GPIO.setwarnings(False)

            for pin in (config.BTN_MODE_SWITCH, config.BTN_CAPTURE_OCR, config.BTN_REPEAT):
                GPIO.setup(pin, GPIO.IN, pull_up_down=GPIO.PUD_UP)

            # Edge-triggered callbacks (debounce 300ms)
            GPIO.add_event_detect(config.BTN_MODE_SWITCH, GPIO.FALLING,
                                  callback=lambda _: self.on_mode(),    bouncetime=300)
            GPIO.add_event_detect(config.BTN_CAPTURE_OCR, GPIO.FALLING,
                                  callback=lambda _: self.on_capture(), bouncetime=300)
            GPIO.add_event_detect(config.BTN_REPEAT,      GPIO.FALLING,
                                  callback=lambda _: self.on_repeat(),  bouncetime=300)

            self._gpio_ok = True
            log.info("GPIO buttons initialised on pins %d/%d/%d",
                     config.BTN_MODE_SWITCH, config.BTN_CAPTURE_OCR, config.BTN_REPEAT)

        except (ImportError, RuntimeError) as e:
            log.warning("GPIO unavailable (%s) – keyboard fallback active", e)
            self._start_keyboard_fallback()

    def _start_keyboard_fallback(self):
        """On PC/dev: use keyboard keys M / C / R to simulate buttons."""
        t = threading.Thread(target=self._keyboard_worker, daemon=True, name="btn-keyboard")
        t.start()

    def _keyboard_worker(self):
        log.info("Keyboard fallback: M=mode  C=capture  R=repeat  Q=quit")
        try:
            import sys, tty, termios
            fd = sys.stdin.fileno()
            old = termios.tcgetattr(fd)
            tty.setraw(fd)
            try:
                while not self._stop.is_set():
                    ch = sys.stdin.read(1).lower()
                    if ch == "m":
                        log.debug("KB: mode button")
                        self.on_mode()
                    elif ch == "c":
                        log.debug("KB: capture button")
                        self.on_capture()
                    elif ch == "r":
                        log.debug("KB: repeat button")
                        self.on_repeat()
                    elif ch == "q":
                        break
            finally:
                termios.tcsetattr(fd, termios.TCSADRAIN, old)
        except Exception:
            # Windows / non-TTY: silently skip keyboard fallback
            pass

    def stop(self):
        self._stop.set()
        if self._gpio_ok:
            try:
                self._GPIO.cleanup()
            except Exception:
                pass
        log.info("ButtonHandler stopped")
