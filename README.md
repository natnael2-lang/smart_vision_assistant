# SmartVision Assistant
### AI navigation assistant for the visually impaired
Built with YOLO + Raspberry Pi 3B + Python

---

## Project Structure

```
smartvision/
├── install.sh        ← Step 1: Run once on Pi to install dependencies
├── export_model.py   ← Step 2: Run on PC to convert your YOLO model
├── config.py         ← All settings (edit class names, GPIO pins, etc.)
├── main.py           ← Main application (entry point)
├── detector.py       ← YOLO inference + direction logic
├── voice.py          ← TTS engine (non-blocking)
├── ocr_reader.py     ← Phase 2: book reading via Tesseract
├── buttons.py        ← GPIO button handler
├── test_system.py    ← Verify installation before deploying
└── models/           ← Put your NCNN model folder here
```

---

## Step-by-Step Deployment

### Step 1 – Install on Raspberry Pi
```bash
# On your Pi (SSH or direct)
git clone <your-repo> /home/pi/smartvision
cd /home/pi/smartvision
chmod +x install.sh
sudo bash install.sh
```

### Step 2 – Export your trained model (run on PC)
```bash
# On your PC where you have your trained best.pt
pip install ultralytics
python export_model.py --model /path/to/best.pt
```
This creates `best_ncnn_model/` – copy it to the Pi:
```bash
scp -r best_ncnn_model/ pi@<PI_IP>:/home/pi/smartvision/models/
```

### Step 3 – Configure class names
Edit `config.py` and update `CLASS_NAMES` to match your 9 training labels:
```python
CLASS_NAMES = [
    "person", "chair", "table", "door", "stairs",
    "car", "bicycle", "bottle", "phone",
]
```

### Step 4 – Verify installation
```bash
cd /home/pi/smartvision
source /home/pi/smartvision-env/bin/activate
python test_system.py
```
All items should show ✓ before proceeding.

### Step 5 – Run
```bash
# Normal headless operation (no screen needed)
python main.py

# With live preview window (useful for tuning)
python main.py --preview

# Debug mode (verbose logs)
python main.py --debug --preview
```

### Step 6 – Enable autostart on boot
```bash
sudo systemctl enable smartvision
sudo systemctl start smartvision
```

---

## Hardware Wiring (GPIO Buttons)

```
Pi GPIO 17  ──[BUTTON]──  GND     ← Mode switch (detect ↔ OCR)
Pi GPIO 27  ──[BUTTON]──  GND     ← Capture/read page
Pi GPIO 22  ──[BUTTON]──  GND     ← Repeat last message
```
All buttons use internal pull-up resistors – just connect between pin and GND.

---

## Keyboard Controls (when --preview is active)

| Key | Action |
|-----|--------|
| M   | Toggle mode (detect / OCR) |
| C   | Capture + read page |
| R   | Repeat last announcement |
| Q   | Quit |

---

## Performance Tips for Pi 3B

| Setting | Value | Why |
|---------|-------|-----|
| `INFERENCE_SIZE` | 320 | Fastest on CPU (vs 640) |
| `FPS_TARGET` | 5 | Reduces heat; speech is ~3s anyway |
| Model format | NCNN | 3–5× faster than .pt on ARM |
| `CONFIDENCE_THRESHOLD` | 0.50 | Filter weak detections |
| `ANNOUNCE_COOLDOWN` | 3.0s | Prevent speech overlap |

Expected inference speed on Pi 3B with YOLOv8n NCNN @ 320px: **6–12 FPS**

---

## Phase 2 – Book Reading

1. Press Mode button to enter **OCR mode**
2. Hold the book page ~25–30 cm from camera, in good light
3. Press Capture button – the Pi will:
   - Say "Scanning page, please hold still"
   - Process the image (deskew, threshold, denoise)
   - Run Tesseract OCR
   - Read the text aloud sentence by sentence
4. Press Capture again at any time to stop reading

**Best results:** Flat page, even daylight or LED light, no shadows, camera directly above.

---

## Troubleshooting

**No sound:** `speaker-test -t wav` – if silent, check `sudo raspi-config` → Audio → Force 3.5mm  
**Camera not found:** `v4l2-ctl --list-devices` – ensure camera enabled in `/boot/config.txt`  
**Slow inference:** Confirm NCNN model is loaded (check startup log for "NCNN model loaded ✓")  
**Poor OCR:** Improve lighting; try `OCR_THRESHOLD_METHOD = "otsu"` in config.py  
