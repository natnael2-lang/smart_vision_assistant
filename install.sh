#!/bin/bash
# ============================================================
# SmartVision Assistant - Installation Script
# Run this ONCE on your Raspberry Pi 3B
# Usage: chmod +x install.sh && sudo bash install.sh
# ============================================================

set -e  # Stop on any error

echo "========================================"
echo " SmartVision Assistant - Setup"
echo "========================================"

# ── 1. System packages ─────────────────────────────────────
echo "[1/6] Installing system packages..."
apt-get update -q
apt-get install -y \
    python3-pip \
    python3-venv \
    python3-opencv \
    libopencv-dev \
    espeak-ng \
    tesseract-ocr \
    tesseract-ocr-eng \
    libatlas-base-dev \
    libjpeg-dev \
    libpng-dev \
    libtiff-dev \
    v4l-utils \
    ffmpeg \
    portaudio19-dev \
    python3-picamera2 \
    --no-install-recommends

# ── 2. Python virtual environment ──────────────────────────
echo "[2/6] Creating Python virtual environment..."
python3 -m venv /home/pi/smartvision-env --system-site-packages
source /home/pi/smartvision-env/bin/activate

# ── 3. Python packages ─────────────────────────────────────
echo "[3/6] Installing Python packages..."
pip install --upgrade pip --quiet
pip install \
    ultralytics \
    opencv-python-headless \
    pytesseract \
    pyttsx3 \
    Pillow \
    numpy \
    RPi.GPIO \
    --quiet

# ── 4. NCNN (faster inference on ARM) ─────────────────────
echo "[4/6] Installing ncnn Python bindings..."
pip install ncnn --quiet || echo "ncnn install failed, will use TFLite fallback"

# ── 5. Enable camera interface ─────────────────────────────
echo "[5/6] Enabling camera..."
if ! grep -q "start_x=1" /boot/config.txt; then
    echo "start_x=1" >> /boot/config.txt
    echo "gpu_mem=128" >> /boot/config.txt
fi
# For Pi Camera v2 via libcamera
if ! grep -q "camera_auto_detect=1" /boot/config.txt; then
    echo "camera_auto_detect=1" >> /boot/config.txt
fi

# ── 6. Set up autostart (optional) ─────────────────────────
echo "[6/6] Creating systemd service (disabled by default)..."
cat > /etc/systemd/system/smartvision.service << 'EOF'
[Unit]
Description=SmartVision Assistant
After=network.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/smartvision
ExecStart=/home/pi/smartvision-env/bin/python main.py
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
echo "  → To enable autostart: sudo systemctl enable smartvision"
echo "  → To start now:        sudo systemctl start smartvision"

echo ""
echo "========================================"
echo " Installation complete!"
echo " Next step: run  python export_model.py"
echo "========================================"
