# Raspberry Pi 3B Setup Guide

## Quick Start for Pi 3B

### Hardware Requirements

- Raspberry Pi 3B (1GB RAM)
- 16GB+ SD Card (Class 10)
- Pi Camera Module or USB Webcam
- Heatsink (recommended)

### System Preparation

1. **Update Raspberry Pi OS**

```bash
sudo apt update
sudo apt upgrade -y
```

2. **Install System Dependencies**

```bash
sudo apt install -y python3-pip python3-venv
sudo apt install -y libatlas-base-dev libopenblas-dev
sudo apt install -y libjasper-dev libqtgui4 libqt4-test
```

3. **Increase Swap (Important for 1GB RAM)**

```bash
sudo dphys-swapfile swapoff
sudo nano /etc/dphys-swapfile
# Change CONF_SWAPSIZE=100 to CONF_SWAPSIZE=512
sudo dphys-swapfile setup
sudo dphys-swapfile swapon
```

### Installation

1. **Clone Repository**

```bash
cd ~
git clone https://github.com/DevilGod129/Minor_facedetection.git
cd Minor_facedetection/face_system
```

2. **Create Virtual Environment**

```bash
python3 -m venv face_env
source face_env/bin/activate
```

3. **Install Minimal Requirements** (Recommended)

```bash
pip install -r requirements-pi3b-minimal.txt
```

**OR** Full Requirements (if you have 2GB+ free space):

```bash
pip install -r requirements.txt
```

### Configuration

The system is already optimized for Pi 3B in `config/pi_settings.json`:

- Resolution: 320x240
- FPS: 10
- Frame skip: Every 5th frame
- Max faces: 1
- Photo capture: Disabled
- Performance monitoring: Disabled

### Camera Setup

**For Pi Camera Module:**

```bash
# Enable camera interface
sudo raspi-config
# Navigate to: Interface Options -> Camera -> Enable

# Test camera
libcamera-hello --timeout 5000
```

**For USB Webcam:**

```bash
# Should work out of the box
ls /dev/video*
```

### Usage

1. **Register Face**

```bash
python3 register_face.py
```

2. **Add Medication**

```bash
python3 utils/add_medication.py
```

3. **Run Recognition**

```bash
python3 recognize_face.py
```

4. **Web Dashboard** (Access from other devices)

```bash
python3 web_dashboard.py
# Access at: http://<pi-ip-address>:5000
```

### Performance Tuning

**If recognition is too slow:**

1. Edit `config/pi_settings.json`:

```json
"frame_skip_rate": 7,  // Process every 7th frame
"sample_subset_size": 20,  // Use fewer samples
"enable_gui": false  // Disable GUI if running headless
```

2. Lower resolution further:

```json
"width": 160,
"height": 120
```

### Troubleshooting

**Camera not working:**

```bash
# Check camera index
for i in 0 1 2; do
    echo "Testing camera $i"
    raspistill -o test.jpg -t 1000
done
```

**Low FPS:**

- Increase frame_skip_rate to 7 or 10
- Disable face_alignment
- Reduce sample_subset_size to 20

**Out of memory:**

```bash
# Check memory
free -h
# Increase swap or reduce max_samples to 30
```

**Thermal throttling:**

```bash
# Monitor temperature
vcgencmd measure_temp
# Add heatsink if consistently above 75°C
```

### Autostart on Boot (Optional)

Create systemd service:

```bash
sudo nano /etc/systemd/system/face-recognition.service
```

Add:

```ini
[Unit]
Description=Face Recognition System
After=network.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/Minor_facedetection/face_system
Environment="PATH=/home/pi/Minor_facedetection/face_env/bin"
ExecStart=/home/pi/Minor_facedetection/face_env/bin/python3 recognize_face.py
Restart=always

[Install]
WantedBy=multi-user.target
```

Enable:

```bash
sudo systemctl enable face-recognition
sudo systemctl start face-recognition
```

### Storage Management

**Automatic cleanup (recommended):**

```bash
# Add to crontab
crontab -e

# Clean old captures weekly
0 2 * * 0 find /home/pi/Minor_facedetection/face_system/captures -name "*.jpg" -mtime +7 -delete

# Archive logs monthly
0 3 1 * * cd /home/pi/Minor_facedetection/face_system && python3 -c "from utils.data_cleanup import DataCleanup; DataCleanup().archive_old_logs()"
```

### Network Access

**Find Pi IP address:**

```bash
hostname -I
```

**Access dashboard from phone/PC:**

```
http://192.168.1.XXX:5000
```

### Expected Performance

- **FPS**: 2-4 FPS (with frame skip 5)
- **Recognition latency**: 200-500ms per frame
- **Memory usage**: 200-400MB
- **CPU usage**: 40-70% average
- **Startup time**: 5-10 seconds

### What Works Without TensorFlow

✅ Face detection (Haar Cascades)
✅ Face recognition (Histogram + SSIM)
✅ Medication tracking
✅ Photo capture
✅ Web dashboard
✅ Reports

❌ BlazeFace detection
❌ MediaPipe landmarks
