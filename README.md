# Face Recognition System

A complete face recognition system for Raspberry Pi and Windows, featuring real-time face detection, registration, and recognition using OpenCV and MediaPipe.

## Features

- ✅ **Real-time Face Detection** - MediaPipe BlazeFace model
- ✅ **Face Registration** - Auto-captures 100 samples for accuracy
- ✅ **Face Recognition** - Dual matching algorithms (histogram + structural similarity)
- ✅ **Multi-person Support** - Register unlimited people
- ✅ **Quality Checks** - Face size validation during registration
- ✅ **Logging** - Detailed registration logs
- ✅ **Cross-platform** - Works on Windows and Raspberry Pi

## Quick Start

### 1. Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/face-recognition-system.git
cd face-recognition-system
```

### 2. Setup Environment

```bash
# Windows (PowerShell)
python -m venv face_env
.\face_env\Scripts\Activate.ps1
pip install -r requirements.txt

# Linux/Raspberry Pi
python3 -m venv face_env
source face_env/bin/activate
pip install -r requirements.txt
```

### 3. Download Model

```bash
# Windows
Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite" -OutFile "models\blaze_face_short_range.tflite"

# Linux/Pi
wget -O models/blaze_face_short_range.tflite "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
```

### 4. Run

```bash
# Windows
.\scripts\run-check.ps1      # Verify setup
.\scripts\run-register.ps1   # Register face
.\scripts\run-recognize.ps1  # Start recognition

# Linux/Pi (use python3 directly)
python3 detect_face.py
python3 register_face.py
python3 recognize_face.py
```

## Project Structure

```
face_system/
├── detect_face.py          # Face detection
├── register_face.py        # Face registration
├── recognize_face.py       # Face recognition
├── requirements.txt        # Dependencies
├── scripts/               # Runner scripts (Windows)
├── utils/                 # Utilities
├── models/                # AI models (download required)
├── encodings/             # Face database (gitignored)
└── logs/                  # Registration logs (gitignored)
```

## Usage

### Check Setup

```bash
.\scripts\run-check.ps1  # Windows
python3 utils/check_setup.py  # Linux/Pi
```

### Register New Person

```bash
.\scripts\run-register.ps1  # Windows
python3 register_face.py  # Linux/Pi
```

- Enter person's name
- Position face in frame
- Auto-captures 100 samples
- Press **'s'** to save

### Run Recognition

```bash
.\scripts\run-recognize.ps1  # Windows
python3 recognize_face.py  # Linux/Pi
```

- Green box = recognized
- Red box = unknown
- Shows confidence scores
- Press **ESC** to exit

### List Registered People

```bash
.\scripts\run-list.ps1  # Windows
python3 utils/list_faces.py  # Linux/Pi
```

## Configuration

### Adjust Recognition Threshold

Edit `recognize_face.py`, line ~95:

```python
threshold = 0.5  # Lower = stricter, Higher = lenient
```

### Change Auto-capture Speed

Edit `register_face.py`, line ~66:

```python
if time_since_last > 0.3:  # Seconds between captures
```

## Requirements

- Python 3.9+
- Webcam or camera module
- 2GB+ RAM (recommended)

## Dependencies

- opencv-python
- mediapipe
- numpy
- pillow

## Troubleshooting

| Issue              | Solution                                         |
| ------------------ | ------------------------------------------------ |
| Camera not opening | Try camera index 1 or 2 in `cv2.VideoCapture(0)` |
| Low FPS on Pi      | Reduce resolution or process every Nth frame     |
| Poor accuracy      | Re-register with better lighting, more samples   |
| Module not found   | Ensure virtual environment is activated          |

## License

MIT License - See LICENSE file for details

## Contributing

Pull requests welcome! Please test on both Windows and Raspberry Pi.

## Author

Created for Raspberry Pi face recognition projects.

## Acknowledgments

- MediaPipe by Google
- OpenCV community
- Face recognition research community
