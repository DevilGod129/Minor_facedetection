# 🏥 Face Recognition Medication System

A real-time face recognition system designed for Raspberry Pi that identifies patients and displays their medication schedules. Optimized for low-resource environments with efficient face matching algorithms.

## ✨ Features

- **Real-time Face Recognition**: Identify patients using webcam with Haar Cascade detection
- **Medication Management**: Store and display patient medication schedules with dosage and timing
- **Photo Logging**: Automatically capture photos when patients are recognized
- **Performance Optimized**: Tuned for Raspberry Pi 3B with frame skipping and optimized algorithms
- **Data Augmentation**: Improve recognition accuracy with brightness, rotation, and noise variations
- **Web Dashboard**: Flask-based web interface for viewing logs and statistics
- **Configurable Profiles**: Hardware-specific profiles (Raspberry Pi 3B, desktop, etc.)

## 📋 Requirements

### Hardware

- **Raspberry Pi 3B** (or compatible device)
- **Webcam** (USB or Pi Camera)
- Minimum 1GB RAM recommended

### Software

- Python 3.7+
- OpenCV 4.x
- NumPy
- Flask (for web dashboard)
- scikit-image (for SSIM matching)

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone https://github.com/DevilGod129/Minor_facedetection.git
cd face_system

# Create virtual environment
python -m venv face_env
source face_env/bin/activate  # On Windows: face_env\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Register a Patient

```bash
# Register a new patient face
python register_face.py
# Follow prompts to capture face samples

# Add medication for the patient
python utils/add_medication.py
```

### 3. Run Recognition

```bash
# Start face recognition
python recognize_face.py

# Or use PowerShell scripts (Windows)
.\scripts\run-recognize.ps1
```

### 4. View Dashboard (Optional)

```bash
# Start web dashboard
python web_dashboard.py
# Open browser to http://localhost:5000
```

## 📁 Project Structure

```
face_system/
├── recognize_face.py          # Main recognition script
├── register_face.py           # Patient registration
├── detect_face.py             # Face detection test
├── web_dashboard.py           # Web dashboard
├── patient_medications.json   # Medication database
│
├── config/
│   ├── config_loader.py       # Configuration manager
│   └── pi_settings.json       # Hardware profiles
│
├── utils/
│   ├── api_client.py          # Medication service
│   ├── data_augmentation.py   # Data augmentation
│   ├── face_aligner.py        # Face alignment
│   ├── blaze_detector.py      # BlazeFace detector
│   ├── add_medication.py      # Add medications CLI
│   ├── list_faces.py          # List registered faces
│   └── check_setup.py         # System verification
│
├── scripts/
│   ├── run-recognize.ps1      # Run recognition
│   ├── run-register.ps1       # Run registration
│   ├── run-dashboard.ps1      # Run web dashboard
│   └── run-detect.ps1         # Run face detection
│
├── logs/                      # Recognition logs
├── captures/                  # Patient photos
├── encodings/                 # Face encodings
├── templates/                 # Web templates
└── models/                    # ML models
```

## ⚙️ Configuration

The system uses profile-based configuration in `config/pi_settings.json`:

### Raspberry Pi 3B Profile

```json
{
  "camera": {
    "width": 640,
    "height": 480,
    "fps": 15
  },
  "matching": {
    "confidence_threshold": 0.3,
    "histogram_weight": 0.3,
    "ssim_weight": 0.7
  },
  "performance": {
    "frame_skip_rate": 2,
    "max_concurrent_faces": 1
  }
}
```

Change profile by editing `config_loader.py`:

```python
ACTIVE_PROFILE = "raspberry_pi_3b"  # or "desktop", "laptop"
```

## 🔧 Usage

### Register a Patient

```bash
python register_face.py
```

- Enter patient name
- Position face clearly in frame
- System auto-captures 100 samples
- Optional: Enable data augmentation for better accuracy

### Add Medications

```bash
python utils/add_medication.py
```

- Enter patient name
- Add medication details (name, dosage, times, instructions)

### Run Recognition

```bash
python recognize_face.py
```

- Recognizes registered patients in real-time
- Displays medication schedule on screen
- Logs recognition events to `logs/medication_log_YYYYMMDD.txt`
- Saves photos to `captures/`
- Press ESC to exit

### View System Status

```bash
python utils/check_setup.py    # Verify system configuration
python utils/list_faces.py      # List registered patients
```

## 📊 Face Matching Algorithms

The system uses a hybrid approach:

1. **Histogram Matching (30% weight)**
   - Color-based comparison using 16x16x16 bins
   - Correlation + Bhattacharyya distance
   - Good for lighting variations

2. **SSIM - Structural Similarity (70% weight)**
   - Grayscale structure comparison
   - Robust to lighting changes
   - Higher weight for accuracy

Combined score must exceed `confidence_threshold` (default: 0.30) for recognition.

## 🎯 Performance Tips

### For Raspberry Pi 3B:

- Use `raspberry_pi_3b` profile (640x480, 15 FPS)
- Enable frame skipping (`frame_skip_rate: 2`)
- Disable GUI if running headless
- Register 100 samples per patient
- Use data augmentation during registration

### For Desktop:

- Use `desktop` profile (1280x720, 30 FPS)
- Disable frame skipping
- Higher resolution for better accuracy

## 📝 Logs

Recognition events are logged to `logs/medication_log_YYYYMMDD.txt`:

```
================================================================================
Timestamp: 2026-01-23 20:32:10
Patient: John Doe
Confidence: 31.76%
Medications (2):
  1. Aspirin - 100mg
     Times: 08:00, 20:00
     Instructions: Take with food
  2. Vitamin D - 1 capsule
     Times: 12:00
================================================================================
```

## 🌐 Web Dashboard

Access at `http://localhost:5000`:

- View today's/weekly statistics
- Recent recognition logs
- Patient medication schedules
- System status
- Recent captured photos

## 🐛 Troubleshooting

### Low Recognition Confidence

- Re-register patient with better lighting
- Enable data augmentation
- Increase sample count during registration
- Adjust `confidence_threshold` in config

### Camera Not Found

```bash
python detect_face.py  # Test camera detection
```

### Low FPS on Pi 3B

- Enable frame skipping (`frame_skip_rate: 2` or higher)
- Reduce resolution (640x480)
- Disable performance monitoring
- Limit to 1 concurrent face

### Import Errors

```bash
pip install -r requirements.txt --upgrade
```

## 🔐 Security Notes

- Change Flask `SECRET_KEY` in production
- Secure medication database file permissions
- Implement user authentication for web dashboard
- Regular backups of encodings and logs

## 📄 License

This project is for educational purposes. Ensure compliance with privacy regulations when deploying in production environments.

## 🤝 Contributing

Contributions welcome! Please:

1. Fork the repository
2. Create a feature branch
3. Test on Raspberry Pi 3B
4. Submit pull request

## 📧 Support

For issues or questions:

- Open GitHub issue
- Check existing documentation
- Review configuration settings

## 🔄 Version History

- **v2.0** - Optimized for Pi 3B, removed dead code, performance monitoring
- **v1.5** - Added data augmentation, web dashboard
- **v1.0** - Initial release with basic recognition

---

**Note**: This system is designed for controlled environments. Accuracy may vary with lighting conditions, face angles, and camera quality. Regular re-registration recommended for best results.
