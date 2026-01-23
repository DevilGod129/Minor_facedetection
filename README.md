# Face Recognition Medication Tracking System

A comprehensive face recognition system with integrated medication management for healthcare facilities, featuring real-time patient identification, multi-medication tracking, automated logging, photo capture, and web-based monitoring dashboard.

## Features

### 🎯 Core Face Recognition

- ✅ **Configurable Profiles** - Pi 3B/4/Desktop profiles via config/pi_settings.json
- ✅ **Optimized Face Registration** - Auto-captures ~35 high-quality samples with blur/lighting/size checks
- ✅ **Face Recognition** - Multi-metric matcher (histogram + SSIM + optional landmarks)
- ✅ **Frame Skipping & Low-Res** - Tunable frame-skip and 320x240 defaults for Pi
- ✅ **Quality Checks** - During registration to keep only sharp, well-lit faces
- ✅ **Confidence Threshold** - Config-driven with color-coded feedback

### 💊 Medication Management

- ✅ **Multi-Medication Support** - Unlimited medications per patient
- ✅ **Medication Database** - Local JSON storage with easy management
- ✅ **Scheduled Times** - Multiple dosage times per medication
- ✅ **Visual Overlay** - Medications displayed on video feed
- ✅ **Time-Based Selection** - Smart medication prioritization
- ✅ **Instructions Support** - Optional notes for each medication

### 📊 Logging & Monitoring

- ✅ **Smart Logging** - Configured cooldown prevents spam
- ✅ **Detailed Logs** - Timestamp, confidence, medication details
- ✅ **Photo Capture** - Automatic snapshot on patient recognition
- ✅ **Daily/Weekly Reports** - Comprehensive visit statistics
- ✅ **CSV Export** - Export reports for external analysis

### 🌐 Web Dashboard

- ✅ **Real-time Statistics** - Today's visits and patient counts
- ✅ **System Status** - Monitor all system components
- ✅ **Patient Medications** - View all registered medications
- ✅ **Recent Activity** - Last 10 recognition events
- ✅ **Weekly Trends** - 7-day visual chart
- ✅ **Photo Gallery** - Recent captured patient photos
- ✅ **Auto-refresh** - Updates every 30 seconds
- ✅ **Responsive Design** - Works on phones, tablets, computers

### 🔧 Utilities

- ✅ **Setup Validation** - Verify all dependencies and databases
- ✅ **Cross-platform** - Works on Windows and Raspberry Pi
- ✅ **PowerShell Scripts** - Easy launchers for all features
- ✅ **API-Ready Architecture** - Future remote server integration
- ✅ **Medication Caching** - In-memory cache with file change detection
- ✅ **Optional Landmarks** - MediaPipe Face Mesh geometric matching (configurable)

## Quick Start

### 1. Clone Repository

```bash
git clone https://github.com/DevilGod129/Minor_facedetection.git
cd Minor_facedetection/face_system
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

### 4. Verify Setup

```bash
# Windows
.\scripts\run-check.ps1

# Linux/Pi
python3 utils/check_setup.py
```

### 5. Register Patients (quality-gated, ~35 samples)

```bash
# Windows
.\scripts\run-register.ps1

# Linux/Pi
python3 register_face.py
```

### 6. Add Medications

```bash
# Windows
.\scripts\run-add-medication.ps1

# Linux/Pi
python3 utils/add_medication.py
```

### 7. Start Recognition (frame-skip + multi-metric matching)

```bash
# Windows
.\scripts\run-recognize.ps1

# Linux/Pi
python3 recognize_face.py
```

### 8. Launch Web Dashboard (Optional)

```bash
# Windows
.\scripts\run-dashboard.ps1

# Linux/Pi
python3 web_dashboard.py
```

Access at: `http://localhost:5000` or `http://<device-ip>:5000`

## Project Structure

```
face_system/
├── detect_face.py              # Face detection demo
├── register_face.py            # Patient face registration
├── recognize_face.py           # Face recognition with medication tracking
├── web_dashboard.py            # Web-based monitoring dashboard
├── patient_medications.json    # Medication database (JSON)
├── requirements.txt            # Python dependencies
├── scripts/                    # PowerShell launcher scripts (Windows)
│   ├── run-check.ps1
│   ├── run-register.ps1
│   ├── run-recognize.ps1
│   ├── run-detect.ps1
│   ├── run-list.ps1
│   ├── run-add-medication.ps1
│   ├── run-dashboard.ps1
│   ├── run-reports-daily.ps1
│   └── run-reports-weekly.ps1
├── utils/                      # Utility modules
│   ├── api_client.py          # Medication service (local/API)
│   ├── add_medication.py      # Medication management CLI
│   ├── reports.py             # Statistics & report generator
│   ├── check_setup.py         # System validation
│   └── list_faces.py          # List registered patients
├── templates/                  # Web dashboard templates
│   └── dashboard.html
├── models/                     # AI models (download required)
│   └── blaze_face_short_range.tflite
├── encodings/                  # Face database (auto-created, gitignored)
├── logs/                       # Event logs (auto-created, gitignored)
│   └── medication_log_YYYYMMDD.txt
└── captures/                   # Patient photos (auto-created, gitignored)
    └── PatientName_YYYYMMDD_HHMMSS.jpg
```

## Usage

### 1. System Validation

```bash
# Windows
.\scripts\run-check.ps1

# Linux/Pi
python3 utils/check_setup.py
```

Checks:

- Python packages installed
- BlazeFace model present
- Medication database exists
- Registered face count

### 2. Register New Patient (quality enforced)

```bash
# Windows
.\scripts\run-register.ps1

# Linux/Pi
python3 register_face.py
```

Process:

- Enter patient's name
- Position face in frame
- Auto-captures up to the configured max (default 35) with blur/lighting/size validation
- Press **'s'** to save or **'q'** to cancel

### 3. Add Patient Medications

```bash
# Windows
.\scripts\run-add-medication.ps1

# Linux/Pi
python3 utils/add_medication.py
```

Options:

- **Add medication** - Enter pill name, dosage, times, instructions
- **List medications** - View all patient medications
- **Delete medication** - Remove specific medication or all for patient

Example:

```
Enter patient name: John Doe
Enter pill name: Aspirin
Enter dosage: 500mg
Enter times: 08:00,14:00,20:00
Enter instructions: Take with food
```

### 4. Run Face Recognition (optimized)

```bash
# Windows
.\scripts\run-recognize.ps1

# Linux/Pi
python3 recognize_face.py
```

Features:

- Green box = recognized patient; red box = unknown
- Multi-metric match: histogram + SSIM (+ optional landmarks if enabled)
- Frame skipping and low-res camera defaults for Pi
- Medications shown on video overlay; console prints full details
- Cooldown-controlled logging and photo capture
- Press **ESC** to exit

Console Output Example:

```
✅ Patient recognized: John Doe (Confidence: 78%)
   📸 Photo saved: John_Doe_20260123_143045.jpg
   💊 Medication 1: Aspirin - 500mg
      ⏰ Times: 08:00, 14:00, 20:00
      📋 Instructions: Take with food
```

### 5. View Reports

**Daily Report:**

```bash
# Windows
.\scripts\run-reports-daily.ps1

# Linux/Pi
python3 utils/reports.py --daily
```

Shows:

- Total recognitions
- Unique patients
- First/last visit times per patient
- Average confidence scores
- Medications for each patient

**Weekly Report:**

```bash
# Windows
.\scripts\run-reports-weekly.ps1

# Linux/Pi
python3 utils/reports.py --weekly
```

Shows:

- 7-day trend chart
- Total recognitions per day
- Patient activity summary
- Days active per patient

**Export to CSV:**

```bash
python3 utils/reports.py --export report_20260123.csv
```

### 6. Web Dashboard

```bash
# Windows
.\scripts\run-dashboard.ps1

# Linux/Pi
python3 web_dashboard.py
```

Access Dashboard:

- Local: `http://localhost:5000`
- Network: `http://<device-ip>:5000`
- From phone/tablet on same WiFi

Dashboard Features:

- 📊 **Today's Statistics** - Real-time visit counts
- ⚙️ **System Status** - Database and service health
- 💊 **Patient Medications** - Complete medication list
- 🕐 **Recent Activity** - Last 10 recognition events
- 📈 **Weekly Chart** - 7-day visual trend
- 📸 **Photo Gallery** - Recently captured patient photos
- Auto-refreshes every 30 seconds

### 7. List Registered Patients

```bash
# Windows
.\scripts\run-list.ps1

# Linux/Pi
python3 utils/list_faces.py
```

## Configuration (profiles)

Primary settings live in [config/pi_settings.json](config/pi_settings.json). Choose `active_profile` (raspberry_pi_3b/raspberry_pi_4/desktop) and adjust:

- `camera`: width/height/fps/buffer_size
- `performance`: frame_skip_rate, enable_gui
- `registration`: max_samples (default 35), capture_interval, min_face_size, blur_threshold, brightness range
- `matching`: confidence_threshold, histogram/ssim/landmark weights, histogram_bins, sample_subset_size
- `logging`: recognition_cooldown, save_captures, performance_monitoring

Other common tweaks:

- Dashboard port: edit `web_dashboard.py` (app.run port)
- Medication DB path: update `utils/api_client.py` if you move patient_medications.json

## System Requirements

### Hardware

- **Camera**: Webcam or Raspberry Pi Camera Module
- **RAM**: 2GB+ recommended (1GB minimum)
- **Storage**: 500MB+ for system, logs grow over time
- **Network**: Optional, for web dashboard access

### Software

- **Python**: 3.9 or higher
- **Operating System**:
  - Windows 10/11
  - Raspberry Pi OS (Bullseye or later)
  - Linux (Ubuntu 20.04+)

## Dependencies

```txt
opencv-python==4.13.0.90    # Computer vision
mediapipe==0.10.31          # Face detection model
numpy==2.0.2                # Array operations
pillow>=10.0.0              # Image processing
flask>=3.0.0                # Web dashboard
```

Install all:

```bash
pip install -r requirements.txt
```

## Troubleshooting

| Issue                                | Solution                                                         |
| ------------------------------------ | ---------------------------------------------------------------- |
| Camera not opening                   | Try camera index 1 or 2: `cv2.VideoCapture(1)`                   |
| Low FPS on Raspberry Pi              | Reduce resolution or process every Nth frame                     |
| Poor recognition accuracy            | Re-register with better lighting, ensure 100 samples             |
| Module not found                     | Activate virtual environment first                               |
| "Medication database not found"      | Run `python utils/add_medication.py` to create                   |
| Web dashboard won't start            | Install Flask: `pip install flask`                               |
| Photos not saving                    | Check `captures/` directory exists and has write permissions     |
| High visit counts in reports         | Normal if patient in front of camera long time (60 sec cooldown) |
| Import errors in IDE                 | Ignore - runtime adds utils/ to path dynamically                 |
| Dashboard shows "Error loading data" | Ensure recognition ran at least once to create logs              |

## Advanced Features

### Remote Medication Management (Future)

The system is designed for easy remote management:

**Option 1: Web API on Raspberry Pi**

- Add Flask routes for medication CRUD
- Access from any device on network
- No cloud dependency

**Option 2: Cloud Database Sync**

- Integrate Firebase/MongoDB Atlas
- Update medications from anywhere
- Automatic backups

**Option 3: File Sync**

- Use Dropbox/Google Drive sync
- Edit `patient_medications.json` remotely
- Auto-syncs to Pi

To enable API mode (future):

```python
medication_service = MedicationService(source="api",
                                      config={'api_url': 'http://server:5000/api'})
```

### Custom Medication Times

Supports any time format:

```json
{
  "times": ["06:00", "12:30", "18:45", "23:00"]
}
```

### Multi-language Support

Medication instructions support any language:

```json
{
  "instructions": "भोजन के साथ लें" // Hindi
}
```

### Batch Operations

Add multiple medications at once by editing JSON directly:

```json
{
  "John Doe": {
    "medications": [
      {
        "pill_name": "Aspirin",
        "dosage": "500mg",
        "times": ["08:00", "20:00"]
      },
      { "pill_name": "Vitamin D", "dosage": "1000 IU", "times": ["09:00"] },
      {
        "pill_name": "Metformin",
        "dosage": "850mg",
        "times": ["07:00", "19:00"]
      }
    ]
  }
}
```

## Data Privacy & Security

- ✅ All data stored locally by default
- ✅ No cloud uploads without explicit configuration
- ✅ Face encodings are mathematical representations, not photos
- ✅ Captured photos stored locally in `captures/` directory
- ✅ Web dashboard only accessible on local network by default
- ⚠️ For production: Change Flask secret key in `web_dashboard.py`
- ⚠️ For internet access: Use VPN (Tailscale/WireGuard) or proper authentication

## Performance Optimization

### Raspberry Pi

```python
# Reduce resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)

# Process every Nth frame
if frame_count % 3 == 0:  # Process every 3rd frame
    # Recognition code here
```

### High Traffic Environments

- Increase cooldown to 300+ seconds
- Disable photo capture for recognized patients
- Use database instead of JSON file
- Run face detection on separate thread

## Use Cases

- 🏥 **Healthcare Facilities** - Patient identification and medication tracking
- 🏠 **Elder Care Homes** - Monitor medication compliance and visit times
- 🏢 **Hospitals** - Ward patient monitoring and medication dispensing
- 🔬 **Clinical Trials** - Participant tracking and medication adherence
- 🏫 **School Clinics** - Student medication management
- 🏡 **Home Care** - Family member medication reminders

## Screenshots

### Face Recognition with Medication Overlay

- Patient name with confidence score
- Medication details displayed on video
- Green bounding box for recognized patients

### Web Dashboard

- Real-time statistics
- Weekly trend charts
- Patient medication list
- Recent activity feed
- Photo gallery

## File Size Management

Logs and photos grow over time. To manage:

```bash
# Archive old logs (Windows)
Compress-Archive -Path logs\medication_log_202601*.txt -DestinationPath logs\archive_jan2026.zip

# Delete old captures (keep last 7 days)
Get-ChildItem captures\*.jpg | Where-Object {$_.LastWriteTime -lt (Get-Date).AddDays(-7)} | Remove-Item

# Linux/Pi
tar -czf logs/archive_jan2026.tar.gz logs/medication_log_202601*.txt
find captures/ -name "*.jpg" -mtime +7 -delete
```

## API Documentation

### MedicationService Methods

```python
from utils.api_client import MedicationService

service = MedicationService(source="local")

# Get all medications for a patient
meds = service.get_medications("John Doe")  # Returns list

# Get single medication (backward compatible)
med = service.get_medication("John Doe")  # Returns first med

# Get medication closest to current time
current = service.get_current_medication("John Doe")

# Format for display
formatted = service.format_medication_info(med)
all_formatted = service.format_all_medications(meds)

# Reload database
service.reload()
```

## Contributing

Contributions welcome! Areas for improvement:

- [ ] Sound alerts on patient recognition
- [ ] Email/SMS notifications
- [ ] Barcode scanning for medication verification
- [ ] Mobile app for remote monitoring
- [ ] Multi-language web dashboard
- [ ] Voice announcements (text-to-speech)
- [ ] Integration with electronic health records (EHR)
- [ ] Facial mask detection compatibility

Please test on both Windows and Raspberry Pi before submitting PRs.

## License

MIT License - See LICENSE file for details.

## Acknowledgments

- **MediaPipe** by Google - BlazeFace model for face detection
- **OpenCV** community - Computer vision library
- **Flask** - Web framework for dashboard
- Face recognition research community
- Healthcare IT professionals for use case insights

## Author

Created by [@DevilGod129](https://github.com/DevilGod129) for healthcare face recognition and medication tracking.

## Repository

[https://github.com/DevilGod129/Minor_facedetection](https://github.com/DevilGod129/Minor_facedetection)

## Support

For issues, questions, or feature requests:

- Open an issue on GitHub
- Check existing issues for solutions
- Review troubleshooting section

## Changelog

### Version 2.0 (January 2026)

- ✅ Multi-medication support
- ✅ Visual medication overlay on video
- ✅ Automatic photo capture
- ✅ Web dashboard with real-time monitoring
- ✅ Daily/weekly statistical reports
- ✅ CSV export functionality
- ✅ Enhanced logging with 60-second cooldown
- ✅ Backward compatibility with single-medication format

### Version 1.0

- ✅ Basic face recognition
- ✅ Face registration system
- ✅ Simple logging

---

**Note**: This system is designed for identification and tracking purposes. It should complement, not replace, professional medical oversight and proper medication administration protocols.
