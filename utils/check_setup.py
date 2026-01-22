import sys, os

print("Python:", sys.executable)

# Check core imports
errors = []
try:
    import numpy as np
    print("✓ numpy OK")
except Exception as e:
    errors.append(f"numpy: {e}")

try:
    import cv2
    print("✓ opencv-python (cv2) OK")
except Exception as e:
    errors.append(f"opencv-python: {e}")

try:
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision
    print("✓ mediapipe OK")
except Exception as e:
    errors.append(f"mediapipe: {e}")

# Check model presence
model_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'blaze_face_short_range.tflite')
if os.path.exists(model_path):
    print("✓ BlazeFace model found:", model_path)
else:
    print("! BlazeFace model missing:", model_path)

# Check medication database
medication_db_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'patient_medications.json')
if os.path.exists(medication_db_path):
    print("✓ Medication database found:", medication_db_path)
    try:
        import json
        with open(medication_db_path, 'r', encoding='utf-8') as f:
            med_data = json.load(f)
            med_data.pop("_template", None)  # Remove template
            patient_count = len(med_data)
            print(f"  → {patient_count} patient medication(s) registered")
    except Exception as e:
        print(f"  ⚠️ Warning: Could not read medication database: {e}")
else:
    print("⚠️ Medication database not found:", medication_db_path)
    print("   Run 'python utils/add_medication.py' to create it")

if errors:
    print("\nModule check failed:")
    for err in errors:
        print(" -", err)
    sys.exit(1)
else:
    print("\nAll required modules present.")
