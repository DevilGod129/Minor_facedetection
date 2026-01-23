import cv2
import pickle
import numpy as np
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path

# Import medication service
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'utils'))
from api_client import MedicationService

try:
    # Load known faces
    known_names = []
    known_faces = []
    
    encodings_file = "encodings/face_encodings.pkl"
    
    if not os.path.exists(encodings_file):
        print(f"Error: Encodings file not found at {encodings_file}")
        print("Please run register_face.py first to register faces.")
        sys.exit(1)
    
    try:
        with open(encodings_file, "rb") as f:
            while True:
                try:
                    data = pickle.load(f)
                    known_names.append(data["name"])
                    known_faces.append(data["faces"])
                except EOFError:
                    break
    except Exception as e:
        print(f"Error: Failed to load encodings: {e}")
        sys.exit(1)
    
    if not known_names:
        print("Error: No registered faces found!")
        print("Please run register_face.py first to register faces.")
        sys.exit(1)
    
    print(f"Loaded {len(known_names)} registered face(s): {', '.join(known_names)}")
    
    # Initialize medication service
    medication_service = MedicationService(source="local")
    print("Medication service initialized.")
    
    # Track last logged time for each patient (cooldown mechanism)
    last_logged = {}  # {patient_name: datetime}
    COOLDOWN_SECONDS = 60  
    
    # Setup medication log
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    today = datetime.now().strftime("%Y%m%d")
    medication_log_file = log_dir / f"medication_log_{today}.txt"
    
    # Setup captures directory for patient photos
    captures_dir = Path("captures")
    captures_dir.mkdir(exist_ok=True)
    
    def log_medication_event(patient_name, confidence, medications):
        """Log medication recognition event."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(medication_log_file, 'a', encoding='utf-8') as log:
            log.write(f"\n{'='*80}\n")
            log.write(f"Timestamp: {timestamp}\n")
            log.write(f"Patient: {patient_name}\n")
            log.write(f"Confidence: {confidence:.2%}\n")
            if medications:
                log.write(f"Medications ({len(medications)}):")
                for i, med in enumerate(medications, 1):
                    log.write(f"\n  {i}. {med['pill_name']} - {med['dosage']}")
                    log.write(f"\n     Times: {', '.join(med['times'])}")
                    if 'instructions' in med and med['instructions']:
                        log.write(f"\n     Instructions: {med['instructions']}")
                log.write("\n")
            else:
                log.write("Medications: Not found in database\n")
            log.write(f"{'='*80}\n")
    
    print(f"Medication logs will be saved to: {medication_log_file}")
    
    # Initialize camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open camera")
        sys.exit(1)
    
    # Load Haar Cascade for face detection
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    
    print("Starting face recognition (IMPROVED ACCURACY)...")
    print("Press ESC to exit")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to read frame from camera")
            break
        
        frame_count += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        # Display info
        cv2.putText(frame, f"Registered: {len(known_names)} | Frame: {frame_count}", 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        if len(faces) > 0:
            for (x, y, w, h) in faces:
                # Extract face ROI with padding
                pad = 10
                face_roi = frame[max(0, y-pad):min(frame.shape[0], y+h+pad), 
                                max(0, x-pad):min(frame.shape[1], x+w+pad)]
                
                # Improved matching with multiple metrics
                best_match = "Unknown"
                best_similarity = 0
                
                for idx, known_face_list in enumerate(known_faces):
                    scores = []
                    
                    for known_face_data in known_face_list:
                        known_face_roi = known_face_data['face']
                        
                        # Resize for comparison
                        known_resized = cv2.resize(known_face_roi, (face_roi.shape[1], face_roi.shape[0]))
                        
                        # Method 1: Histogram correlation (color)
                        hist_current = cv2.calcHist([face_roi], [0, 1, 2], None, [8, 8, 8],
                                                   [0, 256, 0, 256, 0, 256])
                        hist_known = cv2.calcHist([known_resized], [0, 1, 2], None, [8, 8, 8],
                                                 [0, 256, 0, 256, 0, 256])
                        
                        hist_current = cv2.normalize(hist_current, hist_current).flatten()
                        hist_known = cv2.normalize(hist_known, hist_known).flatten()
                        
                        hist_score = cv2.compareHist(hist_current, hist_known, cv2.HISTCMP_CORREL)
                        
                        # Method 2: Structural similarity (grayscale)
                        gray_current = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                        gray_known = cv2.cvtColor(known_resized, cv2.COLOR_BGR2GRAY)
                        
                        # Normalize sizes
                        size = (100, 100)
                        gray_current = cv2.resize(gray_current, size)
                        gray_known = cv2.resize(gray_known, size)
                        
                        # Calculate MSE (lower is better, invert for scoring)
                        mse = np.mean((gray_current.astype(float) - gray_known.astype(float)) ** 2)
                        struct_score = 1.0 / (1.0 + mse / 1000.0)
                        
                        # Combined score (weighted average)
                        combined = (hist_score * 0.7) + (struct_score * 0.3)
                        scores.append(combined)
                    
                    # Average score for this person
                    avg_score = np.mean(scores) if scores else 0
                    
                    if avg_score > best_similarity:
                        best_similarity = avg_score
                        best_match = known_names[idx]
                
                # Stricter threshold for better accuracy
                threshold = 0.5  # Increased from 0.4
                
                if best_similarity < threshold:
                    best_match = "Unknown"
                    color = (0, 0, 255)  # Red
                else:
                    color = (0, 255, 0)  # Green
                    
                    # Check cooldown period before logging
                    current_time = datetime.now()
                    should_log = True
                    
                    if best_match in last_logged:
                        time_since_last_log = (current_time - last_logged[best_match]).total_seconds()
                        should_log = time_since_last_log >= COOLDOWN_SECONDS
                    
                    # Get all medications for the patient
                    medications = medication_service.get_medications(best_match)
                    
                    # Log the event and capture photo (if cooldown passed)
                    if should_log:
                        log_medication_event(best_match, best_similarity, medications)
                        last_logged[best_match] = current_time
                        
                        # Capture photo
                        timestamp_str = current_time.strftime("%Y%m%d_%H%M%S")
                        photo_filename = captures_dir / f"{best_match.replace(' ', '_')}_{timestamp_str}.jpg"
                        cv2.imwrite(str(photo_filename), frame)
                        
                        # Print to console
                        print(f"\n✅ Patient recognized: {best_match} (Confidence: {best_similarity:.2%})")
                        print(f"   📸 Photo saved: {photo_filename.name}")
                        if medications:
                            for i, med in enumerate(medications, 1):
                                print(f"   💊 Medication {i}: {med['pill_name']} - {med['dosage']}")
                                print(f"      ⏰ Times: {', '.join(med['times'])}")
                                if 'instructions' in med and med['instructions']:
                                    print(f"      📋 Instructions: {med['instructions']}")
                        else:
                            print(f"   ⚠️  No medication found for {best_match}")
                
                # Draw rectangle
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                
                # Display name and confidence on video
                label = f"{best_match} ({best_similarity:.2f})"
                cv2.putText(frame, label, (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
                
                # Display medication info on video overlay (if recognized)
                if best_similarity >= threshold:
                    medications = medication_service.get_medications(best_match)
                    if medications:
                        # Draw semi-transparent background for medication info
                        overlay_y = y + h + 10
                        line_height = 25
                        
                        for i, med in enumerate(medications[:3]):  # Show max 3 medications
                            # Medication name and dosage
                            med_text = f"{med['pill_name']} - {med['dosage']}"
                            cv2.putText(frame, med_text, (x, overlay_y + i * line_height),
                                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                        
                        # Show times on next line
                        if medications:
                            current_med = medication_service.get_current_medication(best_match)
                            if current_med:
                                times_text = f"Times: {', '.join(current_med['times'])}"
                                cv2.putText(frame, times_text, (x, overlay_y + len(medications[:3]) * line_height),
                                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        
        # Show frame
        cv2.imshow("Face Recognition - Press ESC to exit", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("Face recognition stopped.")

except KeyboardInterrupt:
    print("\nRecognition interrupted by user.")
    sys.exit(0)
except Exception as e:
    print(f"Fatal error: {e}")
    traceback.print_exc()
    sys.exit(1)
