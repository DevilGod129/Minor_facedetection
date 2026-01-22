import cv2
import os
import pickle
import numpy as np
import sys
import traceback
from datetime import datetime

try:
    # Input validation
    name = input("Enter person name: ").strip()
    if not name:
        print("Error: Name cannot be empty!")
        sys.exit(1)

    # Initialize camera
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open camera")
        sys.exit(1)

    # Create logs directory
    os.makedirs("logs", exist_ok=True)
    log_file = f"logs/registration_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    
    with open(log_file, "w") as log:
        log.write(f"Registration Log\n")
        log.write(f"Person: {name}\n")
        log.write(f"Started: {datetime.now()}\n")
        log.write("=" * 50 + "\n")

    encodings = []
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    print(f"Registering face for: {name}")
    print("Press 's' to save face, 'q' to quit")
    print("Position your face clearly in the frame...")
    print("TIP: Auto-captures samples - move head slightly for variety!")

    capture_count = 0
    last_capture_time = datetime.now()

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to read frame from camera")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        # Instructions overlay
        cv2.putText(frame, "Press 's' to save | 'q' to quit", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(frame, f"Samples: {capture_count}/100 (auto)", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if len(faces) > 0:
            # Get the largest face
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            
            # Extract face ROI with quality check
            face_roi = frame[y:y+h, x:x+w]
            
            # Auto-capture every 0.3 seconds (for variety)
            time_since_last = (datetime.now() - last_capture_time).total_seconds()
            if time_since_last > 0.3 and capture_count < 100:
                encodings.append({
                    'face': face_roi.copy(),
                    'timestamp': capture_count,
                    'size': (w, h)
                })
                capture_count += 1
                last_capture_time = datetime.now()
            
            # Draw rectangle
            color = (0, 255, 0) if capture_count > 20 else (0, 165, 255)
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            
            # Quality indicator
            quality = "Good" if w > 150 and h > 150 else "Move closer"
            cv2.putText(frame, quality, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        else:
            cv2.putText(frame, "No face detected", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # Display frame
        cv2.imshow("Register Face - Press 's' to save or 'q' to quit", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord('s'):
            if encodings:
                break
            else:
                print("Error: No face detected to save!")
        elif key == ord('q'):
            print("Registration cancelled.")
            cap.release()
            cv2.destroyAllWindows()
            sys.exit(0)

    cap.release()
    cv2.destroyAllWindows()

    if not encodings:
        print("Error: No faces were captured!")
        sys.exit(1)

    # Save encoding
    os.makedirs("encodings", exist_ok=True)
    
    data = {"name": name, "faces": encodings}
    
    # Append to pickle file
    try:
        with open("encodings/face_encodings.pkl", "ab") as f:
            pickle.dump(data, f)
        
        # Log success
        with open(log_file, "a") as log:
            log.write(f"Completed: {datetime.now()}\n")
            log.write(f"Total samples: {len(encodings)}\n")
            log.write("Registration successful!\n")
        
        print(f"✓ Face registered successfully! ({len(encodings)} samples saved)")
        print(f"  Log saved to: {log_file}")
    except Exception as e:
        print(f"Error: Failed to save encoding: {e}")
        sys.exit(1)

except KeyboardInterrupt:
    print("\nRegistration interrupted by user.")
    sys.exit(0)
except Exception as e:
    print(f"Fatal error: {e}")
    traceback.print_exc()
    sys.exit(1)
