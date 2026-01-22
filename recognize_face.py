import cv2
import pickle
import numpy as np
import os
import sys
import traceback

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
                
                # Draw rectangle
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                
                # Display name and confidence
                label = f"{best_match} ({best_similarity:.2f})"
                cv2.putText(frame, label, (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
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
