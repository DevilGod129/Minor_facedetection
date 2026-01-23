import cv2
import pickle
import numpy as np
import os
import sys
import traceback
import time
import random
from datetime import datetime
from pathlib import Path
from skimage.metrics import structural_similarity as ssim

# Import medication service and configuration
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'utils'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'config'))
from utils.api_client import MedicationService
from config.config_loader import get_config

# Conditionally import landmark matcher
try:
    from utils.landmark_matcher import LandmarkMatcher
    LANDMARKS_AVAILABLE = True
except ImportError:
    LANDMARKS_AVAILABLE = False
    print("⚠️  Warning: MediaPipe landmark matching not available")

try:
    # Load configuration
    config = get_config()
    config.print_current_config()
    
    # Get configuration values
    cam_width = config.get('camera', 'width', 640)
    cam_height = config.get('camera', 'height', 480)
    cam_fps = config.get('camera', 'fps', 30)
    frame_skip_rate = config.get('performance', 'frame_skip_rate', 1)
    enable_gui = config.get('performance', 'enable_gui', True)
    confidence_threshold = config.get('matching', 'confidence_threshold', 0.50)
    histogram_weight = config.get('matching', 'histogram_weight', 0.35)
    ssim_weight = config.get('matching', 'ssim_weight', 0.40)
    landmark_weight = config.get('matching', 'landmark_weight', 0.25)
    histogram_bins = config.get('matching', 'histogram_bins', [8, 8, 8])
    use_landmarks = config.get('matching', 'use_landmarks', False)  # Not implemented yet
    sample_subset_size = config.get('matching', 'sample_subset_size', None)
    cooldown_seconds = config.get('logging', 'recognition_cooldown', 60)
    performance_monitoring = config.get('logging', 'performance_monitoring', False)

    # Enable landmarks only if available and configured
    use_landmarks = use_landmarks and LANDMARKS_AVAILABLE

    # Initialize landmark matcher if enabled
    landmark_matcher = None
    if use_landmarks:
        try:
            landmark_matcher = LandmarkMatcher(
                static_image_mode=False,
                max_num_faces=1,
                min_detection_confidence=0.5
            )
            print("✅ MediaPipe Face Mesh landmark matching enabled")
        except Exception as e:
            print(f"⚠️  Failed to initialize landmark matcher: {e}")
            use_landmarks = False
            landmark_weight = 0.0
    
    print(f"\nConfiguration loaded:")
    print(f"  Camera: {cam_width}x{cam_height} @ {cam_fps} FPS")
    print(f"  Frame skip: Process every {frame_skip_rate} frame(s)")
    if use_landmarks:
        print(f"  Matching weights: Hist={histogram_weight}, SSIM={ssim_weight}, Landmarks={landmark_weight}")
    else:
        print(f"  Matching weights: Hist={histogram_weight}, SSIM={ssim_weight}")
    print(f"  Confidence threshold: {confidence_threshold}")
    if sample_subset_size:
        print(f"  Sample subset: {sample_subset_size} per person")
    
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
    COOLDOWN_SECONDS = cooldown_seconds  
    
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
    
    # Initialize camera with optimized settings
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open camera")
        sys.exit(1)
    
    # Apply camera settings
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_height)
    cap.set(cv2.CAP_PROP_FPS, cam_fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # Minimize latency
    
    # Verify settings
    actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera initialized: {actual_width}x{actual_height}")
    
    # Load Haar Cascade for face detection
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )
    
    print("Starting face recognition (IMPROVED ACCURACY)...")
    print("Press ESC to exit")
    
    frame_count = 0
    processed_count = 0
    fps_start_time = time.time()
    fps_frame_count = 0
    current_fps = 0
    
    # For caching last detection results (frame skipping optimization)
    last_faces = []
    last_detection_frame = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Failed to read frame from camera")
            break
        
        frame_count += 1
        
        # Frame skipping optimization
        should_process = (frame_count % frame_skip_rate == 0)
        
        # Performance monitoring
        if performance_monitoring:
            fps_frame_count += 1
            elapsed = time.time() - fps_start_time
            if elapsed >= 1.0:
                current_fps = fps_frame_count / elapsed
                fps_frame_count = 0
                fps_start_time = time.time()
        
        # Process frame or reuse last detection
        if should_process:
            processed_count += 1
            process_start = time.time() if performance_monitoring else None
            
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, 1.3, 5)
            last_faces = faces
            last_detection_frame = frame_count
            
            if performance_monitoring and process_start:
                process_time = (time.time() - process_start) * 1000
        else:
            # Reuse last detection results
            faces = last_faces
        
        # Display info
        info_text = f"Registered: {len(known_names)} | Processed: {processed_count}/{frame_count}"
        if performance_monitoring and current_fps > 0:
            info_text += f" | FPS: {current_fps:.1f}"
        cv2.putText(frame, info_text, 
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        if len(faces) > 0:
            for (x, y, w, h) in faces:
                # Extract face ROI with padding
                pad = 10
                face_roi = frame[max(0, y-pad):min(frame.shape[0], y+h+pad), 
                                max(0, x-pad):min(frame.shape[1], x+w+pad)]
                
                # Improved matching with multiple metrics (SSIM + Histogram)
                best_match = "Unknown"
                best_similarity = 0
                
                # Face normalization preprocessing
                face_roi_normalized = cv2.resize(face_roi, (100, 100))
                face_roi_gray = cv2.cvtColor(face_roi_normalized, cv2.COLOR_BGR2GRAY)
                # Histogram equalization for lighting normalization
                face_roi_gray = cv2.equalizeHist(face_roi_gray)
                
                for idx, known_face_list in enumerate(known_faces):
                    scores = []
                    
                    # Sample subset optimization for speed
                    if sample_subset_size and len(known_face_list) > sample_subset_size:
                        # Randomly sample subset of encodings
                        sample_indices = random.sample(range(len(known_face_list)), sample_subset_size)
                        samples_to_process = [known_face_list[i] for i in sample_indices]
                    else:
                        samples_to_process = known_face_list
                    
                    for known_face_data in samples_to_process:
                        known_face_roi = known_face_data['face']
                        
                        # Normalize known face
                        known_normalized = cv2.resize(known_face_roi, (100, 100))
                        known_gray = cv2.cvtColor(known_normalized, cv2.COLOR_BGR2GRAY)
                        known_gray = cv2.equalizeHist(known_gray)
                        
                        # Method 1: Histogram correlation (color) - Configurable bins
                        hist_current = cv2.calcHist([face_roi_normalized], [0, 1, 2], None, histogram_bins,
                                                   [0, 256, 0, 256, 0, 256])
                        hist_known = cv2.calcHist([known_normalized], [0, 1, 2], None, histogram_bins,
                                                 [0, 256, 0, 256, 0, 256])
                        
                        hist_current = cv2.normalize(hist_current, hist_current).flatten()
                        hist_known = cv2.normalize(hist_known, hist_known).flatten()
                        
                        hist_score = cv2.compareHist(hist_current, hist_known, cv2.HISTCMP_CORREL)
                        
                        # Method 2: Structural Similarity Index (SSIM)
                        try:
                            ssim_score = ssim(face_roi_gray, known_gray)
                        except Exception:
                            # Fallback to MSE if SSIM fails
                            mse = np.mean((face_roi_gray.astype(float) - known_gray.astype(float)) ** 2)
                            ssim_score = 1.0 / (1.0 + mse / 1000.0)

                        # Method 3: MediaPipe Landmark Matching (if enabled)
                        landmark_score = 0.0
                        if use_landmarks and landmark_matcher:
                            try:
                                landmark_score, success = landmark_matcher.compare_faces(
                                    face_roi_normalized, known_normalized
                                )
                                if not success:
                                    landmark_score = 0.0
                            except Exception:
                                landmark_score = 0.0
                        
                        # Combined score (configurable weighted average)
                        if use_landmarks:
                            # All three metrics
                            normalized_weights = histogram_weight + ssim_weight + landmark_weight
                            hist_w = histogram_weight / normalized_weights
                            ssim_w = ssim_weight / normalized_weights
                            landmark_w = landmark_weight / normalized_weights
                            combined = (hist_score * hist_w) + (ssim_score * ssim_w) + (landmark_score * landmark_w)
                        else:
                            # Just histogram + SSIM
                            normalized_weights = histogram_weight + ssim_weight
                            hist_w = histogram_weight / normalized_weights
                            ssim_w = ssim_weight / normalized_weights
                            combined = (hist_score * hist_w) + (ssim_score * ssim_w)
                        scores.append(combined)
                    
                    # Average score for this person
                    avg_score = np.mean(scores) if scores else 0
                    
                    if avg_score > best_similarity:
                        best_similarity = avg_score
                        best_match = known_names[idx]
                
                # Confidence threshold from config
                threshold = confidence_threshold
                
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
        
        # Show frame (if GUI enabled)
        if enable_gui:
            cv2.imshow("Face Recognition - Press ESC to exit", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == 27:  # ESC
            break
    
    cap.release()
    if 'landmark_matcher' in locals() and landmark_matcher:
        landmark_matcher.close()
    cv2.destroyAllWindows()
    print("Face recognition stopped.")

except KeyboardInterrupt:
    print("\nRecognition interrupted by user.")
    sys.exit(0)
except Exception as e:
    print(f"Fatal error: {e}")
    traceback.print_exc()
    sys.exit(1)
