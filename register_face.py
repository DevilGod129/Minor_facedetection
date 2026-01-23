import cv2
import os
import pickle
import numpy as np
import sys
import traceback
from datetime import datetime

# Import configuration
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'config'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'utils'))
from config.config_loader import get_config

# Import data augmentation
try:
    from utils.data_augmentation import FaceAugmenter
    AUGMENTATION_AVAILABLE = True
except ImportError:
    AUGMENTATION_AVAILABLE = False

try:
    # Load configuration
    config = get_config()
    
    # Get configuration values
    cam_width = config.get('camera', 'width', 640)
    cam_height = config.get('camera', 'height', 480)
    max_samples = config.get('registration', 'max_samples', 35)
    capture_interval = config.get('registration', 'capture_interval', 0.3)
    min_face_size = config.get('registration', 'min_face_size', 100)
    blur_threshold = config.get('registration', 'blur_threshold', 100)
    brightness_min = config.get('registration', 'brightness_min', 50)
    brightness_max = config.get('registration', 'brightness_max', 200)
    
    print(f"\nRegistration Configuration:")
    print(f"  Camera: {cam_width}x{cam_height}")
    print(f"  Max samples: {max_samples}")
    print(f"  Min face size: {min_face_size}px")
    print(f"  Blur threshold: {blur_threshold}")
    print(f"  Brightness range: {brightness_min}-{brightness_max}\n")
    
    # Input validation
    name = input("Enter person name: ").strip()
    if not name:
        print("Error: Name cannot be empty!")
        sys.exit(1)
    
    # Ask about augmentation
    use_augmentation = False
    augmentation_count = 2
    if AUGMENTATION_AVAILABLE:
        aug_choice = input("Enable data augmentation (2x samples)? (y/n, default n): ").strip().lower()
        if aug_choice == 'y':
            use_augmentation = True
            print("✅ Data augmentation enabled (brightness, rotation, noise)")
        else:
            print("📸 Standard registration mode")
    
    # Ask about lighting session
    lighting_session = input("Lighting condition (bright/normal/dim, default normal): ").strip().lower()
    if lighting_session not in ['bright', 'normal', 'dim']:
        lighting_session = 'normal'

    # Initialize camera with optimized settings
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Cannot open camera")
        sys.exit(1)
    
    # Apply camera settings
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam_height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # Create logs directory
    os.makedirs("logs", exist_ok=True)
    log_file = f"logs/registration_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    
    with open(log_file, "w") as log:
        log.write(f"Registration Log\n")
        log.write(f"Person: {name}\n")
        log.write(f"Started: {datetime.now()}\n")
        log.write("=" * 50 + "\n")

    encodings = []
    rejected_samples = {'blur': 0, 'size': 0, 'brightness': 0}
    
    def calculate_blur(image):
        """Calculate blur score using Laplacian variance."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        return cv2.Laplacian(gray, cv2.CV_64F).var()
    
    def check_brightness(image):
        """Check if image brightness is within acceptable range."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
        mean_brightness = np.mean(gray)
        return brightness_min <= mean_brightness <= brightness_max, mean_brightness
    
    def validate_face_quality(face_roi, w, h):
        """Validate face quality based on size, blur, and brightness."""
        # Check size
        if w < min_face_size or h < min_face_size:
            return False, "too small"
        
        # Check blur
        blur_score = calculate_blur(face_roi)
        if blur_score < blur_threshold:
            return False, "too blurry"
        
        # Check brightness
        is_bright_ok, brightness = check_brightness(face_roi)
        if not is_bright_ok:
            return False, "poor lighting"
        
        return True, "good"
    
    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    )

    print(f"Registering face for: {name}")
    print("Press 's' to save face, 'q' to quit")
    print("Position your face clearly in the frame...")
    print("TIP: Auto-captures quality samples - move head slightly for variety!")
    print(f"     Need {max_samples} good samples (sharp, well-lit, properly sized)\n")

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
        cv2.putText(frame, f"Samples: {capture_count}/{max_samples} (auto)", (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        if len(faces) > 0:
            # Get the largest face
            x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
            
            # Extract face ROI with quality check
            face_roi = frame[y:y+h, x:x+w]
            
            # Validate quality
            is_quality_ok, quality_reason = validate_face_quality(face_roi, w, h)
            
            # Auto-capture every capture_interval seconds (for variety)
            time_since_last = (datetime.now() - last_capture_time).total_seconds()
            if time_since_last > capture_interval and capture_count < max_samples:
                if is_quality_ok:
                    encodings.append({
                        'face': face_roi.copy(),
                        'timestamp': capture_count,
                        'size': (w, h)
                    })
                    capture_count += 1
                    last_capture_time = datetime.now()
                else:
                    # Track rejected samples
                    if quality_reason == "too small":
                        rejected_samples['size'] += 1
                    elif quality_reason == "too blurry":
                        rejected_samples['blur'] += 1
                    elif quality_reason == "poor lighting":
                        rejected_samples['brightness'] += 1
            
            # Draw rectangle
            color = (0, 255, 0) if is_quality_ok else (0, 0, 255)
            if capture_count >= max_samples * 0.5:
                color = (0, 255, 0)  # Green when halfway done
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            
            # Quality indicator with detailed feedback
            if not is_quality_ok:
                quality_text = f"{quality_reason.upper()}"
            elif w > min_face_size * 1.5 and h > min_face_size * 1.5:
                quality_text = "Excellent"
            else:
                quality_text = "Good"
            
            cv2.putText(frame, quality_text, (x, y-10),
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
    
    # Apply augmentation if enabled
    if use_augmentation and AUGMENTATION_AVAILABLE:
        augmenter = FaceAugmenter(
            enable_brightness=True,
            enable_rotation=True,
            enable_flip=False,
            enable_noise=True
        )
        print(f"\n🔄 Applying data augmentation...")
        original_count = len(encodings)
        augmented_encodings = []
        for i, face_data in enumerate(encodings):
            # Extract face array from dict
            if isinstance(face_data, dict):
                face = face_data['face']
            else:
                face = face_data
            
            # Ensure it's a proper numpy array
            if not isinstance(face, np.ndarray):
                print(f"Warning: Sample {i+1} is not a numpy array, skipping augmentation")
                augmented_encodings.append(face)
                continue
            
            # Generate augmented versions
            try:
                augmented = augmenter.augment(face, num_variations=augmentation_count)
                augmented_encodings.extend(augmented)
            except Exception as e:
                print(f"Warning: Could not augment sample {i+1}: {e}")
                augmented_encodings.append(face)  # Keep original
        encodings = augmented_encodings
        print(f"✅ Augmented: {original_count} → {len(encodings)} samples")
    
    data = {"name": name, "faces": encodings, "lighting": lighting_session, 
            "registered_at": datetime.now().isoformat(), "augmented": use_augmentation}
    
    # Check if person already exists
    encodings_file = "encodings/face_encodings.pkl"
    existing_data = []
    person_exists = False
    
    if os.path.exists(encodings_file):
        try:
            with open(encodings_file, "rb") as f:
                while True:
                    try:
                        loaded_data = pickle.load(f)
                        if loaded_data["name"].lower() == name.lower():
                            person_exists = True
                            print(f"\n⚠️  '{name}' already registered with {len(loaded_data['faces'])} samples.")
                            choice = input("(U)pdate with new samples or (R)eplace completely? [U/R]: ").strip().lower()
                            if choice == 'u':
                                # Merge: append new samples to existing
                                loaded_data["faces"].extend(encodings)
                                existing_data.append(loaded_data)
                                print(f"✓ Updated: Now has {len(loaded_data['faces'])} total samples")
                            else:
                                # Replace: use only new samples
                                existing_data.append(data)
                                print(f"✓ Replaced: Using only new {len(encodings)} samples")
                        else:
                            existing_data.append(loaded_data)
                    except EOFError:
                        break
        except Exception as e:
            print(f"Warning: Could not read existing encodings: {e}")
            existing_data = [data]
    else:
        existing_data = [data]
    
    # Save all data (new or merged)
    try:
        with open(encodings_file, "wb") as f:
            for entry in existing_data:
                pickle.dump(entry, f)
        
        # Log success
        with open(log_file, "a") as log:
            log.write(f"Completed: {datetime.now()}\n")
            log.write(f"Lighting session: {lighting_session}\n")
            log.write(f"Augmentation: {'Yes' if use_augmentation else 'No'}\n")
            log.write(f"Total samples: {len(encodings)}\n")
            log.write(f"Rejected samples: {sum(rejected_samples.values())}\n")
            log.write(f"  - Blur: {rejected_samples['blur']}\n")
            log.write(f"  - Size: {rejected_samples['size']}\n")
            log.write(f"  - Brightness: {rejected_samples['brightness']}\n")
            if person_exists:
                log.write(f"Status: {'Updated' if choice == 'u' else 'Replaced'} existing profile\n")
            log.write("Registration successful!\n")
        
        if person_exists:
            print(f"✓ Profile saved successfully!")
        else:
            print(f"✓ Face registered successfully! ({len(encodings)} quality samples saved)")
        print(f"  Rejected: {sum(rejected_samples.values())} (blur={rejected_samples['blur']}, size={rejected_samples['size']}, lighting={rejected_samples['brightness']})")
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
