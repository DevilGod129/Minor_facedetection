import sys
import traceback
import os

try:
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python
    from mediapipe.tasks.python import vision

    print("Imports successful!", flush=True)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not cap.isOpened():
        print("Cannot open camera", flush=True)
        exit()

    print("Camera opened successfully!", flush=True)

    try:
        # Get the model path
        script_dir = os.path.dirname(os.path.abspath(__file__))
        model_path = os.path.join(script_dir, 'models', 'blaze_face_short_range.tflite')
        
        if not os.path.exists(model_path):
            print(f"Model file not found at: {model_path}", flush=True)
            exit()
        
        print(f"Using model: {model_path}", flush=True)
        
        # Create FaceDetector using the new MediaPipe API
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceDetectorOptions(
            base_options=base_options,
            min_detection_confidence=0.6
)

        detector = vision.FaceDetector.create_from_options(options)
        print("Face detection initialized...", flush=True)
    except Exception as e:
        print(f"Error initializing MediaPipe: {e}", flush=True)
        traceback.print_exc()
        exit()

    print("Starting face detection loop...", flush=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Failed to grab frame", flush=True)
            break

        # Convert to MediaPipe Image format
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        
        # Detect faces
        detection_result = detector.detect(mp_image)

        # Draw bounding boxes
        if detection_result.detections:
            for detection in detection_result.detections:
                bbox = detection.bounding_box
                cv2.rectangle(frame, 
                             (bbox.origin_x, bbox.origin_y),
                             (bbox.origin_x + bbox.width, bbox.origin_y + bbox.height),
                             (0, 255, 0), 2)

        cv2.imshow("Face Detection", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

except Exception as e:
    print(f"ERROR: {e}", flush=True)
    traceback.print_exc()
    sys.exit(1)
