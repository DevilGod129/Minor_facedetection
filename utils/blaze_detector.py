"""
BlazeFace face detection using TensorFlow Lite.
Faster and more robust than Haar Cascades, especially for angled faces.
"""

import cv2
import numpy as np
import os
from typing import List, Tuple, Optional
import urllib.request


class BlazeFaceDetector:
    """Face detection using BlazeFace TFLite model."""
    
    MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
    MODEL_PATH = "models/blaze_face_short_range.tflite"
    
    def __init__(self, use_gpu: bool = False):
        """
        Initialize BlazeFace detector.
        
        Args:
            use_gpu: Whether to use GPU acceleration (if available)
        """
        self.use_gpu = use_gpu
        self.interpreter = None
        self._init_model()
    
    def _init_model(self):
        """Load TFLite model."""
        try:
            import tensorflow as tf
        except ImportError:
            print("⚠️  TensorFlow not available - falling back to Haar Cascades")
            self.interpreter = None
            return
        
        # Ensure model file exists
        if not os.path.exists(self.MODEL_PATH):
            print(f"Downloading BlazeFace model...")
            os.makedirs(os.path.dirname(self.MODEL_PATH), exist_ok=True)
            try:
                urllib.request.urlretrieve(self.MODEL_URL, self.MODEL_PATH)
                print(f"✅ Model downloaded to {self.MODEL_PATH}")
            except Exception as e:
                print(f"⚠️  Could not download model: {e}")
                return
        
        try:
            # Create interpreter
            self.interpreter = tf.lite.Interpreter(model_path=self.MODEL_PATH)
            self.interpreter.allocate_tensors()
            print("✅ BlazeFace model loaded")
        except Exception as e:
            print(f"⚠️  Failed to load BlazeFace: {e}")
            self.interpreter = None
    
    def detect(self, frame: np.ndarray, confidence_threshold: float = 0.5) -> List[Tuple[int, int, int, int]]:
        """
        Detect faces in frame.
        
        Args:
            frame: Input frame (BGR)
            confidence_threshold: Minimum confidence to return (0-1)
            
        Returns:
            List of (x, y, w, h) face boxes
        """
        if self.interpreter is None:
            # Fallback to Haar Cascades
            return self._detect_haar(frame, confidence_threshold)
        
        try:
            # Prepare input
            h, w = frame.shape[:2]
            input_data = cv2.resize(frame, (128, 128))
            input_data = cv2.cvtColor(input_data, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            input_data = np.expand_dims(input_data, axis=0)
            
            # Set input tensor
            input_details = self.interpreter.get_input_details()
            output_details = self.interpreter.get_output_details()
            
            self.interpreter.set_tensor(input_details[0]['index'], input_data)
            self.interpreter.invoke()
            
            # Get outputs - BlazeFace outputs: boxes and scores
            boxes = self.interpreter.get_tensor(output_details[0]['index'])[0]  # Shape: [N, 4]
            scores = self.interpreter.get_tensor(output_details[1]['index'])[0]  # Shape: [N, 1] or [N]
            
            faces = []
            
            # Parse detections
            for i in range(len(scores)):
                # Extract confidence score
                conf_score = float(scores[i][0] if len(scores[i].shape) > 0 and scores[i].shape[0] > 0 else scores[i])
                
                if conf_score > confidence_threshold:
                    # Extract box coordinates [ymin, xmin, ymax, xmax] normalized to [0, 1]
                    box = boxes[i]
                    ymin, xmin, ymax, xmax = box
                    
                    # Convert to pixel coordinates
                    x1 = max(0, int(xmin * w))
                    y1 = max(0, int(ymin * h))
                    x2 = min(w, int(xmax * w))
                    y2 = min(h, int(ymax * h))
                    
                    # Convert to (x, y, w, h) format
                    face_w = x2 - x1
                    face_h = y2 - y1
                    
                    # Ensure valid coordinates
                    if face_w > 0 and face_h > 0:
                        faces.append((x1, y1, face_w, face_h))
            
            return faces
        except Exception as e:
            print(f"BlazeFace detection error: {e}")
            return self._detect_haar(frame, confidence_threshold)
    
    def _detect_haar(self, frame: np.ndarray, confidence_threshold: float = 0.5) -> List[Tuple[int, int, int, int]]:
        """Fallback Haar Cascade detection."""
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5, minSize=(20, 20))
        return [(x, y, w, h) for x, y, w, h in faces]
    
    def detect_multiple(self, frame: np.ndarray, confidence_threshold: float = 0.5,
                       max_faces: int = None) -> List[Tuple[int, int, int, int]]:
        """
        Detect multiple faces in frame.
        
        Args:
            frame: Input frame
            confidence_threshold: Minimum confidence
            max_faces: Maximum faces to return (None = all)
            
        Returns:
            List of face boxes sorted by size (largest first)
        """
        faces = self.detect(frame, confidence_threshold)
        
        # Sort by size (descending)
        faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)
        
        if max_faces:
            faces = faces[:max_faces]
        
        return faces


class HybridDetector:
    """Use BlazeFace if available, fallback to Haar Cascades."""
    
    def __init__(self):
        """Initialize with BlazeFace, fallback to Haar."""
        self.blazeface = BlazeFaceDetector()
        self.use_blaze = self.blazeface.interpreter is not None
        
        if not self.use_blaze:
            print("Using Haar Cascades for face detection")
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
            )
    
    def detect_all_faces(self, frame: np.ndarray, confidence_threshold: float = 0.5,
                        min_face_size: int = 20, max_faces: int = None) -> List[Tuple[int, int, int, int]]:
        """
        Detect all faces using best available method.
        
        Args:
            frame: Input frame
            confidence_threshold: Min confidence
            min_face_size: Minimum face size
            max_faces: Maximum number of faces to return (None = all)
            
        Returns:
            List of (x, y, w, h) faces
        """
        if self.use_blaze:
            faces = self.blazeface.detect_multiple(frame, confidence_threshold, max_faces)
        else:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray, 1.3, 5, minSize=(min_face_size, min_face_size)
            )
            faces = [(x, y, w, h) for x, y, w, h in faces]
            
            # Limit to max_faces if specified
            if max_faces and len(faces) > max_faces:
                # Sort by size and take largest
                faces = sorted(faces, key=lambda f: f[2] * f[3], reverse=True)[:max_faces]
        
        return faces
    
    def detect_largest_face(self, frame: np.ndarray, confidence_threshold: float = 0.5) -> Optional[Tuple[int, int, int, int]]:
        """Detect largest face only."""
        faces = self.detect_all_faces(frame, confidence_threshold)
        if faces:
            return max(faces, key=lambda f: f[2] * f[3])
        return None


# Example usage
if __name__ == "__main__":
    detector = HybridDetector()
    
    cap = cv2.VideoCapture(0)
    
    print("Testing Face Detection")
    print("Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect all faces
        faces = detector.detect_all_faces(frame)
        
        # Draw boxes
        for x, y, w, h in faces:
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        cv2.putText(frame, f"Faces: {len(faces)}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        cv2.imshow("Face Detection", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
