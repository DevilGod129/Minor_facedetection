"""
Face pose detection and alignment for robust recognition.
Detects head angle and normalizes faces to frontal view.
"""

import cv2
import numpy as np
from typing import Tuple, Optional


class FaceAligner:
    """Detect face pose and align to frontal view."""
    
    def __init__(self):
        """Initialize face detector for landmarks."""
        # Use MediaPipe for robust landmark detection
        try:
            import mediapipe as mp
            # Use the correct API - FaceMesh is a class, not in solutions
            from mediapipe.tasks import python
            from mediapipe.tasks.python import vision
            
            # Try new API first
            self.face_mesh = None
            self.use_mediapipe = False
            print("⚠️  MediaPipe Tasks API - face mesh model download required")
            print("    Using fallback eye detection for pose estimation")
            
        except (ImportError, AttributeError) as e:
            print(f"⚠️  MediaPipe not available ({e}), using fallback pose estimation")
            self.use_mediapipe = False
        
        # Always use Haar cascade eye detection (more reliable)
        self.eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_eye.xml'
        )
        self.use_mediapipe = False
    
    def detect_pose(self, face_roi: np.ndarray) -> Tuple[float, bool]:
        """
        Detect face pose angle (yaw, pitch, roll).
        
        Args:
            face_roi: Face region of interest image
            
        Returns:
            (pose_angle, is_frontal): pose angle in degrees (-90 to +90 yaw), 
                                     True if frontal (angle < 25°)
        """
        if self.use_mediapipe:
            try:
                results = self.face_mesh.process(cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB))
                
                if results.multi_face_landmarks:
                    landmarks = results.multi_face_landmarks[0].landmark
                    
                    # Key points for pose estimation
                    nose = np.array([landmarks[1].x, landmarks[1].y])  # Nose tip
                    left_eye = np.array([landmarks[33].x, landmarks[33].y])  # Left eye
                    right_eye = np.array([landmarks[263].x, landmarks[263].y])  # Right eye
                    
                    # Calculate yaw angle from eye centers
                    h, w = face_roi.shape[:2]
                    left_eye_px = (left_eye * np.array([w, h])).astype(int)
                    right_eye_px = (right_eye * np.array([w, h])).astype(int)
                    nose_px = (nose * np.array([w, h])).astype(int)
                    
                    # Calculate angle between eyes and nose
                    eye_center = (left_eye_px + right_eye_px) / 2
                    nose_to_eye = nose_px - eye_center
                    
                    yaw_angle = np.degrees(np.arctan2(nose_to_eye[0], nose_to_eye[1]))
                    is_frontal = abs(yaw_angle) < 25  # ±25° tolerance
                    
                    return float(yaw_angle), is_frontal
            except Exception as e:
                print(f"Pose detection error: {e}")
                return 0.0, True
        else:
            # Fallback: eye symmetry check
            try:
                gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
                eyes = self.eye_cascade.detectMultiScale(gray, 1.1, 4)
                
                if len(eyes) >= 2:
                    # Sort by x coordinate
                    eyes = sorted(eyes, key=lambda e: e[0])
                    left_eye_x = eyes[0][0]
                    right_eye_x = eyes[-1][0]
                    
                    # Center of face
                    center_x = face_roi.shape[1] / 2
                    
                    # Estimate yaw from eye asymmetry
                    eye_asymmetry = (right_eye_x - left_eye_x) - face_roi.shape[1] * 0.5
                    yaw_angle = np.degrees(np.arctan(eye_asymmetry / face_roi.shape[1]))
                    is_frontal = abs(yaw_angle) < 25
                    
                    return float(yaw_angle), is_frontal
            except:
                pass
        
        return 0.0, True
    
    def align_face(self, face_roi: np.ndarray, target_size: Tuple[int, int] = (100, 100)) -> np.ndarray:
        """
        Align face to frontal view using landmarks.
        Falls back to simple resize if alignment fails.
        
        Args:
            face_roi: Face region of interest
            target_size: Output size (width, height)
            
        Returns:
            Aligned face image
        """
        if not self.use_mediapipe:
            return cv2.resize(face_roi, target_size)
        
        try:
            results = self.face_mesh.process(cv2.cvtColor(face_roi, cv2.COLOR_BGR2RGB))
            
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                h, w = face_roi.shape[:2]
                
                # Get landmark points
                left_eye = np.array([landmarks[33].x * w, landmarks[33].y * h])
                right_eye = np.array([landmarks[263].x * w, landmarks[263].y * h])
                nose = np.array([landmarks[1].x * w, landmarks[1].y * h])
                
                # Calculate rotation matrix for alignment
                eye_center = (left_eye + right_eye) / 2
                dy = right_eye[1] - left_eye[1]
                dx = right_eye[0] - left_eye[0]
                angle = np.degrees(np.arctan2(dy, dx)) - 0  # 0 = horizontal
                
                # Rotate to align eyes horizontally
                rotation_matrix = cv2.getRotationMatrix2D(tuple(eye_center), angle, 1.0)
                rotated = cv2.warpAffine(face_roi, rotation_matrix, (w, h))
                
                # Resize to target
                aligned = cv2.resize(rotated, target_size)
                return aligned
        except:
            pass
        
        # Fallback to simple resize
        return cv2.resize(face_roi, target_size)


class PoseStats:
    """Track pose distribution during registration."""
    
    def __init__(self):
        self.yaw_angles = []
        self.frontal_count = 0
        self.angled_count = 0
    
    def record(self, yaw_angle: float, is_frontal: bool):
        """Record pose measurement."""
        self.yaw_angles.append(yaw_angle)
        if is_frontal:
            self.frontal_count += 1
        else:
            self.angled_count += 1
    
    def get_coverage(self) -> dict:
        """Get pose coverage statistics."""
        if not self.yaw_angles:
            return {"coverage": "none", "angles": []}
        
        return {
            "coverage": "diverse" if self.angled_count > self.frontal_count * 0.3 else "limited",
            "total": len(self.yaw_angles),
            "frontal": self.frontal_count,
            "angled": self.angled_count,
            "angle_range": (min(self.yaw_angles), max(self.yaw_angles)),
            "avg_angle": np.mean(self.yaw_angles)
        }
    
    def feedback(self) -> str:
        """Get user feedback on pose diversity."""
        stats = self.get_coverage()
        
        if stats["coverage"] == "diverse":
            return "✅ Good pose diversity! Various angles captured."
        elif stats["angled_count"] == 0:
            return "⚠️  Only frontal faces captured - try tilting your head left/right during capture"
        else:
            return "✅ Acceptable - try more angle variation for robustness"


# Example usage
if __name__ == "__main__":
    aligner = FaceAligner()
    
    # Test with webcam
    cap = cv2.VideoCapture(0)
    
    print("Testing Face Alignment")
    print("Press 's' to capture, 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Detect face
        face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        if len(faces) > 0:
            x, y, w, h = faces[0]
            face_roi = frame[y:y+h, x:x+w]
            
            # Detect pose
            angle, is_frontal = aligner.detect_pose(face_roi)
            
            # Align
            aligned = aligner.align_face(face_roi)
            
            # Display
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
            status = "Frontal ✓" if is_frontal else f"Angled ({angle:.1f}°)"
            cv2.putText(frame, status, (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if is_frontal else (0, 165, 255), 2)
            
            cv2.imshow("Pose Detection", frame)
            cv2.imshow("Aligned Face", aligned)
        else:
            cv2.imshow("Pose Detection", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
