"""
MediaPipe Face Mesh landmark-based matching for improved accuracy.
Provides geometric facial feature matching as additional metric.
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Optional, Tuple, List


class LandmarkMatcher:
    """Face landmark extraction and matching using MediaPipe Face Mesh."""
    
    def __init__(self, static_image_mode=True, max_num_faces=1, 
                 refine_landmarks=False, min_detection_confidence=0.5):
        """
        Initialize MediaPipe Face Mesh.
        
        Args:
            static_image_mode: Whether to treat input as static images
            max_num_faces: Maximum number of faces to detect
            refine_landmarks: Whether to refine landmarks around eyes and lips
            min_detection_confidence: Minimum confidence for detection
        """
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=static_image_mode,
            max_num_faces=max_num_faces,
            refine_landmarks=refine_landmarks,
            min_detection_confidence=min_detection_confidence
        )
        
        # Key landmark indices for robust matching
        # Using strategically selected points that are stable across expressions
        self.key_indices = [
            1,    # Nose tip
            33,   # Left eye outer corner
            133,  # Left eye inner corner
            362,  # Right eye inner corner  
            263,  # Right eye outer corner
            61,   # Left mouth corner
            291,  # Right mouth corner
            199,  # Upper lip center
            152,  # Chin
            10,   # Forehead center
        ]
    
    def extract_landmarks(self, image: np.ndarray) -> Optional[np.ndarray]:
        """
        Extract facial landmarks from image.
        
        Args:
            image: BGR image (from OpenCV)
            
        Returns:
            numpy array of shape (N, 2) with normalized landmark coordinates,
            or None if no face detected
        """
        # Convert BGR to RGB for MediaPipe
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Process the image
        results = self.face_mesh.process(image_rgb)
        
        if not results.multi_face_landmarks:
            return None
        
        # Get first face landmarks
        face_landmarks = results.multi_face_landmarks[0]
        
        # Extract key landmarks as normalized coordinates
        landmarks = []
        for idx in self.key_indices:
            lm = face_landmarks.landmark[idx]
            landmarks.append([lm.x, lm.y])
        
        return np.array(landmarks, dtype=np.float32)
    
    def compute_landmark_distance(self, landmarks1: np.ndarray, 
                                  landmarks2: np.ndarray) -> float:
        """
        Compute geometric distance between two sets of landmarks.
        
        Args:
            landmarks1: First landmark array (N, 2)
            landmarks2: Second landmark array (N, 2)
            
        Returns:
            Similarity score between 0 and 1 (1 = identical)
        """
        if landmarks1 is None or landmarks2 is None:
            return 0.0
        
        if landmarks1.shape != landmarks2.shape:
            return 0.0
        
        # Normalize landmarks (center and scale)
        landmarks1_norm = self._normalize_landmarks(landmarks1)
        landmarks2_norm = self._normalize_landmarks(landmarks2)
        
        # Compute Euclidean distance
        distances = np.linalg.norm(landmarks1_norm - landmarks2_norm, axis=1)
        avg_distance = np.mean(distances)
        
        # Convert distance to similarity score (lower distance = higher similarity)
        # Using exponential decay: score = exp(-distance * scale_factor)
        similarity = np.exp(-avg_distance * 10.0)
        
        return float(np.clip(similarity, 0.0, 1.0))
    
    def _normalize_landmarks(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Normalize landmarks by centering and scaling.
        Makes matching invariant to position and size.
        
        Args:
            landmarks: Landmark array (N, 2)
            
        Returns:
            Normalized landmark array
        """
        # Center landmarks (subtract mean)
        centered = landmarks - np.mean(landmarks, axis=0)
        
        # Scale to unit variance
        scale = np.std(centered)
        if scale > 0:
            normalized = centered / scale
        else:
            normalized = centered
        
        return normalized
    
    def compare_faces(self, face1: np.ndarray, face2: np.ndarray) -> Tuple[float, bool]:
        """
        Compare two face images using landmark matching.
        
        Args:
            face1: First face image (BGR)
            face2: Second face image (BGR)
            
        Returns:
            Tuple of (similarity_score, success)
            similarity_score: 0-1 (1 = identical faces)
            success: Whether landmarks were successfully extracted from both
        """
        landmarks1 = self.extract_landmarks(face1)
        landmarks2 = self.extract_landmarks(face2)
        
        if landmarks1 is None or landmarks2 is None:
            return 0.0, False
        
        similarity = self.compute_landmark_distance(landmarks1, landmarks2)
        return similarity, True
    
    def close(self):
        """Release resources."""
        if hasattr(self, 'face_mesh'):
            self.face_mesh.close()
    
    def __del__(self):
        """Cleanup on deletion."""
        self.close()


# Example usage and testing
if __name__ == "__main__":
    import sys
    
    # Test landmark matcher
    matcher = LandmarkMatcher()
    
    # Test with webcam
    cap = cv2.VideoCapture(0)
    
    print("Testing MediaPipe Face Mesh Landmark Matcher")
    print("Press 'q' to quit")
    
    reference_landmarks = None
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Extract landmarks
        landmarks = matcher.extract_landmarks(frame)
        
        if landmarks is not None:
            # Draw key landmarks on frame
            h, w = frame.shape[:2]
            for lm in landmarks:
                x, y = int(lm[0] * w), int(lm[1] * h)
                cv2.circle(frame, (x, y), 3, (0, 255, 0), -1)
            
            # If we have reference, compute similarity
            if reference_landmarks is not None:
                similarity = matcher.compute_landmark_distance(reference_landmarks, landmarks)
                cv2.putText(frame, f"Similarity: {similarity:.3f}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                cv2.putText(frame, "Press SPACE to set reference", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        else:
            cv2.putText(frame, "No face detected", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        cv2.imshow("Landmark Matcher Test", frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord(' ') and landmarks is not None:
            reference_landmarks = landmarks.copy()
            print("Reference landmarks set!")
    
    cap.release()
    cv2.destroyAllWindows()
    matcher.close()
