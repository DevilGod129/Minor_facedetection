"""
Multi-camera support with fallback and redundancy.
Automatically selects best available camera.
"""

import cv2
import os
from typing import List, Optional, Tuple
from pathlib import Path


class CameraManager:
    """Manage multiple USB cameras with fallback."""
    
    def __init__(self, config: dict = None):
        """
        Initialize camera manager.
        
        Args:
            config: Configuration dict with camera settings
        """
        self.config = config or {}
        self.cameras = {}
        self.active_camera_id = None
        self.fallback_enabled = self.config.get('enable_fallback', True)
    
    def detect_cameras(self) -> List[int]:
        """
        Detect available cameras (0, 1, 2, ...).
        
        Returns:
            List of available camera IDs
        """
        available = []
        
        # Check first 10 potential camera indices
        for camera_id in range(10):
            cap = cv2.VideoCapture(camera_id)
            if cap.isOpened():
                # Test if camera actually works
                ret, frame = cap.read()
                if ret and frame is not None:
                    available.append(camera_id)
                    print(f"  ✅ Camera {camera_id}: {frame.shape}")
                cap.release()
            else:
                cap.release()
        
        return available
    
    def initialize_camera(self, camera_id: int = 0, width: int = 320, height: int = 240,
                         fps: int = 30, buffer_size: int = 1) -> Optional[cv2.VideoCapture]:
        """
        Initialize a specific camera.
        
        Args:
            camera_id: Camera index (0, 1, 2, ...)
            width: Frame width
            height: Frame height
            fps: Frames per second
            buffer_size: Buffer size for latency
            
        Returns:
            OpenCV VideoCapture object or None if failed
        """
        try:
            cap = cv2.VideoCapture(camera_id)
            
            if not cap.isOpened():
                print(f"❌ Cannot open camera {camera_id}")
                return None
            
            # Apply settings
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, buffer_size)
            
            # Verify
            actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            # Test read
            ret, frame = cap.read()
            if not ret or frame is None:
                print(f"❌ Camera {camera_id} read failed")
                cap.release()
                return None
            
            print(f"✅ Camera {camera_id} initialized: {actual_w}x{actual_h}")
            
            self.cameras[camera_id] = cap
            self.active_camera_id = camera_id
            
            return cap
        
        except Exception as e:
            print(f"❌ Error initializing camera {camera_id}: {e}")
            return None
    
    def get_active_camera(self) -> Optional[cv2.VideoCapture]:
        """Get the currently active camera."""
        if self.active_camera_id is not None and self.active_camera_id in self.cameras:
            return self.cameras[self.active_camera_id]
        return None
    
    def switch_camera(self, camera_id: int) -> bool:
        """Switch to a different camera."""
        if camera_id not in self.cameras:
            print(f"❌ Camera {camera_id} not initialized")
            return False
        
        self.active_camera_id = camera_id
        print(f"✅ Switched to camera {camera_id}")
        return True
    
    def auto_select_camera(self) -> bool:
        """
        Auto-select best available camera.
        
        Returns:
            True if a camera was selected
        """
        available = self.detect_cameras()
        
        if not available:
            print("❌ No cameras available!")
            return False
        
        # Prefer camera 0, then 1, etc.
        for camera_id in sorted(available):
            if self.initialize_camera(camera_id):
                return True
        
        return False
    
    def switch_with_fallback(self, preferred_id: int = 0) -> bool:
        """
        Switch to preferred camera, fallback to any available.
        
        Args:
            preferred_id: Preferred camera ID
            
        Returns:
            True if a camera was found
        """
        # Try preferred
        if self.initialize_camera(preferred_id):
            return True
        
        if self.fallback_enabled:
            # Try others
            available = self.detect_cameras()
            for camera_id in available:
                if camera_id != preferred_id:
                    if self.initialize_camera(camera_id):
                        print(f"⚠️  Fell back to camera {camera_id}")
                        return True
        
        return False
    
    def list_cameras(self) -> List[int]:
        """List all initialized cameras."""
        return list(self.cameras.keys())
    
    def cleanup(self):
        """Release all cameras."""
        for cap in self.cameras.values():
            if cap.isOpened():
                cap.release()
        self.cameras.clear()
        self.active_camera_id = None


class CameraSelector:
    """Interactive camera selection utility."""
    
    def __init__(self):
        self.manager = CameraManager()
    
    def select_interactive(self) -> Optional[int]:
        """
        Interactively select camera by preview.
        
        Returns:
            Selected camera ID or None
        """
        available = self.manager.detect_cameras()
        
        if not available:
            print("❌ No cameras found!")
            return None
        
        if len(available) == 1:
            return available[0]
        
        print("\n📷 Multiple cameras found. Testing each...")
        
        for camera_id in available:
            cap = cv2.VideoCapture(camera_id)
            if cap.isOpened():
                print(f"\nCamera {camera_id} preview (press SPACE to select, ESC to skip)")
                
                for _ in range(60):  # Show 2 seconds at 30fps
                    ret, frame = cap.read()
                    if ret:
                        cv2.imshow(f"Camera {camera_id}", frame)
                    
                    key = cv2.waitKey(33) & 0xFF
                    if key == ord(' '):
                        cv2.destroyAllWindows()
                        cap.release()
                        print(f"✅ Selected camera {camera_id}")
                        return camera_id
                    elif key == 27:  # ESC
                        break
                
                cap.release()
        
        cv2.destroyAllWindows()
        return None


# Example usage
if __name__ == "__main__":
    manager = CameraManager()
    
    print("🔍 Detecting cameras...")
    available = manager.detect_cameras()
    
    if available:
        print(f"✅ Found {len(available)} camera(s): {available}")
        
        # Initialize first camera
        manager.initialize_camera(available[0], width=320, height=240)
        
        # Show preview
        cap = manager.get_active_camera()
        print("\nShowing camera preview (press 'q' to quit)...")
        
        while True:
            ret, frame = cap.read()
            if ret:
                cv2.imshow("Camera Preview", frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break
        
        cv2.destroyAllWindows()
        manager.cleanup()
    else:
        print("❌ No cameras available")
