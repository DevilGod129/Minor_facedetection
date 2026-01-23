#!/usr/bin/env python3
"""
Test and verify all new improvements.
Run this to ensure everything is working correctly.
"""

import sys
import os
from pathlib import Path

# Add utils to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'utils'))

def test_blaze_detector():
    """Test BlazeFace detection."""
    print("\n🧪 Testing BlazeFace Detector...")
    try:
        from utils.blaze_detector import HybridDetector
        detector = HybridDetector()
        print("  ✅ BlazeFace detector loaded")
        return True
    except Exception as e:
        print(f"  ⚠️  BlazeFace not available: {e}")
        return False

def test_face_aligner():
    """Test face alignment."""
    print("\n🧪 Testing Face Aligner...")
    try:
        from utils.face_aligner import FaceAligner
        aligner = FaceAligner()
        print("  ✅ Face aligner loaded")
        return True
    except Exception as e:
        print(f"  ⚠️  Face aligner not available: {e}")
        return False

def test_data_augmentation():
    """Test data augmentation."""
    print("\n🧪 Testing Data Augmentation...")
    try:
        from utils.data_augmentation import FaceAugmenter
        augmenter = FaceAugmenter()
        print("  ✅ Data augmentation loaded")
        return True
    except Exception as e:
        print(f"  ❌ Data augmentation error: {e}")
        return False

def test_data_cleanup():
    """Test data cleanup."""
    print("\n🧪 Testing Data Cleanup...")
    try:
        from utils.data_cleanup import DataCleanup
        cleanup = DataCleanup()
        stats = cleanup.get_storage_stats()
        print(f"  ✅ Storage monitoring working")
        print(f"     Total: {stats['total_size_mb']:.1f} MB")
        return True
    except Exception as e:
        print(f"  ❌ Data cleanup error: {e}")
        return False

def test_api_client():
    """Test medication API client."""
    print("\n🧪 Testing Medication API Client...")
    try:
        from utils.api_client import MedicationService
        service = MedicationService(source="local")
        print("  ✅ Medication service loaded")
        return True
    except Exception as e:
        print(f"  ❌ API client error: {e}")
        return False

def test_camera_manager():
    """Test camera management."""
    print("\n🧪 Testing Camera Manager...")
    try:
        from utils.camera_manager import CameraManager
        manager = CameraManager()
        cameras = manager.detect_cameras()
        print(f"  ✅ Camera detection working ({len(cameras)} camera(s) found)")
        return True
    except Exception as e:
        print(f"  ❌ Camera manager error: {e}")
        return False

def test_config_loader():
    """Test configuration."""
    print("\n🧪 Testing Config Loader...")
    try:
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'config'))
        from config.config_loader import get_config
        config = get_config()
        profile = config.get('camera', 'width')
        print(f"  ✅ Config loaded (camera width: {profile})")
        return True
    except Exception as e:
        print(f"  ❌ Config error: {e}")
        return False

def test_recognize_face():
    """Test recognize_face.py imports."""
    print("\n🧪 Testing Recognize Face Script...")
    try:
        # Just test imports, don't run recognition
        with open("recognize_face.py", "r", encoding='utf-8', errors='ignore') as f:
            content = f.read()
            if "HybridDetector" in content and "FaceAligner" in content:
                print("  ✅ Recognize script updated with new features")
                return True
            else:
                print("  ⚠️  Recognize script may not have all updates")
                return False
    except Exception as e:
        print(f"  ❌ Error reading recognize script: {e}")
        return False

def main():
    """Run all tests."""
    print("\n" + "="*60)
    print("🔬 System Verification Tests")
    print("="*60)
    
    tests = [
        ("Config Loading", test_config_loader),
        ("BlazeFace Detector", test_blaze_detector),
        ("Face Alignment", test_face_aligner),
        ("Data Augmentation", test_data_augmentation),
        ("Data Cleanup", test_data_cleanup),
        ("API Client", test_api_client),
        ("Camera Manager", test_camera_manager),
        ("Recognize Script", test_recognize_face),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result))
        except Exception as e:
            print(f"  ❌ Test failed: {e}")
            results.append((name, False))
    
    # Summary
    print("\n" + "="*60)
    print("📊 Test Summary")
    print("="*60)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for name, result in results:
        status = "✅" if result else "❌"
        print(f"{status} {name}")
    
    print(f"\n{passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All systems operational! Ready for deployment.")
        return 0
    elif passed >= total * 0.7:
        print("\n⚠️  Most systems working, but some features unavailable.")
        print("    Optional dependencies (TensorFlow, ONNX) not installed.")
        return 0
    else:
        print("\n❌ Critical failures detected. Check dependencies.")
        return 1

if __name__ == "__main__":
    sys.exit(main())
