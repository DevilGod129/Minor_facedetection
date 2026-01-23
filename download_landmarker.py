#!/usr/bin/env python3
"""
Download MediaPipe Face Landmarker task model.
"""

import os
import urllib.request
from pathlib import Path

def download_model():
    """Download face_landmarker.task model."""
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    
    model_path = models_dir / "face_landmarker.task"
    
    if model_path.exists():
        size_mb = model_path.stat().st_size / (1024 * 1024)
        if size_mb > 100:  # Valid file is >100 MB
            print(f"✅ Model already exists: {model_path} ({size_mb:.1f} MB)")
            return True
    
    print("📥 Downloading MediaPipe Face Landmarker model...")
    print("   This may take 2-3 minutes (~240 MB)...")
    
    # Alternative URL sources
    urls = [
        "https://storage.googleapis.com/mediapipe-tasks/face_landmarker/face_landmarker.task",
        "https://github.com/google-ai-edge/mediapipe/raw/master/mediapipe/tasks/python/vision/face_landmarker/face_landmarker.task",
    ]
    
    for url in urls:
        try:
            print(f"\n   Trying: {url}")
            urllib.request.urlretrieve(url, model_path, reporthook=progress_hook)
            
            size_mb = model_path.stat().st_size / (1024 * 1024)
            print(f"\n✅ Downloaded successfully! ({size_mb:.1f} MB)")
            
            if size_mb > 100:
                return True
            else:
                print(f"⚠️  File too small ({size_mb:.1f} MB), trying next URL...")
                model_path.unlink()
        except Exception as e:
            print(f"   ❌ Failed: {e}")
            if model_path.exists():
                model_path.unlink()
    
    print("\n❌ Failed to download model from all sources.")
    print("   Manual download: https://storage.googleapis.com/mediapipe-tasks/face_landmarker/face_landmarker.task")
    print(f"   Save to: {model_path}")
    return False

def progress_hook(block_num, block_size, total_size):
    """Show download progress."""
    downloaded = block_num * block_size
    percent = min(downloaded * 100 / total_size, 100)
    mb_downloaded = downloaded / (1024 * 1024)
    mb_total = total_size / (1024 * 1024)
    print(f"\r   Progress: {percent:.1f}% ({mb_downloaded:.1f}/{mb_total:.1f} MB)", end="")

if __name__ == "__main__":
    try:
        if download_model():
            print("\n✅ Ready to use landmarks!")
        else:
            print("\n⚠️  Continuing without landmarks...")
    except KeyboardInterrupt:
        print("\n\n⏹️  Download cancelled.")
    except Exception as e:
        print(f"\n❌ Error: {e}")