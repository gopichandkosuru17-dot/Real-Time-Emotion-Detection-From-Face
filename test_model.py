"""
Model Testing Script
====================
Quick test script to verify model loading and basic functionality.
"""

import os
import numpy as np
import cv2
from tensorflow import keras

def test_model_loading():
    """Test if model can be loaded."""
    model_path = 'models/emotion_model.h5'
    
    if not os.path.exists(model_path):
        print(f"❌ Model not found at {model_path}")
        print("Please train the model first using train_model.py")
        return False
    
    try:
        print(f"Loading model from {model_path}...")
        model = keras.models.load_model(model_path)
        print("✅ Model loaded successfully!")
        
        # Test prediction with correct dummy data (48x48 grayscale)
        dummy_input = np.random.rand(1, 48, 48, 1).astype(np.float32)
        prediction = model.predict(dummy_input, verbose=0)
        print(f"✅ Model prediction test passed! Output shape: {prediction.shape}")
        
        return True
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False

def test_camera():
    """Test if camera is accessible."""
    print("\nTesting camera...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Camera not accessible")
        return False
    
    ret, frame = cap.read()
    cap.release()
    
    if ret:
        print(f"✅ Camera working! Frame size: {frame.shape}")
        return True
    else:
        print("❌ Could not read from camera")
        return False

def test_dependencies():
    """Test if all required packages are installed."""
    print("\nTesting dependencies...")
    required_packages = [
        'cv2', 'numpy', 'tensorflow', 'keras', 
        'mtcnn', 'PyQt5', 'matplotlib'
    ]
    
    missing = []
    for package in required_packages:
        try:
            if package == 'cv2':
                import cv2
            elif package == 'mtcnn':
                from mtcnn import MTCNN
            elif package == 'PyQt5':
                from PyQt5.QtWidgets import QApplication
            else:
                __import__(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package} - NOT INSTALLED")
            missing.append(package)
    
    if missing:
        print(f"\n⚠️  Missing packages: {', '.join(missing)}")
        print("Install with: pip install -r requirements.txt")
        return False
    
    return True

def main():
    """Run all tests."""
    print("="*60)
    print("Emotion Detection System - Test Script")
    print("="*60)
    
    deps_ok = test_dependencies()
    model_ok = test_model_loading()
    camera_ok = test_camera()
    
    print("\n" + "="*60)
    print("Test Summary")
    print("="*60)
    print(f"Dependencies: {'✅ PASS' if deps_ok else '❌ FAIL'}")
    print(f"Model: {'✅ PASS' if model_ok else '❌ FAIL'}")
    print(f"Camera: {'✅ PASS' if camera_ok else '❌ FAIL'}")
    
    if deps_ok and model_ok and camera_ok:
        print("\n🎉 All tests passed! You're ready to run emotion_detection.py")
    else:
        print("\n⚠️  Some tests failed. Please fix the issues above.")
    print("="*60)

if __name__ == '__main__':
    main()
