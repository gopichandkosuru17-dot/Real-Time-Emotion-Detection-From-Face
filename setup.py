"""
Setup Script for Emotion Detection Project
===========================================
This script helps set up the project environment.
"""

import os
import sys
import subprocess

def create_directories():
    """Create necessary directories."""
    directories = [
        'models',
        'data/fer2013',
        '.vscode'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"✅ Created directory: {directory}")

def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required!")
        print(f"Current version: {version.major}.{version.minor}")
        return False
    print(f"✅ Python version: {version.major}.{version.minor}.{version.micro}")
    return True

def install_requirements():
    """Install required packages."""
    print("\nInstalling requirements...")
    try:
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'])
        print("✅ Requirements installed successfully!")
        return True
    except subprocess.CalledProcessError:
        print("❌ Failed to install requirements")
        return False

def main():
    """Main setup function."""
    print("="*60)
    print("Emotion Detection Project - Setup")
    print("="*60)
    
    # Check Python version
    if not check_python_version():
        return
    
    # Create directories
    print("\nCreating directories...")
    create_directories()
    
    # Install requirements
    install_choice = input("\nInstall requirements? (y/n): ").strip().lower()
    if install_choice == 'y':
        install_requirements()
    else:
        print("Skipping requirement installation.")
        print("Run manually: pip install -r requirements.txt")
    
    print("\n" + "="*60)
    print("Setup Complete!")
    print("="*60)
    print("\nNext steps:")
    print("1. Download FER2013 dataset (optional, for training)")
    print("2. Train model: python train_model.py")
    print("3. Run detection: python emotion_detection.py")
    print("4. Test setup: python test_model.py")
    print("="*60)

if __name__ == '__main__':
    main()
