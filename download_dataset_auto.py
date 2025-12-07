"""
Automatic FER2013 Dataset Download Script
=========================================
This script automatically downloads and organizes the FER2013 dataset
using the Kaggle API.

Requirements:
1. Kaggle account (free)
2. Kaggle API credentials (kaggle.json file)
3. kaggle package installed: pip install kaggle
"""

import os
import zipfile
import shutil
from pathlib import Path

def check_kaggle_credentials():
    """Check if Kaggle API credentials are set up."""
    kaggle_dir = Path.home() / '.kaggle'
    kaggle_json = kaggle_dir / 'kaggle.json'
    
    if not kaggle_json.exists():
        print("\n" + "="*60)
        print("Kaggle API Credentials Not Found!")
        print("="*60)
        print("\nTo download the dataset automatically, you need:")
        print("1. A Kaggle account (free): https://www.kaggle.com/")
        print("2. Kaggle API credentials:")
        print("   a. Go to: https://www.kaggle.com/settings")
        print("   b. Click 'Create New API Token'")
        print("   c. This downloads kaggle.json")
        print("   d. Place it in: ~/.kaggle/kaggle.json")
        print("      (or C:\\Users\\YourUsername\\.kaggle\\kaggle.json on Windows)")
        print("\nAlternatively, you can download manually from:")
        print("https://www.kaggle.com/datasets/msambare/fer2013")
        print("="*60)
        return False
    
    # Set permissions (required on Linux/Mac)
    if os.name != 'nt':  # Not Windows
        os.chmod(kaggle_json, 0o600)
    
    return True

def download_with_kaggle_api():
    """Download FER2013 dataset using Kaggle API."""
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        
        print("\n" + "="*60)
        print("Downloading FER2013 Dataset via Kaggle API")
        print("="*60)
        
        # Initialize Kaggle API
        api = KaggleApi()
        api.authenticate()
        
        # Dataset identifier
        dataset = 'msambare/fer2013'
        output_dir = 'data/fer2013'
        
        print(f"\nDownloading dataset: {dataset}")
        print(f"Output directory: {output_dir}")
        print("\nThis may take several minutes (dataset is ~1.5 GB)...")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Download dataset
        api.dataset_download_files(
            dataset,
            path=output_dir,
            unzip=True
        )
        
        print("\n✅ Dataset downloaded successfully!")
        
        # Organize the dataset
        organize_downloaded_dataset(output_dir)
        
        return True
        
    except ImportError:
        print("\n❌ Kaggle package not installed!")
        print("Install it with: pip install kaggle")
        return False
    except Exception as e:
        print(f"\n❌ Error downloading dataset: {e}")
        print("\nYou can download manually from:")
        print("https://www.kaggle.com/datasets/msambare/fer2013")
        return False

def organize_downloaded_dataset(data_dir):
    """Organize downloaded dataset into proper folder structure."""
    print("\nOrganizing dataset...")
    
    # Check if dataset is already organized
    train_dir = os.path.join(data_dir, 'train')
    if os.path.exists(train_dir):
        # Check if it's already in the right format
        emotion_folders = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        all_exist = all(os.path.exists(os.path.join(train_dir, emotion)) for emotion in emotion_folders)
        
        if all_exist:
            print("✅ Dataset is already organized!")
            return
    
    # If dataset came as CSV, convert it
    csv_path = os.path.join(data_dir, 'fer2013.csv')
    if os.path.exists(csv_path):
        print("Found CSV file, converting to image folders...")
        convert_csv_to_folders(csv_path, data_dir)
    else:
        print("⚠️  Dataset structure may need manual organization.")
        print("Expected structure: data/fer2013/train/EmotionName/*.jpg")

def convert_csv_to_folders(csv_path, output_dir):
    """Convert FER2013 CSV to folder structure."""
    try:
        import pandas as pd
        import cv2
        import numpy as np
        
        print("Reading CSV file...")
        df = pd.read_csv(csv_path)
        
        emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        
        # Create directories
        train_dir = os.path.join(output_dir, 'train')
        for emotion in emotion_labels:
            os.makedirs(os.path.join(train_dir, emotion), exist_ok=True)
        
        print("Converting images...")
        from tqdm import tqdm
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
            if row['Usage'] != 'Training':
                continue
            
            # Parse pixels
            pixels = np.array(row['pixels'].split(), dtype=np.uint8)
            img = pixels.reshape(48, 48)
            
            # Convert to RGB
            img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            
            # Resize to 224x224
            img_resized = cv2.resize(img_rgb, (224, 224))
            
            # Get emotion label
            emotion = emotion_labels[row['emotion']]
            
            # Save image
            img_path = os.path.join(train_dir, emotion, f"{idx}.jpg")
            cv2.imwrite(img_path, img_resized)
        
        print(f"\n✅ Dataset organized in {train_dir}")
        
    except ImportError:
        print("⚠️  pandas, cv2, or tqdm not available. Skipping CSV conversion.")
        print("Please organize the dataset manually.")

def main():
    """Main function."""
    print("="*60)
    print("FER2013 Dataset Auto-Download Script")
    print("="*60)
    
    # Check if dataset already exists
    data_dir = 'data/fer2013'
    train_dir = os.path.join(data_dir, 'train')
    
    if os.path.exists(train_dir):
        emotion_folders = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        all_exist = all(os.path.exists(os.path.join(train_dir, emotion)) for emotion in emotion_folders)
        
        if all_exist:
            image_count = sum(len([f for f in os.listdir(os.path.join(train_dir, emotion))
                                  if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                            for emotion in emotion_folders)
            
            if image_count > 0:
                print(f"\n✅ Dataset already exists with {image_count} images!")
                print("Skipping download.")
                return
    
    # Check Kaggle credentials
    if not check_kaggle_credentials():
        print("\n⚠️  Cannot download automatically without Kaggle API credentials.")
        print("\nTo set up Kaggle API, run:")
        print("  python setup_kaggle.py")
        print("\nOr download manually and use:")
        print("  python setup_dataset.py")
        return
    
    # Ask user if they want to download
    print("\n" + "="*60)
    response = input("Do you want to download the FER2013 dataset now? (y/n): ").strip().lower()
    
    if response == 'y':
        download_with_kaggle_api()
    else:
        print("\nDownload cancelled.")
        print("You can run this script again later, or download manually from:")
        print("https://www.kaggle.com/datasets/msambare/fer2013")

if __name__ == '__main__':
    main()
