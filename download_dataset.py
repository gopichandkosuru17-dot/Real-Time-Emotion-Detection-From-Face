"""
Dataset Download Helper Script
===============================
This script helps download and organize the FER2013 dataset for training.

Note: This is a helper script. The actual dataset should be downloaded from Kaggle.
"""

import os
import requests
import zipfile
import shutil
from pathlib import Path

def download_file(url, filename):
    """Download a file with progress bar."""
    print(f"Downloading {filename}...")
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get('content-length', 0))
    
    with open(filename, 'wb') as f:
        downloaded = 0
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    percent = (downloaded / total_size) * 100
                    print(f"\rProgress: {percent:.1f}%", end='')
    print("\nDownload complete!")

def organize_fer2013_dataset(csv_path, output_dir):
    """
    Organize FER2013 CSV dataset into folder structure.
    FER2013 CSV format: emotion,pixels,Usage
    """
    import pandas as pd
    import cv2
    import numpy as np
    
    print("Reading FER2013 CSV...")
    df = pd.read_csv(csv_path)
    
    emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    
    # Create directories
    train_dir = os.path.join(output_dir, 'train')
    for emotion in emotion_labels:
        os.makedirs(os.path.join(train_dir, emotion), exist_ok=True)
    
    print("Processing images...")
    for idx, row in df.iterrows():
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
        cv2.imwrite(img_path, img_rgb)
        
        if (idx + 1) % 1000 == 0:
            print(f"Processed {idx + 1} images...")
    
    print(f"Dataset organized in {output_dir}")

def main():
    """Main function."""
    print("="*60)
    print("FER2013 Dataset Download Helper")
    print("="*60)
    print("\nThis script helps organize the FER2013 dataset.")
    print("\nTo download the dataset:")
    print("1. Visit: https://www.kaggle.com/datasets/msambare/fer2013")
    print("2. Download the dataset (requires Kaggle account)")
    print("3. Extract the CSV file")
    print("4. Run this script with the CSV path")
    print("\n" + "="*60)
    
    csv_path = input("\nEnter path to fer2013.csv (or press Enter to skip): ").strip()
    
    if csv_path and os.path.exists(csv_path):
        output_dir = "data/fer2013"
        os.makedirs(output_dir, exist_ok=True)
        organize_fer2013_dataset(csv_path, output_dir)
        print("\nDataset organized successfully!")
    else:
        print("\nNo CSV file provided. Please download the dataset manually.")
        print("\nAlternative: Organize your own dataset as:")
        print("data/fer2013/train/Angry/*.jpg")
        print("data/fer2013/train/Happy/*.jpg")
        print("... (for each emotion)")

if __name__ == '__main__':
    main()
