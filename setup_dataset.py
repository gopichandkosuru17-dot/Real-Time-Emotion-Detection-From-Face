"""
Dataset Setup Script
====================
This script helps set up the FER2013 dataset from a downloaded ZIP file.
Works with both Kaggle API download and manual download.
"""

import os
import zipfile
import shutil
from pathlib import Path

def setup_from_zip(zip_path, output_dir='data/fer2013'):
    """Extract and organize dataset from ZIP file."""
    print(f"\nExtracting dataset from: {zip_path}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Extract ZIP
    print("Extracting files...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(output_dir)
    
    print("✅ Extraction complete!")
    
    # Organize dataset
    organize_dataset(output_dir)
    
    return True

def organize_dataset(data_dir):
    """Organize dataset into proper folder structure."""
    print("\nOrganizing dataset...")
    
    train_dir = os.path.join(data_dir, 'train')
    
    # Check if already organized
    emotion_folders = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    if os.path.exists(train_dir):
        all_exist = all(os.path.exists(os.path.join(train_dir, emotion)) 
                       for emotion in emotion_folders)
        if all_exist:
            # Count images
            total = sum(len([f for f in os.listdir(os.path.join(train_dir, emotion))
                           if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                      for emotion in emotion_folders)
            if total > 0:
                print(f"✅ Dataset already organized with {total} images!")
                return
    
    # Check for CSV file
    csv_path = os.path.join(data_dir, 'fer2013.csv')
    if os.path.exists(csv_path):
        print("Found CSV file, converting to image folders...")
        convert_csv_to_folders(csv_path, data_dir)
        return
    
    # Check if images are in subdirectories
    if os.path.exists(train_dir):
        # Check structure
        subdirs = [d for d in os.listdir(train_dir) 
                  if os.path.isdir(os.path.join(train_dir, d))]
        
        if len(subdirs) > 0:
            print(f"Found {len(subdirs)} subdirectories in train folder")
            print("Dataset structure looks good!")
            return
    
    print("⚠️  Dataset may need manual organization.")
    print("Expected: data/fer2013/train/EmotionName/*.jpg")

def convert_csv_to_folders(csv_path, output_dir):
    """Convert FER2013 CSV to folder structure."""
    try:
        import pandas as pd
        import cv2
        import numpy as np
        from tqdm import tqdm
        
        print("Reading CSV file...")
        df = pd.read_csv(csv_path)
        
        emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        
        # Create directories
        train_dir = os.path.join(output_dir, 'train')
        for emotion in emotion_labels:
            os.makedirs(os.path.join(train_dir, emotion), exist_ok=True)
        
        print("Converting images (this may take a while)...")
        
        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Processing"):
            if row['Usage'] != 'Training':
                continue
            
            try:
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
            except Exception as e:
                continue
        
        print(f"\n✅ Dataset organized in {train_dir}")
        
    except ImportError as e:
        print(f"❌ Missing required package: {e}")
        print("Install with: pip install pandas opencv-python tqdm")
    except Exception as e:
        print(f"❌ Error converting CSV: {e}")

def main():
    """Main function."""
    print("="*60)
    print("FER2013 Dataset Setup Script")
    print("="*60)
    
    print("\nThis script helps set up the FER2013 dataset.")
    print("\nOptions:")
    print("1. Extract from downloaded ZIP file")
    print("2. Convert CSV file to image folders")
    print("3. Check if dataset is already set up")
    
    # Check if dataset already exists
    data_dir = 'data/fer2013'
    train_dir = os.path.join(data_dir, 'train')
    
    if os.path.exists(train_dir):
        emotion_folders = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
        all_exist = all(os.path.exists(os.path.join(train_dir, emotion)) 
                       for emotion in emotion_folders)
        
        if all_exist:
            total = sum(len([f for f in os.listdir(os.path.join(train_dir, emotion))
                           if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                      for emotion in emotion_folders)
            
            if total > 0:
                print(f"\n✅ Dataset already set up with {total} images!")
                return
    
    print("\n" + "="*60)
    choice = input("\nEnter choice (1=ZIP, 2=CSV, 3=Check, or Enter to exit): ").strip()
    
    if choice == '1':
        zip_path = input("Enter path to downloaded ZIP file: ").strip().strip('"')
        if os.path.exists(zip_path):
            setup_from_zip(zip_path)
        else:
            print(f"❌ File not found: {zip_path}")
    
    elif choice == '2':
        csv_path = input("Enter path to fer2013.csv file: ").strip().strip('"')
        if os.path.exists(csv_path):
            convert_csv_to_folders(csv_path, data_dir)
        else:
            print(f"❌ File not found: {csv_path}")
    
    elif choice == '3':
        organize_dataset(data_dir)
    
    else:
        print("Exiting...")

if __name__ == '__main__':
    main()
