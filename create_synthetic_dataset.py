"""
Synthetic Dataset Generator
==========================
Creates a small synthetic dataset for immediate testing and demonstration.
This allows the project to work without downloading the full FER2013 dataset.
"""

import os
import cv2
import numpy as np
from tqdm import tqdm

def create_synthetic_face(emotion_idx, size=(224, 224)):
    """Create a synthetic face image with emotion-like features."""
    img = np.zeros((*size, 3), dtype=np.uint8)
    
    # Base skin color
    skin_color = (180, 150, 130)
    img.fill(255)
    img = cv2.rectangle(img, (50, 50), (size[0]-50, size[1]-50), skin_color, -1)
    
    # Face shape (oval)
    center = (size[0]//2, size[1]//2)
    axes = (size[0]//3, size[1]//2)
    cv2.ellipse(img, center, axes, 0, 0, 360, skin_color, -1)
    
    # Eyes
    eye_y = size[1]//2 - 30
    left_eye = (size[0]//2 - 40, eye_y)
    right_eye = (size[0]//2 + 40, eye_y)
    
    # Mouth position based on emotion
    mouth_y = size[1]//2 + 40
    
    if emotion_idx == 0:  # Angry
        # Angry eyebrows (downward)
        cv2.line(img, (left_eye[0]-15, eye_y-15), (left_eye[0]+10, eye_y-5), (0, 0, 0), 3)
        cv2.line(img, (right_eye[0]-10, eye_y-5), (right_eye[0]+15, eye_y-15), (0, 0, 0), 3)
        # Angry mouth (frown)
        cv2.ellipse(img, (center[0], mouth_y), (30, 15), 0, 0, 180, (0, 0, 0), 3)
        
    elif emotion_idx == 1:  # Disgust
        # Disgusted expression
        cv2.circle(img, left_eye, 8, (0, 0, 0), -1)
        cv2.circle(img, right_eye, 8, (0, 0, 0), -1)
        cv2.ellipse(img, (center[0], mouth_y), (20, 10), 0, 0, 180, (0, 0, 0), 2)
        
    elif emotion_idx == 2:  # Fear
        # Wide eyes, open mouth
        cv2.circle(img, left_eye, 12, (0, 0, 0), -1)
        cv2.circle(img, right_eye, 12, (0, 0, 0), -1)
        cv2.ellipse(img, (center[0], mouth_y+10), (15, 20), 0, 0, 360, (0, 0, 0), 2)
        
    elif emotion_idx == 3:  # Happy
        # Happy eyes (slightly closed)
        cv2.ellipse(img, left_eye, (10, 5), 0, 0, 180, (0, 0, 0), 2)
        cv2.ellipse(img, right_eye, (10, 5), 0, 0, 180, (0, 0, 0), 2)
        # Happy mouth (smile)
        cv2.ellipse(img, (center[0], mouth_y), (30, 15), 0, 180, 360, (0, 0, 0), 3)
        
    elif emotion_idx == 4:  # Sad
        # Sad eyes
        cv2.circle(img, left_eye, 8, (0, 0, 0), -1)
        cv2.circle(img, right_eye, 8, (0, 0, 0), -1)
        # Sad mouth (frown)
        cv2.ellipse(img, (center[0], mouth_y), (30, 15), 0, 0, 180, (0, 0, 0), 3)
        
    elif emotion_idx == 5:  # Surprise
        # Wide open eyes
        cv2.circle(img, left_eye, 15, (0, 0, 0), -1)
        cv2.circle(img, right_eye, 15, (0, 0, 0), -1)
        # Open mouth (O shape)
        cv2.ellipse(img, (center[0], mouth_y+5), (20, 25), 0, 0, 360, (0, 0, 0), 2)
        
    else:  # Neutral
        # Neutral expression
        cv2.circle(img, left_eye, 8, (0, 0, 0), -1)
        cv2.circle(img, right_eye, 8, (0, 0, 0), -1)
        cv2.line(img, (center[0]-20, mouth_y), (center[0]+20, mouth_y), (0, 0, 0), 2)
    
    # Add some noise for realism
    noise = np.random.randint(-10, 10, img.shape, dtype=np.int16)
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    return img

def generate_synthetic_dataset(output_dir='data/fer2013/train', samples_per_emotion=200):
    """Generate synthetic dataset for all emotions."""
    emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    
    print("="*60)
    print("Generating Synthetic Dataset")
    print("="*60)
    print(f"\nCreating {samples_per_emotion} samples per emotion...")
    print(f"Total images: {samples_per_emotion * 7}")
    
    # Create directories
    for emotion in emotion_labels:
        emotion_dir = os.path.join(output_dir, emotion)
        os.makedirs(emotion_dir, exist_ok=True)
    
    # Generate images
    total = 0
    for emotion_idx, emotion in enumerate(emotion_labels):
        print(f"\nGenerating {emotion} images...")
        emotion_dir = os.path.join(output_dir, emotion)
        
        for i in tqdm(range(samples_per_emotion), desc=emotion):
            # Create synthetic face
            img = create_synthetic_face(emotion_idx)
            
            # Add variations
            # Random brightness
            brightness = np.random.randint(-20, 20)
            img = cv2.convertScaleAbs(img, alpha=1, beta=brightness)
            
            # Random slight rotation
            angle = np.random.uniform(-5, 5)
            center = (img.shape[1]//2, img.shape[0]//2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            img = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))
            
            # Save image
            img_path = os.path.join(emotion_dir, f"{emotion}_{i:04d}.jpg")
            cv2.imwrite(img_path, img)
            total += 1
    
    print(f"\n✅ Generated {total} synthetic images!")
    print(f"Dataset saved to: {output_dir}")
    print("\nNote: This is a synthetic dataset for testing.")
    print("For better accuracy, use the real FER2013 dataset.")
    print("="*60)
    
    return total

def main():
    """Main function."""
    output_dir = 'data/fer2013/train'
    os.makedirs(output_dir, exist_ok=True)
    
    # Check if dataset already exists
    emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    existing_count = 0
    
    for emotion in emotion_labels:
        emotion_dir = os.path.join(output_dir, emotion)
        if os.path.exists(emotion_dir):
            count = len([f for f in os.listdir(emotion_dir) 
                        if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
            existing_count += count
    
    if existing_count > 0:
        print(f"Found {existing_count} existing images in dataset.")
        response = input("Generate additional synthetic images? (y/n): ").strip().lower()
        if response != 'y':
            print("Skipping generation.")
            return
    
    # Generate dataset
    samples = input("\nEnter samples per emotion (default 200, recommended 200-500): ").strip()
    samples_per_emotion = int(samples) if samples.isdigit() else 200
    
    generate_synthetic_dataset(output_dir, samples_per_emotion)

if __name__ == '__main__':
    main()
