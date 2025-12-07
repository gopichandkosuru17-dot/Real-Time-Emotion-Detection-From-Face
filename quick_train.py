"""
Quick Training Script
=====================
Trains a model quickly with minimal dataset for immediate testing.
"""

import os
import sys

def quick_setup_and_train():
    """Set up dataset and train model quickly."""
    print("="*60)
    print("Quick Project Setup & Training")
    print("="*60)
    
    # Step 1: Create synthetic dataset if needed
    data_dir = 'data/fer2013/train'
    emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    
    has_data = False
    if os.path.exists(data_dir):
        total = sum(len([f for f in os.listdir(os.path.join(data_dir, emotion))
                        if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                   for emotion in emotion_labels if os.path.exists(os.path.join(data_dir, emotion)))
        if total > 100:  # Minimum threshold
            has_data = True
            print(f"\n✅ Found {total} images in dataset")
    
    if not has_data:
        print("\n📦 Creating synthetic dataset...")
        try:
            from create_synthetic_dataset import generate_synthetic_dataset
            generate_synthetic_dataset(samples_per_emotion=200)
            print("✅ Dataset created!")
        except Exception as e:
            print(f"❌ Error creating dataset: {e}")
            return False
    
    # Step 2: Train model with reduced epochs
    print("\n" + "="*60)
    print("Starting Model Training...")
    print("="*60)
    print("\nThis will take 10-30 minutes depending on your computer.")
    print("Training with reduced epochs for quick results...")
    
    # Import training module
    import train_model
    
    # Temporarily modify training parameters for quick training
    original_epochs = train_model.EPOCHS
    train_model.EPOCHS = 10  # Quick training
    train_model.BATCH_SIZE = 16  # Smaller batch for stability
    
    try:
        # Run training
        train_model.train_model()
        
        # Restore original config
        train_model.EPOCHS = original_epochs
        train_model.BATCH_SIZE = 32
        
        print("\n" + "="*60)
        print("✅ Quick Training Complete!")
        print("="*60)
        print("\nModel saved to: models/emotion_model.h5")
        print("\nYou can now run: python emotion_detection.py")
        print("="*60)
        
        return True
        
    except Exception as e:
        print(f"\n❌ Training error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == '__main__':
    success = quick_setup_and_train()
    sys.exit(0 if success else 1)
