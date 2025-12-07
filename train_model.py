"""
🎓 PREMIUM EMOTION RECOGNITION MODEL TRAINING
=============================================
Advanced CNN architecture with data augmentation for maximum accuracy.
Optimized for real-time performance while maintaining high accuracy.
"""

import os
import numpy as np
from tensorflow import keras
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv2D, MaxPooling2D, Dense, Dropout, Flatten,
    BatchNormalization, Activation
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix

# ================= CONFIGURATION =================
IMG_SIZE = 48
BATCH_SIZE = 32
EPOCHS = 50
NUM_CLASSES = 7
LEARNING_RATE = 0.001

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data", "fer2013")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "emotion_model.h5")

os.makedirs(MODEL_DIR, exist_ok=True)

# ================= ENHANCED DATA LOADING =================
def load_data():
    """Load dataset with comprehensive augmentation."""
    train_path = os.path.join(DATA_DIR, "train")
    val_path = os.path.join(DATA_DIR, "test")
    
    # Fallback to train if test doesn't exist
    if not os.path.exists(val_path):
        val_path = train_path
    
    if not os.path.exists(train_path):
        print("❌ Dataset not found. Please place dataset in:")
        print(f"{DATA_DIR}/train")
        print("\nYou can create a synthetic dataset:")
        print("python create_synthetic_dataset.py")
        return None, None
    
    print("📊 Loading dataset...")
    
    # Training data generator with extensive augmentation
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,           # Rotation
        width_shift_range=0.2,      # Horizontal shift
        height_shift_range=0.2,      # Vertical shift
        shear_range=0.2,             # Shear transformation
        zoom_range=0.2,              # Zoom
        horizontal_flip=True,       # Horizontal flip
        fill_mode='nearest',         # Fill strategy
        brightness_range=[0.8, 1.2], # Brightness variation
        validation_split=0.2         # Use 20% for validation if no test set
    )
    
    # Validation data generator (minimal augmentation)
    val_datagen = ImageDataGenerator(rescale=1./255)
    
    # Check if we have separate test set
    if os.path.exists(os.path.join(DATA_DIR, "test")):
        train_gen = train_datagen.flow_from_directory(
            train_path,
            target_size=(IMG_SIZE, IMG_SIZE),
            color_mode='grayscale',
            class_mode='categorical',
            batch_size=BATCH_SIZE,
            shuffle=True
        )
        
        val_gen = val_datagen.flow_from_directory(
            val_path,
            target_size=(IMG_SIZE, IMG_SIZE),
            color_mode='grayscale',
            class_mode='categorical',
            batch_size=BATCH_SIZE,
            shuffle=False
        )
    else:
        # Use validation split
        train_gen = train_datagen.flow_from_directory(
            train_path,
            target_size=(IMG_SIZE, IMG_SIZE),
            color_mode='grayscale',
            class_mode='categorical',
            batch_size=BATCH_SIZE,
            shuffle=True,
            subset='training'
        )
        
        val_gen = train_datagen.flow_from_directory(
            train_path,
            target_size=(IMG_SIZE, IMG_SIZE),
            color_mode='grayscale',
            class_mode='categorical',
            batch_size=BATCH_SIZE,
            shuffle=False,
            subset='validation'
        )
    
    print(f"✅ Training samples: {train_gen.samples}")
    print(f"✅ Validation samples: {val_gen.samples}")
    
    return train_gen, val_gen

# ================= PREMIUM MODEL ARCHITECTURE =================
def build_premium_model():
    """
    Build advanced CNN model optimized for emotion recognition.
    Uses deep architecture with batch normalization and dropout.
    """
    model = Sequential([
        # First Conv Block
        Conv2D(64, (3, 3), padding='same', input_shape=(IMG_SIZE, IMG_SIZE, 1)),
        BatchNormalization(),
        Activation('relu'),
        Conv2D(64, (3, 3), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        MaxPooling2D(pool_size=(2, 2), strides=2),
        Dropout(0.25),
        
        # Second Conv Block
        Conv2D(128, (3, 3), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        Conv2D(128, (3, 3), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        MaxPooling2D(pool_size=(2, 2), strides=2),
        Dropout(0.25),
        
        # Third Conv Block
        Conv2D(256, (3, 3), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        Conv2D(256, (3, 3), padding='same'),
        BatchNormalization(),
        Activation('relu'),
        MaxPooling2D(pool_size=(2, 2), strides=2),
        Dropout(0.25),
        
        # Flatten and Dense Layers
        Flatten(),
        Dense(512),
        BatchNormalization(),
        Activation('relu'),
        Dropout(0.5),
        
        Dense(256),
        BatchNormalization(),
        Activation('relu'),
        Dropout(0.5),
        
        # Output Layer
        Dense(NUM_CLASSES, activation='softmax')
    ])
    
    return model

# ================= TRAINING FUNCTION =================
def train_model():
    """Train the premium emotion recognition model."""
    print("="*70)
    print("🎓 PREMIUM EMOTION RECOGNITION MODEL TRAINING")
    print("="*70)
    
    # Load data
    train_gen, val_gen = load_data()
    
    if train_gen is None or val_gen is None:
        print("❌ Training stopped because dataset is missing.")
        return
    
    # Build model
    print("\n🏗️  Building premium model architecture...")
    model = build_premium_model()
    
    # Compile with optimized settings
    model.compile(
        optimizer=Adam(learning_rate=LEARNING_RATE),
        loss='categorical_crossentropy',
        metrics=['accuracy', 'top_3_accuracy']
    )
    
    print("\n📋 Model Summary:")
    model.summary()
    
    # Callbacks for better training
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-7,
            verbose=1
        ),
        ModelCheckpoint(
            MODEL_PATH,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1
        )
    ]
    
    print("\n" + "="*70)
    print("🚀 Starting Training...")
    print("="*70)
    print(f"Epochs: {EPOCHS}")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print("="*70)
    
    # Train model
    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )
    
    # Save final model
    model.save(MODEL_PATH)
    print(f"\n✅ Model saved to: {MODEL_PATH}")
    
    # Generate visualizations
    plot_training_history(history)
    
    # Evaluate model
    evaluate_model(model, val_gen)
    
    print("\n" + "="*70)
    print("🎉 TRAINING COMPLETE!")
    print("="*70)

def plot_training_history(history):
    """Plot training history with premium visualizations."""
    print("\n📊 Generating training visualizations...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Premium Emotion Recognition - Training History', 
                 fontsize=16, fontweight='bold')
    
    # Accuracy
    axes[0, 0].plot(history.history['accuracy'], label='Training', linewidth=2, color='#00d4ff')
    axes[0, 0].plot(history.history['val_accuracy'], label='Validation', linewidth=2, color='#ff00ff')
    axes[0, 0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Loss
    axes[0, 1].plot(history.history['loss'], label='Training', linewidth=2, color='#00d4ff')
    axes[0, 1].plot(history.history['val_loss'], label='Validation', linewidth=2, color='#ff00ff')
    axes[0, 1].set_title('Model Loss', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Top-3 Accuracy
    if 'top_3_accuracy' in history.history:
        axes[1, 0].plot(history.history['top_3_accuracy'], label='Training', linewidth=2, color='#00d4ff')
        axes[1, 0].plot(history.history['val_top_3_accuracy'], label='Validation', linewidth=2, color='#ff00ff')
        axes[1, 0].set_title('Top-3 Accuracy', fontsize=14, fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Top-3 Accuracy')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, 'training_history.png'), dpi=300, bbox_inches='tight')
    print("✅ Training history saved to models/training_history.png")
    plt.close()

def evaluate_model(model, val_gen):
    """Evaluate model and generate confusion matrix."""
    print("\n📈 Evaluating model...")
    
    # Get predictions
    predictions = model.predict(val_gen, verbose=0)
    y_pred = np.argmax(predictions, axis=1)
    y_true = val_gen.classes
    
    # Classification report
    class_names = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']
    print("\n📊 Classification Report:")
    print(classification_report(y_true, y_pred, target_names=class_names))
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, 'confusion_matrix.png'), dpi=300, bbox_inches='tight')
    print("✅ Confusion matrix saved to models/confusion_matrix.png")
    plt.close()

# ================= MAIN =================
if __name__ == "__main__":
    train_model()
