# 🎭 Real-Time Emotion Detection AI System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

**A premium, industry-grade real-time emotion detection system with stunning visual interface**

[Features](#-features) • [Quick Start](#-quick-start) • [Installation](#-installation) • [Usage](#-usage) • [Demo](#-demo)

</div>

---

## ✨ Features

### 🎨 Premium Visual Interface
- **Modern UI**: Futuristic dark theme with bright cyan/magenta gradient accents
- **Animated Glowing Borders**: Pulsing gradient borders on video frame
- **Colorful Emoji Overlays**: Each emotion gets its own emoji (😊😢😠😲😨🤢😐)
- **Animated Bounding Boxes**: Pulsing glow effects with corner accents
- **Real-Time Dashboard**: Live emotion statistics with animated charts

### 🚀 Advanced AI Technology
- **Deep Learning**: Advanced CNN architecture with batch normalization
- **7 Emotion Recognition**: Happy, Sad, Angry, Surprise, Fear, Disgust, Neutral
- **Face Detection**: MTCNN for accurate multi-face detection
- **Face Tracking**: Stable predictions with no flickering
- **Prediction Smoothing**: Smooth, stable emotion detection

### 📊 Real-Time Performance
- **Live Statistics**: Real-time emotion probability bars
- **FPS Counter**: Performance monitoring
- **Optimized Rendering**: Hardware-accelerated graphics
- **Smooth 30+ FPS**: Optimized for real-time performance

---

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- Webcam/Camera
- 4GB+ RAM (8GB recommended)

### Installation

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd emotion-detection
   ```

2. **Create virtual environment** (Recommended)
   ```bash
   python -m venv venv
   venv\Scripts\activate  # Windows
   # or
   source venv/bin/activate  # Linux/Mac
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Quick Setup** (Optional - Creates synthetic dataset and trains model)
   ```bash
   python quick_train.py
   ```

5. **Run the application**
   ```bash
   python emotion_detection.py
   ```

---

## 📖 Detailed Installation

### Option 1: Use Pre-trained Model

If you have a trained model at `models/emotion_model.h5`, simply run:
```bash
python emotion_detection.py
```

### Option 2: Train Your Own Model

1. **Download FER2013 Dataset**
   - Visit: https://www.kaggle.com/datasets/msambare/fer2013
   - Download and extract to `data/fer2013/`
   - Organize as: `data/fer2013/train/EmotionName/*.jpg`

   **OR use automatic download:**
   ```bash
   python setup_kaggle.py          # Setup Kaggle API first
   python download_dataset_auto.py # Automatic download
   ```

2. **Train the Model**
   ```bash
   python train_model.py
   ```
   - Training takes 1-3 hours depending on hardware
   - Model saved to `models/emotion_model.h5`

3. **Run Application**
   ```bash
   python emotion_detection.py
   ```

---

## 🎮 Usage

### Running the Application

1. **Launch**: Run `python emotion_detection.py`
2. **Start Detection**: Click "🚀 START DETECTION"
3. **View Results**:
   - **Left Panel**: Live webcam with emotion detection
     - Glowing colored boxes around faces
     - Emoji overlays above faces
     - Emotion labels with confidence
   - **Right Panel**: Real-time dashboard
     - Emotion statistics chart
     - Confidence meters for each emotion
     - FPS counter
4. **Stop**: Click "⏹ STOP" when done

### Emotion Colors

| Emotion | Color | Emoji |
|---------|-------|-------|
| Angry | Bright Red | 😠 |
| Disgust | Bright Green | 🤢 |
| Fear | Bright Purple | 😨 |
| Happy | Gold | 😊 |
| Sad | Bright Blue | 😢 |
| Surprise | Orange | 😲 |
| Neutral | Silver | 😐 |

---

## 📁 Project Structure

```
emotion-detection/
│
├── 📄 Core Application
│   ├── emotion_detection.py      # Main application (Premium UI)
│   ├── emoji_overlay.py          # Emoji rendering component
│   └── train_model.py            # Model training script
│
├── 📄 Helper Scripts
│   ├── test_model.py             # System testing
│   ├── quick_train.py            # Quick training setup
│   ├── create_synthetic_dataset.py # Synthetic dataset generator
│   ├── setup_kaggle.py           # Kaggle API setup
│   └── download_dataset_auto.py  # Auto dataset download
│
├── 📄 Configuration
│   ├── requirements.txt          # Python dependencies
│   ├── .gitignore                # Git ignore rules
│   └── README.md                 # This file
│
├── 📁 models/                     # Trained models (excluded from git)
│   └── emotion_model.h5          # Trained model (after training)
│
└── 📁 data/                       # Dataset directory (excluded from git)
    └── fer2013/
        └── train/                 # Training images by emotion
```

---

## 🧠 Model Architecture

### Training Features
- **Advanced CNN**: Deep architecture with batch normalization
- **Data Augmentation**: Rotation, shifting, zooming, brightness adjustment
- **Transfer Learning Ready**: Can be upgraded to EfficientNet/MobileNet
- **Callbacks**: Early stopping, learning rate reduction, checkpointing
- **Visualization**: Training history plots and confusion matrix

### Preprocessing
- Histogram equalization for better contrast
- Grayscale conversion (48x48 input)
- Normalization (0-1 range)
- Prediction smoothing for stability

---

## 🎬 Demo & Portfolio

### For LinkedIn Demo Video

See `DEMO_SCRIPT.md` for a complete demo script and LinkedIn post template.

**Key Points to Highlight:**
- Advanced AI with deep learning
- Real-time performance (30+ FPS)
- Multiple face detection
- Professional, modern UI
- Stable predictions with face tracking

---

## 🛠️ Development

### Testing
```bash
python test_model.py
```
Checks dependencies, model loading, and camera access.

### VS Code Setup
- Workspace settings in `.vscode/settings.json`
- Debug configurations in `.vscode/launch.json`

### Customization
Edit `CONFIG` dictionary in `emotion_detection.py`:
- Model path
- Image size
- Emotion labels
- Color scheme
- Performance settings

---

## 📊 Performance Optimization

### Tips for Better Performance
- Close other applications using camera
- Reduce image size in CONFIG (48x48 is optimal)
- Use GPU for training (optional)
- Adjust prediction smoothing for stability vs. responsiveness

### System Requirements
- **Minimum**: 4GB RAM, CPU-only
- **Recommended**: 8GB RAM, GPU for training
- **Optimal**: 16GB RAM, NVIDIA GPU

---

## 🐛 Troubleshooting

### Camera Not Working
- Close other apps using the camera
- Check camera permissions
- Try changing camera index in code (0 → 1)

### Model Not Found
- Train model: `python train_model.py`
- Or use quick setup: `python quick_train.py`

### Import Errors
- Ensure virtual environment is activated
- Run: `pip install -r requirements.txt`
- Check Python version (3.8+)

### Low FPS
- Close other applications
- Reduce image size in CONFIG
- Disable some visual effects

---

## 📝 License

This project is open source and available under the MIT License.

---

## 🙏 Acknowledgments

- **FER2013 Dataset**: Emotion recognition dataset
- **MTCNN**: Face detection library
- **TensorFlow/Keras**: Deep learning framework
- **PyQt5**: GUI framework
- **OpenCV**: Computer vision library

---

## 📧 Contact

For questions, issues, or contributions, please open an issue on GitHub.

---

<div align="center">

**Built with ❤️ for portfolio showcase**

⭐ Star this repo if you find it useful!

</div>
