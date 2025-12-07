"""
🎭 PREMIUM REAL-TIME EMOTION DETECTION SYSTEM
==============================================
Industry-Grade AI Emotion Recognition with Stunning Visual Interface
Designed for Portfolio Showcase & Recruiter Impressions
"""

import cv2
import numpy as np
from tensorflow import keras
from mtcnn import MTCNN
import time
from collections import deque
import math
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QLabel, QPushButton, QFrame
)
from PyQt5.QtCore import Qt, pyqtSignal, QThread, QTimer, QRect
from PyQt5.QtGui import (
    QImage, QPixmap, QFont, QColor, QPainter, QBrush,
    QLinearGradient
)
from emoji_overlay import EmojiOverlay
import sys
import os

# ================= PREMIUM CONFIGURATION =================
CONFIG = {
    'model_path': 'models/emotion_model.h5',
    'img_size': (48, 48),
    'emotion_labels': ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral'],
    
    # 🎨 Premium Color Scheme - Bright & Eye-Catching
    'emotion_colors': {
        'Angry': (255, 50, 50),        # Bright Red
        'Disgust': (50, 200, 50),      # Bright Green
        'Fear': (200, 50, 200),        # Bright Purple
        'Happy': (255, 215, 0),        # Gold/Yellow
        'Sad': (50, 150, 255),         # Bright Blue
        'Surprise': (255, 140, 0),     # Orange
        'Neutral': (180, 180, 180)     # Silver
    },
    
    # 😊 Emoji Overlays for Each Emotion
    'emotion_emojis': {
        'Angry': '😠',
        'Disgust': '🤢',
        'Fear': '😨',
        'Happy': '😊',
        'Sad': '😢',
        'Surprise': '😲',
        'Neutral': '😐'
    },
    
    # ⚙️ Performance Settings
    'fps_buffer_size': 30,
    'min_face_size': 50,
    'prediction_smoothing': 0.7,  # Smooth predictions (0-1)
    'glow_intensity': 15,          # Glow effect intensity
    'animation_speed': 0.1,        # Animation smoothness
}

# ================= ENHANCED MODEL PREDICTOR =================
class PremiumEmotionPredictor:
    """Advanced emotion predictor with preprocessing and smoothing."""
    
    def __init__(self, model_path):
        print("🚀 Loading Premium Emotion Detection Model...")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"❌ Model not found at {model_path}\n"
                "Please train the model first: python train_model.py"
            )
        
        # Load model
        self.model = keras.models.load_model(model_path)
        
        # Warmup for faster inference
        dummy_input = np.zeros((1, 48, 48, 1), dtype=np.float32)
        self.model.predict(dummy_input, verbose=0)
        
        # Prediction smoothing for stable results
        self.previous_predictions = {}
        self.face_tracker = {}  # Track faces across frames
        self.next_face_id = 0
        
        print("✅ Premium Model Loaded Successfully!")
    
    def preprocess_face(self, face_roi):
        """Enhanced preprocessing for better accuracy."""
        # Convert to grayscale
        face_gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        
        # Apply histogram equalization for better contrast
        face_gray = cv2.equalizeHist(face_gray)
        
        # Resize to model input size
        face_resized = cv2.resize(face_gray, CONFIG['img_size'])
        
        # Normalize
        face_norm = face_resized.astype(np.float32) / 255.0
        
        # Add channel dimension
        face_norm = np.expand_dims(face_norm, axis=-1)
        face_norm = np.expand_dims(face_norm, axis=0)
        
        return face_norm
    
    def predict_emotion(self, face_roi, face_id=None):
        """Predict emotion with smoothing for stable results."""
        # Preprocess
        face_input = self.preprocess_face(face_roi)
        
        # Predict
        predictions = self.model.predict(face_input, verbose=0)[0]
        
        # Apply smoothing for stable predictions
        if face_id is not None and face_id in self.previous_predictions:
            prev_pred = self.previous_predictions[face_id]
            predictions = (
                CONFIG['prediction_smoothing'] * prev_pred +
                (1 - CONFIG['prediction_smoothing']) * predictions
            )
        
        if face_id is not None:
            self.previous_predictions[face_id] = predictions
        
        # Get emotion and confidence
        emotion_idx = np.argmax(predictions)
        emotion = CONFIG['emotion_labels'][emotion_idx]
        confidence = float(predictions[emotion_idx])
        
        # Get all probabilities
        probabilities = {
            label: float(prob)
            for label, prob in zip(CONFIG['emotion_labels'], predictions)
        }
        
        return emotion, confidence, probabilities

# ================= VIDEO PROCESSOR WITH FACE TRACKING =================
class PremiumVideoProcessor(QThread):
    """Advanced video processor with face tracking and optimization."""
    
    frame_processed = pyqtSignal(np.ndarray, list)
    fps_updated = pyqtSignal(float)
    
    def __init__(self):
        super().__init__()
        self.cap = None
        self.detector = MTCNN()
        self.predictor = None
        self.running = False
        self.fps_buffer = deque(maxlen=CONFIG['fps_buffer_size'])
        self.face_tracker = {}
        self.next_face_id = 0
    
    def initialize(self):
        """Initialize camera and model."""
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                raise Exception("Camera not accessible")
            
            # Optimize camera settings
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            # Load model
            self.predictor = PremiumEmotionPredictor(CONFIG['model_path'])
            
            return True
        except Exception as e:
            print(f"❌ Initialization error: {e}")
            return False
    
    def track_faces(self, detected_faces):
        """Track faces across frames for stable IDs."""
        if not detected_faces:
            return []
        
        current_centers = []
        for face in detected_faces:
            x, y, w, h = face['box']
            center = (x + w//2, y + h//2)
            current_centers.append((center, face))
        
        # Match with existing faces
        matched_faces = []
        used_ids = set()
        
        for center, face in current_centers:
            best_match_id = None
            best_distance = float('inf')
            
            for face_id, prev_center in self.face_tracker.items():
                if face_id in used_ids:
                    continue
                
                distance = math.sqrt(
                    (center[0] - prev_center[0])**2 +
                    (center[1] - prev_center[1])**2
                )
                
                if distance < 100 and distance < best_distance:
                    best_distance = distance
                    best_match_id = face_id
            
            if best_match_id is not None:
                face['id'] = best_match_id
                used_ids.add(best_match_id)
                self.face_tracker[best_match_id] = center
            else:
                face['id'] = self.next_face_id
                self.face_tracker[self.next_face_id] = center
                self.next_face_id += 1
            
            matched_faces.append(face)
        
        # Remove old faces
        active_ids = {face['id'] for face in matched_faces}
        self.face_tracker = {
            fid: center for fid, center in self.face_tracker.items()
            if fid in active_ids
        }
        
        return matched_faces
    
    def run(self):
        """Main processing loop."""
        self.running = True
        
        while self.running:
            start_time = time.time()
            
            ret, frame = self.cap.read()
            if not ret:
                break
            
            # Mirror effect
            frame = cv2.flip(frame, 1)
            
            # Detect faces
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            detected_faces = self.detector.detect_faces(rgb_frame)
            
            # Track faces and predict
            face_data_list = []
            
            if detected_faces:
                tracked_faces = self.track_faces(detected_faces)
                
                for face_info in tracked_faces:
                    x, y, w, h = face_info['box']
                    confidence_det = face_info.get('confidence', 1.0)
                    
                    # Filter small faces
                    if w < CONFIG['min_face_size'] or h < CONFIG['min_face_size']:
                        continue
                    
                    # Extract face ROI
                    y1, y2 = max(0, y), min(frame.shape[0], y + h)
                    x1, x2 = max(0, x), min(frame.shape[1], x + w)
                    face_roi = frame[y1:y2, x1:x2]
                    
                    if face_roi.size > 0:
                        # Predict emotion
                        emotion, conf, probs = self.predictor.predict_emotion(
                            face_roi, face_id=face_info['id']
                        )
                        
                        face_data = {
                            'box': (x, y, w, h),
                            'emotion': emotion,
                            'confidence': conf,
                            'probabilities': probs,
                            'id': face_info['id'],
                            'detection_confidence': confidence_det
                        }
                        face_data_list.append(face_data)
            
            # Calculate FPS
            elapsed = time.time() - start_time
            fps = 1.0 / elapsed if elapsed > 0 else 0
            self.fps_buffer.append(fps)
            avg_fps = np.mean(self.fps_buffer)
            
            # Emit signals
            self.frame_processed.emit(frame, face_data_list)
            self.fps_updated.emit(avg_fps)
    
    def stop(self):
        """Stop processing."""
        self.running = False
        if self.cap:
            self.cap.release()

# ================= PREMIUM UI COMPONENTS =================
class AnimatedProgressBar(QFrame):
    """Animated progress bar with glow effect."""
    
    def __init__(self, emotion, color, parent=None):
        super().__init__(parent)
        self.emotion = emotion
        self.color = QColor(*color)
        self.value = 0.0
        self.setFixedHeight(35)
        self.setStyleSheet("""
            QFrame {
                background-color: rgba(30, 30, 30, 200);
                border-radius: 10px;
                border: 2px solid rgba(255, 255, 255, 50);
            }
        """)
    
    def set_value(self, value):
        """Set progress value with animation."""
        self.value = max(0.0, min(1.0, float(value)))
        self.update()
    
    def paintEvent(self, event):
        """Custom paint with glow effect."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        rect = self.rect()
        
        # Draw background
        bg_rect = QRect(5, 5, rect.width() - 10, rect.height() - 10)
        painter.fillRect(bg_rect, QColor(20, 20, 20))
        
        # Draw progress bar with gradient
        progress_width = int((rect.width() - 10) * self.value)
        if progress_width > 0:
            progress_rect = QRect(5, 5, progress_width, rect.height() - 10)
            
            # Gradient fill
            gradient = QLinearGradient(progress_rect.topLeft(), progress_rect.topRight())
            gradient.setColorAt(0, self.color)
            gradient.setColorAt(1, self.color.lighter(150))
            painter.fillRect(progress_rect, QBrush(gradient))
            
            # Glow effect
            for i in range(5, 0, -1):
                alpha = int(30 * (i / 5))
                glow_color = QColor(
                    self.color.red(), self.color.green(), self.color.blue(), alpha
                )
                glow_rect = QRect(5, 5, progress_width + i, rect.height() - 10)
                painter.setPen(Qt.NoPen)
                painter.setBrush(QBrush(glow_color))
                painter.drawRoundedRect(glow_rect, 5, 5)
        
        # Draw text
        painter.setPen(QColor(255, 255, 255))
        painter.setFont(QFont("Arial", 10, QFont.Bold))
        text = f"{self.emotion}: {self.value*100:.1f}%"
        painter.drawText(rect, Qt.AlignCenter, text)

class EmotionChart(QWidget):
    """Real-time emotion statistics chart."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.emotion_counts = {emotion: 0 for emotion in CONFIG['emotion_labels']}
        self.setMinimumHeight(200)
        self.setStyleSheet("""
            QWidget {
                background-color: rgba(20, 20, 30, 255);
                border-radius: 15px;
            }
        """)
    
    def update_emotions(self, face_data_list):
        """Update emotion counts."""
        for emotion in self.emotion_counts:
            self.emotion_counts[emotion] = 0
        
        for face_data in face_data_list:
            emotion = face_data['emotion']
            if emotion in self.emotion_counts:
                self.emotion_counts[emotion] += 1
        
        self.update()
    
    def paintEvent(self, event):
        """Draw animated bar chart."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        rect = self.rect()
        width = rect.width() - 40
        height = rect.height() - 60
        bar_width = width / len(CONFIG['emotion_labels'])
        
        max_count = max(max(self.emotion_counts.values()), 1)
        
        x_offset = 20
        y_base = rect.height() - 30
        
        for idx, emotion in enumerate(CONFIG['emotion_labels']):
            count = self.emotion_counts[emotion]
            bar_height = (count / max_count) * height if max_count > 0 else 0
            
            x = x_offset + idx * bar_width
            bar_rect = QRect(
                int(x + 5), int(y_base - bar_height),
                int(bar_width - 10), int(bar_height)
            )
            
            if bar_height > 0:
                color = CONFIG['emotion_colors'][emotion]
                gradient = QLinearGradient(bar_rect.topLeft(), bar_rect.bottomLeft())
                gradient.setColorAt(0, QColor(*color).lighter(150))
                gradient.setColorAt(1, QColor(*color))
                painter.fillRect(bar_rect, QBrush(gradient))
                
                # Glow effect
                for i in range(3, 0, -1):
                    glow_color = QColor(*color, 30 * i)
                    glow_rect = QRect(
                        int(x + 5 - i), int(y_base - bar_height - i),
                        int(bar_width - 10 + i*2), int(bar_height + i*2)
                    )
                    painter.setBrush(QBrush(glow_color))
                    painter.drawRoundedRect(glow_rect, 5, 5)
            
            # Label
            painter.setPen(QColor(255, 255, 255))
            painter.setFont(QFont("Arial", 8))
            label_rect = QRect(int(x), y_base + 5, int(bar_width), 20)
            painter.drawText(label_rect, Qt.AlignCenter, emotion[:4])

# ================= PREMIUM MAIN WINDOW =================
class PremiumMainWindow(QMainWindow):
    """Premium main window with stunning UI."""
    
    def __init__(self):
        super().__init__()
        self.init_premium_ui()
        self.init_video_processor()
        self.animation_timer = QTimer()
        self.animation_timer.timeout.connect(self.update_animations)
        self.animation_timer.start(16)  # ~60 FPS animations
        self.glow_phase = 0.0
    
    def init_premium_ui(self):
        """Initialize premium user interface."""
        self.setWindowTitle("🎭 Premium Emotion Detection AI")
        self.setGeometry(50, 50, 1600, 900)
        
        # Premium dark theme with bright accents
        self.setStyleSheet("""
            QMainWindow {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #0a0a1a, stop:1 #1a1a2e);
            }
            QLabel {
                color: white;
                font-family: 'Segoe UI', Arial;
            }
            QPushButton {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #00d4ff, stop:1 #0099cc);
                color: white;
                border: none;
                padding: 15px 30px;
                font-size: 16px;
                font-weight: bold;
                border-radius: 25px;
                min-width: 150px;
            }
            QPushButton:hover {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #00ffff, stop:1 #00b3e6);
                transform: scale(1.05);
            }
            QPushButton:pressed {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 #0099cc, stop:1 #006699);
            }
            QPushButton:disabled {
                background: #333333;
                color: #888888;
            }
            QFrame {
                background-color: rgba(30, 30, 45, 200);
                border-radius: 15px;
                border: 2px solid rgba(0, 212, 255, 100);
            }
        """)
        
        # Central widget
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        
        # Main layout
        main_layout = QHBoxLayout(central_widget)
        main_layout.setSpacing(20)
        main_layout.setContentsMargins(20, 20, 20, 20)
        
        # ========== LEFT PANEL: Video Feed ==========
        video_frame = QFrame()
        video_frame.setStyleSheet("""
            QFrame {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 rgba(20, 20, 35, 255), stop:1 rgba(10, 10, 20, 255));
                border: 3px solid qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #00d4ff, stop:1 #ff00ff);
                border-radius: 20px;
            }
        """)
        video_layout = QVBoxLayout(video_frame)
        video_layout.setSpacing(15)
        video_layout.setContentsMargins(15, 15, 15, 15)
        
        # Title
        title_label = QLabel("🎥 LIVE EMOTION DETECTION")
        title_label.setAlignment(Qt.AlignCenter)
        title_label.setFont(QFont("Arial", 18, QFont.Bold))
        title_label.setStyleSheet("""
            QLabel {
                color: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #00d4ff, stop:1 #ff00ff);
                background: transparent;
                padding: 10px;
            }
        """)
        video_layout.addWidget(title_label)
        
        # Video display with overlay support
        self.video_label = QLabel()
        self.video_label.setAlignment(Qt.AlignCenter)
        self.video_label.setMinimumSize(960, 720)
        self.video_label.setStyleSheet("""
            QLabel {
                background-color: #000000;
                border-radius: 15px;
                border: 2px solid rgba(0, 212, 255, 150);
            }
        """)
        video_layout.addWidget(self.video_label)
        
        # Emoji overlay (positioned over video label)
        self.emoji_overlay = EmojiOverlay(self.video_label)
        self.emoji_overlay.hide()  # Hide until detection starts
        
        # FPS and status
        status_layout = QHBoxLayout()
        
        self.fps_label = QLabel("⚡ FPS: 0.0")
        self.fps_label.setFont(QFont("Arial", 14, QFont.Bold))
        self.fps_label.setStyleSheet("""
            QLabel {
                color: #00ff88;
                background: rgba(0, 255, 136, 30);
                padding: 8px 15px;
                border-radius: 10px;
            }
        """)
        status_layout.addWidget(self.fps_label)
        
        self.status_label = QLabel("⏸ Ready")
        self.status_label.setFont(QFont("Arial", 12))
        self.status_label.setStyleSheet("""
            QLabel {
                color: #ffaa00;
                background: rgba(255, 170, 0, 30);
                padding: 8px 15px;
                border-radius: 10px;
            }
        """)
        status_layout.addWidget(self.status_label)
        
        status_layout.addStretch()
        video_layout.addLayout(status_layout)
        
        # Control buttons
        button_layout = QHBoxLayout()
        button_layout.setSpacing(15)
        
        self.start_button = QPushButton("🚀 START DETECTION")
        self.start_button.clicked.connect(self.start_detection)
        self.stop_button = QPushButton("⏹ STOP")
        self.stop_button.clicked.connect(self.stop_detection)
        self.stop_button.setEnabled(False)
        
        button_layout.addWidget(self.start_button)
        button_layout.addWidget(self.stop_button)
        video_layout.addLayout(button_layout)
        
        main_layout.addWidget(video_frame, 2)
        
        # ========== RIGHT PANEL: Dashboard ==========
        dashboard_frame = QFrame()
        dashboard_frame.setStyleSheet("""
            QFrame {
                background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                    stop:0 rgba(25, 25, 40, 255), stop:1 rgba(15, 15, 25, 255));
                border: 3px solid qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #ff00ff, stop:1 #00d4ff);
                border-radius: 20px;
            }
        """)
        dashboard_layout = QVBoxLayout(dashboard_frame)
        dashboard_layout.setSpacing(15)
        dashboard_layout.setContentsMargins(15, 15, 15, 15)
        
        # Dashboard title
        dashboard_title = QLabel("📊 EMOTION DASHBOARD")
        dashboard_title.setAlignment(Qt.AlignCenter)
        dashboard_title.setFont(QFont("Arial", 16, QFont.Bold))
        dashboard_title.setStyleSheet("""
            QLabel {
                color: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #ff00ff, stop:1 #00d4ff);
                background: transparent;
                padding: 10px;
            }
        """)
        dashboard_layout.addWidget(dashboard_title)
        
        # Emotion chart
        self.emotion_chart = EmotionChart()
        dashboard_layout.addWidget(self.emotion_chart)
        
        # Probability bars section
        prob_title = QLabel("📈 CONFIDENCE METERS")
        prob_title.setAlignment(Qt.AlignCenter)
        prob_title.setFont(QFont("Arial", 12, QFont.Bold))
        prob_title.setStyleSheet("QLabel { color: #ffffff; background: transparent; }")
        dashboard_layout.addWidget(prob_title)
        
        # Create animated progress bars for each emotion
        self.prob_bars = {}
        for emotion in CONFIG['emotion_labels']:
            color = CONFIG['emotion_colors'][emotion]
            prob_bar = AnimatedProgressBar(emotion, color)
            self.prob_bars[emotion] = prob_bar
            dashboard_layout.addWidget(prob_bar)
        
        dashboard_layout.addStretch()
        main_layout.addWidget(dashboard_frame, 1)
    
    def init_video_processor(self):
        """Initialize video processor."""
        self.processor = PremiumVideoProcessor()
        self.processor.frame_processed.connect(self.update_frame)
        self.processor.fps_updated.connect(self.update_fps)
        self.current_face_data = []
    
    def update_animations(self):
        """Update UI animations."""
        self.glow_phase += 0.05
        if self.glow_phase > 2 * math.pi:
            self.glow_phase = 0.0
        self.update()
    
    def start_detection(self):
        """Start emotion detection."""
        if self.processor.initialize():
            self.processor.start()
            self.start_button.setEnabled(False)
            self.stop_button.setEnabled(True)
            self.status_label.setText("▶️ Detecting...")
            self.status_label.setStyleSheet("""
                QLabel {
                    color: #00ff88;
                    background: rgba(0, 255, 136, 30);
                    padding: 8px 15px;
                    border-radius: 10px;
                }
            """)
            # Show emoji overlay
            if self.emoji_overlay:
                self.emoji_overlay.show()
        else:
            self.status_label.setText("❌ Error")
    
    def stop_detection(self):
        """Stop emotion detection."""
        self.processor.stop()
        self.processor.wait()
        self.start_button.setEnabled(True)
        self.stop_button.setEnabled(False)
        self.video_label.clear()
        self.fps_label.setText("⚡ FPS: 0.0")
        self.status_label.setText("⏸ Ready")
        self.status_label.setStyleSheet("""
            QLabel {
                color: #ffaa00;
                background: rgba(255, 170, 0, 30);
                padding: 8px 15px;
                border-radius: 10px;
            }
        """)
        # Hide emoji overlay
        if self.emoji_overlay:
            self.emoji_overlay.hide()
    
    def update_fps(self, fps):
        """Update FPS display."""
        self.fps_label.setText(f"⚡ FPS: {fps:.1f}")
    
    def draw_glowing_box(self, frame, x, y, w, h, color, thickness=3):
        """Draw animated glowing bounding box."""
        # Create glow layers
        glow_intensity = CONFIG['glow_intensity']
        glow_alpha = int(50 + 30 * math.sin(self.glow_phase))
        
        for i in range(glow_intensity, 0, -2):
            alpha = int(glow_alpha * (i / glow_intensity))
            overlay = frame.copy()
            cv2.rectangle(
                overlay,
                (x - i, y - i),
                (x + w + i, y + h + i),
                color,
                thickness
            )
            cv2.addWeighted(overlay, alpha / 255.0, frame, 1 - alpha / 255.0, 0, frame)
        
        # Main box
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, thickness)
        
        # Corner accents
        corner_len = 20
        cv2.line(frame, (x, y), (x + corner_len, y), color, 3)
        cv2.line(frame, (x, y), (x, y + corner_len), color, 3)
        cv2.line(frame, (x + w, y), (x + w - corner_len, y), color, 3)
        cv2.line(frame, (x + w, y), (x + w, y + corner_len), color, 3)
        cv2.line(frame, (x, y + h), (x + corner_len, y + h), color, 3)
        cv2.line(frame, (x, y + h), (x, y + h - corner_len), color, 3)
        cv2.line(frame, (x + w, y + h), (x + w - corner_len, y + h), color, 3)
        cv2.line(frame, (x + w, y + h), (x + w, y + h - corner_len), color, 3)
    
    def draw_emoji_overlay(self, frame, x, y, w, h, emotion):
        """Draw emoji indicator circle (emoji rendered via PyQt5 overlay)."""
        # Draw emoji background circle with glow
        center = (x + w // 2, y - 30)
        radius = min(w, h) // 4
        color = CONFIG['emotion_colors'][emotion]
        
        # Glow effect
        for i in range(radius + 15, radius, -2):
            alpha = int(100 * (1 - (i - radius) / 15))
            overlay = frame.copy()
            cv2.circle(overlay, center, i, color, -1)
            cv2.addWeighted(overlay, alpha / 255.0, frame, 1 - alpha / 255.0, 0, frame)
        
        # Background circle
        cv2.circle(frame, center, radius, color, -1)
        cv2.circle(frame, center, radius, (255, 255, 255), 2)
        
        # Draw emotion abbreviation (emoji rendered separately via PyQt5)
        text = emotion[:3].upper()
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        text_x = center[0] - text_size[0] // 2
        text_y = center[1] + text_size[1] // 2
        cv2.putText(frame, text, (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    def update_frame(self, frame, face_data_list):
        """Update video frame with premium visualizations."""
        self.current_face_data = face_data_list
        
        # Draw faces with premium effects
        for face_data in face_data_list:
            x, y, w, h = face_data['box']
            emotion = face_data['emotion']
            confidence = face_data['confidence']
            face_id = face_data['id']
            
            # Get color
            color = CONFIG['emotion_colors'][emotion]
            
            # Draw glowing bounding box
            self.draw_glowing_box(frame, x, y, w, h, color, thickness=3)
            
            # Draw emoji overlay
            self.draw_emoji_overlay(frame, x, y, w, h, emotion)
            
            # Draw emotion label with gradient background
            label_text = f"{emotion} {confidence*100:.1f}%"
            label_size = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
            label_y = max(y - 10, label_size[1] + 10)
            
            # Label background with gradient effect
            label_bg = np.zeros((label_size[1] + 10, label_size[0] + 15, 3), dtype=np.uint8)
            for i in range(label_bg.shape[0]):
                alpha = int(200 * (1 - i / label_bg.shape[0]))
                label_bg[i, :] = [c * alpha // 255 for c in color]
            
            # Place label background
            bg_y1 = max(0, label_y - label_size[1] - 5)
            bg_y2 = min(frame.shape[0], label_y + 5)
            bg_x1 = max(0, x)
            bg_x2 = min(frame.shape[1], x + label_size[0] + 15)
            
            if bg_y2 > bg_y1 and bg_x2 > bg_x1:
                frame[bg_y1:bg_y2, bg_x1:bg_x2] = cv2.addWeighted(
                    frame[bg_y1:bg_y2, bg_x1:bg_x2], 0.6,
                    label_bg[:bg_y2-bg_y1, :bg_x2-bg_x1], 0.4, 0
                )
            
            # Draw label text
            cv2.putText(frame, label_text, (x + 5, label_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            # Draw face ID
            cv2.putText(frame, f"ID:{face_id}", (x, y + h + 20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # Convert to QPixmap
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        bytes_per_line = ch * w
        qt_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
        pixmap = QPixmap.fromImage(qt_image)
        
        # Scale to fit
        scaled_pixmap = pixmap.scaled(
            self.video_label.size(),
            Qt.KeepAspectRatio,
            Qt.SmoothTransformation
        )
        self.video_label.setPixmap(scaled_pixmap)
        
        # Update emoji overlay positions
        if self.emoji_overlay and face_data_list:
            label_rect = self.video_label.geometry()
            pixmap_rect = scaled_pixmap.rect()
            
            # Calculate offset to center pixmap in label
            offset_x = (label_rect.width() - pixmap_rect.width()) // 2
            offset_y = (label_rect.height() - pixmap_rect.height()) // 2
            
            # Map face coordinates from frame to label coordinates
            scale_x = pixmap_rect.width() / frame.shape[1] if frame.shape[1] > 0 else 1
            scale_y = pixmap_rect.height() / frame.shape[0] if frame.shape[0] > 0 else 1
            
            # Adjust face coordinates for scaled and centered display
            adjusted_faces = []
            for face_data in face_data_list:
                x, y, w, h = face_data['box']
                adjusted_faces.append({
                    **face_data,
                    'box': (
                        int(x * scale_x + offset_x),
                        int(y * scale_y + offset_y),
                        int(w * scale_x),
                        int(h * scale_y)
                    )
                })
            
            # Update overlay geometry and positions
            self.emoji_overlay.setGeometry(label_rect)
            self.emoji_overlay.update_emojis(adjusted_faces, label_rect)
            self.emoji_overlay.show()
        elif self.emoji_overlay:
            self.emoji_overlay.hide()
        
        # Update probability bars
        if face_data_list:
            # Average probabilities across all faces
            avg_probs = {}
            for emotion in CONFIG['emotion_labels']:
                avg_probs[emotion] = np.mean([
                    face_data['probabilities'].get(emotion, 0.0)
                    for face_data in face_data_list
                ])
        else:
            avg_probs = {emotion: 0.0 for emotion in CONFIG['emotion_labels']}
        
        # Animate progress bars
        for emotion, prob_bar in self.prob_bars.items():
            prob = avg_probs.get(emotion, 0.0)
            prob_bar.set_value(prob)
        
        # Update chart
        self.emotion_chart.update_emotions(face_data_list)
    
    def closeEvent(self, event):
        """Handle window close."""
        self.stop_detection()
        event.accept()

# ================= MAIN ENTRY POINT =================
def main():
    """Main application entry point."""
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    
    # Set application properties
    app.setApplicationName("Premium Emotion Detection")
    app.setApplicationVersion("2.0")
    
    window = PremiumMainWindow()
    window.show()
    
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()
