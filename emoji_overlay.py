"""
😊 Emoji Overlay Renderer
=========================
Renders emoji overlays on video frames using PyQt5 for proper emoji support.
"""

from PyQt5.QtWidgets import QWidget
from PyQt5.QtCore import Qt, QPoint, QRect
from PyQt5.QtGui import QPainter, QFont, QColor, QPen, QBrush, QRadialGradient


class EmojiOverlay(QWidget):
    """Overlay widget for rendering emojis on video."""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.emoji_positions = {}  # {face_id: (x, y, w, h, emotion)}
    
    def update_emojis(self, face_data_list, video_rect):
        """Update emoji positions based on face data."""
        self.emoji_positions = {}
        self.video_rect = video_rect
        
        for face_data in face_data_list:
            face_id = face_data['id']
            x, y, w, h = face_data['box']
            emotion = face_data['emotion']
            
            # Calculate emoji position (above face center)
            emoji_x = x + w // 2
            emoji_y = y - 40  # Position above face
            
            self.emoji_positions[face_id] = (emoji_x, emoji_y, w, h, emotion)
        
        self.update()
    
    def paintEvent(self, event):
        """Draw emoji overlays."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        
        emotion_emojis = {
            'Angry': '😠',
            'Disgust': '🤢',
            'Fear': '😨',
            'Happy': '😊',
            'Sad': '😢',
            'Surprise': '😲',
            'Neutral': '😐'
        }
        
        emotion_colors = {
            'Angry': (255, 50, 50),
            'Disgust': (50, 200, 50),
            'Fear': (200, 50, 200),
            'Happy': (255, 215, 0),
            'Sad': (50, 150, 255),
            'Surprise': (255, 140, 0),
            'Neutral': (180, 180, 180)
        }
        
        for face_id, (x, y, w, h, emotion) in self.emoji_positions.items():
            emoji = emotion_emojis.get(emotion, '😐')
            color = emotion_colors.get(emotion, (180, 180, 180))
            
            # Draw glow circle
            center = QPoint(x, y)
            radius = min(w, h) // 3
            
            # Glow effect
            for i in range(radius + 15, radius, -2):
                alpha = int(80 * (1 - (i - radius) / 15))
                glow_color = QColor(*color, alpha)
                gradient = QRadialGradient(center, i)
                gradient.setColorAt(0, glow_color)
                gradient.setColorAt(1, QColor(*color, 0))
                painter.setBrush(QBrush(gradient))
                painter.setPen(Qt.NoPen)
                painter.drawEllipse(center, i, i)
            
            # Background circle
            bg_color = QColor(*color)
            painter.setBrush(QBrush(bg_color))
            painter.setPen(QPen(QColor(255, 255, 255), 2))
            painter.drawEllipse(center, radius, radius)
            
            # Draw emoji (centered in circle)
            emoji_font = QFont("Segoe UI Emoji", radius)
            painter.setFont(emoji_font)
            painter.setPen(Qt.NoPen)
            
            # Center emoji in circle
            emoji_rect = QRect(
                x - radius,
                y - radius,
                radius * 2,
                radius * 2
            )
            painter.drawText(emoji_rect, Qt.AlignCenter, emoji)
