"""Teste mínimo da webcam em Qt, sem MediaPipe ou comunicação com motores.

Linux:
    python camera_preview.py                  # abre /dev/video0
    python camera_preview.py --device /dev/video2

Windows:
    python camera_preview.py                 # abre a webcam 0
    python camera_preview.py --device 1
"""

from __future__ import annotations

import argparse
import os
import sys

import cv2
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QApplication, QLabel, QMainWindow, QVBoxLayout, QWidget


class CameraPreview(QMainWindow):
    def __init__(self, device: str | int):
        super().__init__()
        self.setWindowTitle(f"Pré-visualização da câmara — {device}")

        if os.name == "nt":
            backend = cv2.CAP_DSHOW
        else:
            backend = cv2.CAP_V4L2

        self.capture = cv2.VideoCapture(device, backend)

        self.image_label = QLabel("A abrir câmara…")
        self.image_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.image_label.setMinimumSize(640, 480)
        self.image_label.setStyleSheet("background: #202020; color: white;")

        self.status_label = QLabel()
        layout = QVBoxLayout()
        layout.addWidget(self.image_label, 1)
        layout.addWidget(self.status_label)
        central = QWidget()
        central.setLayout(layout)
        self.setCentralWidget(central)
        self.resize(800, 620)

        if not self.capture.isOpened():
            self.status_label.setText(f"Não foi possível abrir a câmara {device}.")
            return

        self.status_label.setText(f"Câmara {device} aberta.")
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._show_frame)
        self.timer.start(33)

    def _show_frame(self) -> None:
        ok, frame = self.capture.read()
        if not ok or frame is None:
            self.status_label.setText("A câmara abriu, mas não chegou nenhum frame.")
            return

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        height, width, channels = rgb.shape
        image = QImage(
            rgb.data,
            width,
            height,
            channels * width,
            QImage.Format.Format_RGB888,
        ).copy()
        pixmap = QPixmap.fromImage(image).scaled(
            self.image_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self.image_label.setPixmap(pixmap)
        self.status_label.setText(f"Vídeo ativo: {width}×{height}")

    def closeEvent(self, event) -> None:
        if hasattr(self, "timer"):
            self.timer.stop()
        self.capture.release()
        event.accept()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    default_device: str | int = 0 if os.name == "nt" else "/dev/video0"
    parser.add_argument("--device", default=default_device)
    args = parser.parse_args()

    device: str | int = args.device
    if isinstance(device, str) and device.isdecimal():
        device = int(device)

    app = QApplication(sys.argv)
    window = CameraPreview(device)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
