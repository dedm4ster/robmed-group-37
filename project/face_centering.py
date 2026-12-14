"""Centragem facial com 4 motores Dynamixel + webcam local (PySide6 simplificado).

Lê a webcam, deteta os olhos com MediaPipe (landmarks 33 e 263) e move os motores
X/Y selecionados para centrar o rosto. Opcionalmente, comanda um par de motores
em conjunto para aproximar/afastar até à separação-alvo dos olhos.

Reutiliza dxl_bus.py para toda a comunicação Dynamixel.
"""

import math
import os
import sys
import time
import urllib.request
from pathlib import Path

from app_config import Config

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

from PySide6.QtCore import QObject, QThread, QTimer, Qt, Signal, Slot
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

MOTOR_IDS = (1, 2, 3, 4)

# Landmarks do notebook V3.1
LEFT_EYE_IDX = 33
RIGHT_EYE_IDX = 263


class CameraWorker(QThread):
    """Lê a webcam e calcula o centro dos olhos (mesmos nomes do notebook)."""

    frame_ready = Signal(QImage)
    face_ready = Signal(float, float, float, bool)  # x, y, eye spacing ratio, has_face
    status = Signal(str)

    def __init__(self, config: Config):
        super().__init__()
        self.config = config

    @staticmethod
    def _ensure_model() -> Path:
        if not MODEL_PATH.is_file():
            MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
            tmp = MODEL_PATH.with_suffix(".task.download")
            with urllib.request.urlopen(MODEL_URL, timeout=60) as resp:
                tmp.write_bytes(resp.read())
            os.replace(tmp, MODEL_PATH)
        return MODEL_PATH

    def run(self) -> None:
        detector = None
        cap = None
        try:
            self._ensure_model()
            camera_index = self.config.get("camera_index")
            target_x = self.config.get("target_x")
            target_y = self.config.get("target_y")
            options = vision.FaceLandmarkerOptions(
                base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
                num_faces=1,
                min_face_detection_confidence=0.5,
            )
            detector = vision.FaceLandmarker.create_from_options(options)

            cap = cv2.VideoCapture(camera_index)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not cap.isOpened():
                raise IOError(f"Não foi possível abrir a webcam {camera_index}")
            self.status.emit(f"Webcam {camera_index} ligada")

            while not self.isInterruptionRequested():
                ok, frame = cap.read()
                if not ok or frame is None:
                    self.msleep(10)
                    continue

                h, w = frame.shape[:2]
                target = (int(w * target_x), int(h * target_y))

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = detector.detect(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                )

                has_face = bool(result.face_landmarks)
                error_x = error_y = 0.0
                eye_spacing_ratio = 0.0
                target_eye_spacing_ratio = self.config.get("eye_spacing_target_ratio")
                target_eye_spacing_text = (
                    f"{target_eye_spacing_ratio * 100:.1f}%"
                    if target_eye_spacing_ratio > 0
                    else "—"
                )
                if has_face:
                    lm = result.face_landmarks[0]
                    left_eye = (int(lm[LEFT_EYE_IDX].x * w), int(lm[LEFT_EYE_IDX].y * h))
                    right_eye = (int(lm[RIGHT_EYE_IDX].x * w), int(lm[RIGHT_EYE_IDX].y * h))
                    eye_spacing_ratio = math.hypot(
                        right_eye[0] - left_eye[0],
                        right_eye[1] - left_eye[1],
                    ) / w
                    eye_mid = (
                        (left_eye[0] + right_eye[0]) // 2,
                        (left_eye[1] + right_eye[1]) // 2,
                    )
                    error_x = eye_mid[0] / w - target_x
                    error_y = eye_mid[1] / h - target_y

                    if target_eye_spacing_ratio > 0:
                        target_half_spacing_px = target_eye_spacing_ratio * w / 2
                        target_left_eye = (
                            round(eye_mid[0] - target_half_spacing_px),
                            eye_mid[1],
                        )
                        target_right_eye = (
                            round(eye_mid[0] + target_half_spacing_px),
                            eye_mid[1],
                        )
                        target_colour = (255, 0, 255)
                        cv2.line(
                            frame,
                            target_left_eye,
                            target_right_eye,
                            target_colour,
                            1,
                        )
                        cv2.circle(frame, target_left_eye, 9, target_colour, 2)
                        cv2.circle(frame, target_right_eye, 9, target_colour, 2)

                    cv2.circle(frame, left_eye, 6, (0, 255, 0), -1)
                    cv2.circle(frame, right_eye, 6, (0, 255, 0), -1)
                    cv2.circle(frame, eye_mid, 7, (0, 255, 0), -1)
                    cv2.circle(frame, target, 7, (0, 0, 255), 2)
                    cv2.line(frame, eye_mid, target, (0, 255, 255), 2)
                    cv2.putText(
                        frame,
                        f"X {error_x:+.3f}  Y {error_y:+.3f}  "
                        f"olhos {eye_spacing_ratio * 100:.1f}%  "
                        f"alvo Z {target_eye_spacing_text}",
                        (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                else:
                    cv2.putText(
                        frame,
                        "Rosto nao detetado",
                        (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (0, 0, 255),
                        2,
                        cv2.LINE_AA,
                    )

                self.face_ready.emit(error_x, error_y, eye_spacing_ratio, has_face)

                rgb_display = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb_display.shape
                image = QImage(
                    rgb_display.data, w, h, ch * w, QImage.Format.Format_RGB888
                ).copy()
                self.frame_ready.emit(image)
        except Exception as exc:
            self.status.emit(f"Erro na câmara: {exc}")
        finally:
            if cap is not None:
                cap.release()
            if detector is not None:
                detector.close()


class MotorWorker(QObject):
    """Donos do barramento série; toda a I/O Dynamixel fica fora da thread da GUI."""

    connection_changed = Signal(bool)
    status = Signal(str)
    error = Signal(str)
    states_ready = Signal(object)

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.bus = None
        self.ids = ()
        self.zero = {}      # id -> posição (rad) no momento de ligar
        self.timer = None

    @Slot(str, int)
    def connect_bus(self, port: str, baud: int) -> None:
        if self.bus is not None:
            self._close()
        try:
            from dxl_bus import MODE, DynamixelBus

            bus = DynamixelBus(port, baud=baud)
            bus.open()
            self.bus = bus

            ids = []
            for dxl_id in MOTOR_IDS:
                try:
                    bus.ping(dxl_id)
                    ids.append(dxl_id)
                except Exception:
                    pass
            if not ids:
                raise IOError("Nenhum motor detetado nos IDs 1-4.")

            self.ids = tuple(ids)
            self.zero = {}
            for dxl_id in self.ids:
                bus.set_mode(dxl_id, MODE["POSITION"])
                bus.set_position_gains(
                    dxl_id,
                    kp=self.config.get("pos_kp"),
                    kd=self.config.get("pos_kd"),
                )
                bus.no_profile(dxl_id)
                # Dar ao controlador de posição autoridade de saída para vencer
                # a gravidade (o PWM_LIMIT em EEPROM pode ter ficado baixo de
                # sessões anteriores; por omissão os motores estavam a 30%).
                bus.set_pwm_limit(dxl_id, self.config.get("pwm_limit_duty"))
                bus.command_pwm(dxl_id, self.config.get("pwm_limit_duty"))
                bus.clear_bus_watchdog(dxl_id)  # recuperar de um disparo anterior
                q = bus.read_position(dxl_id)
                bus.command_position(dxl_id, q)   # objetivo = posição atual (sem salto)
                bus.set_bus_watchdog(dxl_id, self.config.get("watchdog_ms"))
                bus.torque(dxl_id, True)
                self.zero[dxl_id] = q

            self.timer = QTimer(self)
            self.timer.timeout.connect(self._poll)
            self.timer.start(200)
            self._poll()
            self.connection_changed.emit(True)
            self.status.emit(
                f"Ligado a {port} @ {baud} baud; motores: {', '.join(map(str, ids))}."
            )
        except Exception as exc:
            if self.bus is not None:
                try:
                    self.bus.port.closePort()
                except Exception:
                    pass
                self.bus = None
            self.error.emit(f"Falha ao ligar aos motores: {exc}")
            self.connection_changed.emit(False)

    @Slot()
    def _poll(self) -> None:
        if self.bus is None:
            return
        try:
            from dxl_bus import ADDR

            states = self.bus.read_states(self.ids)
            snapshot = {}
            for dxl_id in self.ids:
                rel = math.degrees(states[dxl_id][0] - self.zero[dxl_id])
                try:
                    torque = bool(self.bus.read(dxl_id, ADDR["TORQUE_ENABLE"], 1, signed=False))
                except Exception:
                    torque = None
                try:
                    hw_error = self.bus.hardware_error(dxl_id)
                except Exception:
                    hw_error = None
                snapshot[dxl_id] = {
                    "position_deg": rel,
                    "torque": torque,
                    "hw_error": hw_error,
                }
            self.states_ready.emit(snapshot)
        except Exception as exc:
            self.error.emit(f"Leitura do barramento falhou: {exc}")

    @Slot(int, float)
    def move_motor(self, dxl_id: int, relative_deg: float) -> None:
        if self.bus is None:
            self.error.emit("Liga os motores primeiro.")
            return
        if dxl_id not in self.ids:
            self.error.emit(f"Motor ID {dxl_id} não detetado.")
            return
        soft_limit = self.config.get("soft_limit_deg")
        rel = max(-soft_limit, min(soft_limit, relative_deg))
        target = self.zero[dxl_id] + math.radians(rel)
        # Proteger o intervalo de posição de uma volta (modo single-turn).
        eps = 2 * math.pi / 4096
        target = max(-math.pi + eps, min(math.pi - eps, target))
        try:
            from dxl_bus import ADDR

            torque = bool(
                self.bus.read(dxl_id, ADDR["TORQUE_ENABLE"], 1, signed=False)
            )
            self.bus.clear_bus_watchdog(dxl_id)
            self.bus.command_position(dxl_id, target)
            self.bus.set_bus_watchdog(dxl_id, self.config.get("watchdog_ms"))
            if not torque:
                # O watchdog (ou outra causa) pode ter desligado o torque;
                # volta a ligá-lo depois de escrever o objetivo, sem salto.
                self.bus.torque(dxl_id, True)
        except Exception as exc:
            self.error.emit(f"Falha ao mover ID {dxl_id}: {exc}")

    @Slot(int, float, int, float)
    def move_pair(
        self,
        id_a: int,
        relative_a_deg: float,
        id_b: int,
        relative_b_deg: float,
    ) -> None:
        """Comanda dois motores no mesmo Sync Write para movimento coordenado."""
        if self.bus is None:
            self.error.emit("Liga os motores primeiro.")
            return
        if id_a == id_b or id_a not in self.ids or id_b not in self.ids:
            self.error.emit("O par Z tem de conter dois motores distintos e ligados.")
            return

        from dxl_bus import ADDR

        soft_limit = self.config.get("z_soft_limit_deg")
        relatives = {
            id_a: max(-soft_limit, min(soft_limit, relative_a_deg)),
            id_b: max(-soft_limit, min(soft_limit, relative_b_deg)),
        }
        eps = 2 * math.pi / 4096
        goals = {}
        torques = {}
        cleared = []
        try:
            for dxl_id, relative_deg in relatives.items():
                torque = bool(
                    self.bus.read(dxl_id, ADDR["TORQUE_ENABLE"], 1, signed=False)
                )
                torques[dxl_id] = torque
                q = self.zero[dxl_id] + math.radians(relative_deg)
                goals[dxl_id] = max(-math.pi + eps, min(math.pi - eps, q))
                self.bus.clear_bus_watchdog(dxl_id)
                cleared.append(dxl_id)

            # Um único Protocol 2.0 Sync Write aplica ambos os alvos juntos.
            self.bus.sync_position(goals)
        except Exception as exc:
            self.error.emit(f"Falha ao mover par Z: {exc}")
            return
        finally:
            for dxl_id in cleared:
                try:
                    self.bus.set_bus_watchdog(
                        dxl_id,
                        self.config.get("watchdog_ms"),
                    )
                except Exception as exc:
                    self.error.emit(f"Falha ao rearmar watchdog do ID {dxl_id}: {exc}")

        for dxl_id, was_torque_on in torques.items():
            if not was_torque_on:
                try:
                    self.bus.torque(dxl_id, True)
                except Exception as exc:
                    self.error.emit(f"Falha ao reativar torque do ID {dxl_id}: {exc}")

    @Slot()
    def disconnect_bus(self) -> None:
        self._close()
        self.status.emit("Barramento desligado; torque off.")

    def _close(self) -> None:
        if self.timer is not None:
            self.timer.stop()
            self.timer.deleteLater()
            self.timer = None
        if self.bus is not None:
            try:
                self.bus.torque_off_all()
            except Exception:
                pass
            try:
                self.bus.port.closePort()
            except Exception:
                pass
            self.bus = None
        self.connection_changed.emit(False)


class MainWindow(QMainWindow):
    move_requested = Signal(int, float)
    move_pair_requested = Signal(int, float, int, float)
    connect_requested = Signal(str, int)
    disconnect_requested = Signal()

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.setWindowTitle("RobMed — Centragem facial")
        self.resize(1180, 720)

        self.camera_worker = None
        self.motor_connected = False
        self.positions = {}          # id -> posição relativa real (graus)
        self.manual_targets = {}     # id -> alvo manual acumulado (graus)
        self.torque_states = {}      # id -> bool|None
        self.hw_errors = {}          # id -> int|None
        self.follow_active = False
        self.follow_targets = {}     # id -> alvo relativo (graus)
        self.latest_error = None     # (error_x, error_y) ou None
        self.latest_eye_spacing_ratio = None
        self.last_z_command_at = 0.0

        self.motor_thread = QThread(self)
        self.motor_worker = MotorWorker(self.config)
        self.motor_worker.moveToThread(self.motor_thread)
        self.connect_requested.connect(self.motor_worker.connect_bus)
        self.disconnect_requested.connect(self.motor_worker.disconnect_bus)
        self.move_requested.connect(self.motor_worker.move_motor)
        self.move_pair_requested.connect(self.motor_worker.move_pair)
        self.motor_worker.connection_changed.connect(self._on_connection)
        self.motor_worker.status.connect(self._set_status)
        self.motor_worker.error.connect(self._show_error)
        self.motor_worker.states_ready.connect(self._on_states)
        self.motor_thread.start()

        self.follow_timer = QTimer(self)
        self.follow_timer.setInterval(self.config.get("follow_period_ms"))
        self.follow_timer.timeout.connect(self._follow_tick)

        self._build_ui()
        self._apply_config()
        self._connect_config_signals()
        self.refresh_ports()

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)

        warning = QLabel(
            "A centragem X/Y pode também mover o par Z configurado. Apoia "
            "mecanicamente o braço e mantém mãos e pessoas fora da zona de movimento."
        )
        warning.setWordWrap(True)
        warning.setStyleSheet(
            "background:#fff1cc; color:#593c00; padding:8px; font-weight:bold;"
        )
        root.addWidget(warning)

        bus_box = QGroupBox("Barramento Dynamixel")
        bus_row = QHBoxLayout(bus_box)
        self.port_combo = QComboBox()
        self.port_combo.setEditable(True)
        refresh_btn = QPushButton("Atualizar portas")
        refresh_btn.clicked.connect(self.refresh_ports)
        self.baud_combo = QComboBox()
        for baud in (57600, 115200, 1_000_000):
            self.baud_combo.addItem(f"{baud:,}".replace(",", " "), baud)
        self.connect_btn = QPushButton("Ligar motores")
        self.connect_btn.clicked.connect(self._toggle_connection)
        self.bus_label = QLabel("Motores desligados")
        bus_row.addWidget(QLabel("Porta:"))
        bus_row.addWidget(self.port_combo, 1)
        bus_row.addWidget(refresh_btn)
        bus_row.addWidget(QLabel("Baud:"))
        bus_row.addWidget(self.baud_combo)
        bus_row.addWidget(self.connect_btn)
        bus_row.addWidget(self.bus_label, 1)
        root.addWidget(bus_box)

        cam_box = QGroupBox("Câmara e deteção facial (MediaPipe V3.1)")
        cam_row = QHBoxLayout(cam_box)
        self.camera_spin = QSpinBox()
        self.camera_spin.setRange(0, 9)
        self.camera_btn = QPushButton("Iniciar câmara")
        self.camera_btn.clicked.connect(self._toggle_camera)
        cam_row.addWidget(QLabel("Webcam índice:"))
        cam_row.addWidget(self.camera_spin)
        cam_row.addWidget(self.camera_btn)
        cam_row.addStretch(1)
        root.addWidget(cam_box)

        content = QHBoxLayout()
        self.video_label = QLabel("Pré-visualização da câmara")
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setStyleSheet("background:#202020; color:#eeeeee;")
        content.addWidget(self.video_label, 3)

        right = QWidget()
        right_layout = QVBoxLayout(right)

        self.face_label = QLabel("Rosto: —")
        self.face_label.setWordWrap(True)
        right_layout.addWidget(self.face_label)

        assign_box = QGroupBox("Atribuição X/Y (seleção em runtime)")
        assign_layout = QVBoxLayout(assign_box)
        assign_help = QLabel(
            "Usa os botões -/+ de cada motor para identificar qual move o rosto "
            "na horizontal (X) e qual na vertical (Y). Atribui o ID e o sentido. "
            "Se o seguimento correr ao contrário, inverte o sentido."
        )
        assign_help.setWordWrap(True)
        assign_layout.addWidget(assign_help)
        self.x_motor_combo = self._make_motor_combo()
        self.x_dir_combo = self._make_dir_combo()
        self.y_motor_combo = self._make_motor_combo()
        self.y_dir_combo = self._make_dir_combo()
        assign_layout.addLayout(self._axis_row("X (pan):", self.x_motor_combo, self.x_dir_combo))
        assign_layout.addLayout(self._axis_row("Y (tilt):", self.y_motor_combo, self.y_dir_combo))

        step_row = QHBoxLayout()
        step_row.addWidget(QLabel("Passo máx./tick XY:"))
        self.follow_step_spin = QDoubleSpinBox()
        self.follow_step_spin.setRange(0.05, 2.0)
        self.follow_step_spin.setSingleStep(0.05)
        self.follow_step_spin.setDecimals(2)
        self.follow_step_spin.setSuffix("°")
        step_row.addWidget(self.follow_step_spin)
        step_row.addStretch(1)
        assign_layout.addLayout(step_row)

        follow_kp_row = QHBoxLayout()
        follow_kp_row.addWidget(QLabel("Ganho P XY:"))
        self.follow_kp_spin = QDoubleSpinBox()
        self.follow_kp_spin.setRange(0.0, 30.0)
        self.follow_kp_spin.setSingleStep(0.5)
        self.follow_kp_spin.setDecimals(1)
        self.follow_kp_spin.setSuffix("°/erro")
        follow_kp_row.addWidget(self.follow_kp_spin)
        follow_kp_row.addStretch(1)
        assign_layout.addLayout(follow_kp_row)

        self.follow_btn = QPushButton("Iniciar centragem")
        self.follow_btn.setEnabled(False)
        self.follow_btn.clicked.connect(self._toggle_follow)
        assign_layout.addWidget(self.follow_btn)
        right_layout.addWidget(assign_box)

        distance_box = QGroupBox("Distância / eixo Z")
        distance_layout = QVBoxLayout(distance_box)
        self.eye_spacing_label = QLabel("Separação dos olhos: —")
        self.eye_spacing_label.setWordWrap(True)
        distance_layout.addWidget(self.eye_spacing_label)

        target_row = QHBoxLayout()
        target_row.addWidget(QLabel("Alvo (% largura):"))
        self.eye_spacing_target_spin = QDoubleSpinBox()
        self.eye_spacing_target_spin.setRange(0.0, 80.0)
        self.eye_spacing_target_spin.setSingleStep(0.5)
        self.eye_spacing_target_spin.setDecimals(1)
        self.eye_spacing_target_spin.setSuffix("%")
        self.capture_eye_spacing_btn = QPushButton("Usar atual como alvo")
        self.capture_eye_spacing_btn.setEnabled(False)
        self.capture_eye_spacing_btn.clicked.connect(self._capture_eye_spacing_target)
        target_row.addWidget(self.eye_spacing_target_spin)
        target_row.addWidget(self.capture_eye_spacing_btn)
        distance_layout.addLayout(target_row)

        z_mapping_row = QHBoxLayout()
        z_mapping_row.addWidget(QLabel("Aproximar:"))
        self.z_motor_a_combo = self._make_motor_combo()
        self.z_motor_a_dir_combo = self._make_z_dir_combo()
        self.z_motor_a_scale_spin = self._make_z_scale_spin()
        z_mapping_row.addWidget(self.z_motor_a_combo)
        z_mapping_row.addWidget(self.z_motor_a_dir_combo)
        z_mapping_row.addWidget(self.z_motor_a_scale_spin)
        distance_layout.addLayout(z_mapping_row)

        z_mapping_row_b = QHBoxLayout()
        z_mapping_row_b.addWidget(QLabel("Em conjunto:"))
        self.z_motor_b_combo = self._make_motor_combo()
        self.z_motor_b_dir_combo = self._make_z_dir_combo()
        self.z_motor_b_scale_spin = self._make_z_scale_spin()
        z_mapping_row_b.addWidget(self.z_motor_b_combo)
        z_mapping_row_b.addWidget(self.z_motor_b_dir_combo)
        z_mapping_row_b.addWidget(self.z_motor_b_scale_spin)
        distance_layout.addLayout(z_mapping_row_b)

        z_controls_row = QHBoxLayout()
        z_controls_row.addWidget(QLabel("Passo máx. Z:"))
        self.z_step_spin = QDoubleSpinBox()
        self.z_step_spin.setRange(0.05, 0.5)
        self.z_step_spin.setSingleStep(0.05)
        self.z_step_spin.setDecimals(2)
        self.z_step_spin.setSuffix("°")
        z_controls_row.addWidget(self.z_step_spin)
        z_controls_row.addStretch(1)
        distance_layout.addLayout(z_controls_row)

        z_kp_row = QHBoxLayout()
        z_kp_row.addWidget(QLabel("Ganho P Z:"))
        self.z_kp_spin = QDoubleSpinBox()
        self.z_kp_spin.setRange(0.0, 200.0)
        self.z_kp_spin.setSingleStep(5.0)
        self.z_kp_spin.setDecimals(1)
        self.z_kp_spin.setSuffix("°/erro")
        z_kp_row.addWidget(self.z_kp_spin)
        z_kp_row.addStretch(1)
        distance_layout.addLayout(z_kp_row)

        z_limit_row = QHBoxLayout()
        z_limit_row.addWidget(QLabel("Limite das juntas Z:"))
        self.z_limit_spin = QDoubleSpinBox()
        self.z_limit_spin.setRange(0.1, 10.0)
        self.z_limit_spin.setSingleStep(0.5)
        self.z_limit_spin.setDecimals(1)
        self.z_limit_spin.setSuffix("°")
        z_limit_row.addWidget(self.z_limit_spin)
        z_limit_row.addStretch(1)
        distance_layout.addLayout(z_limit_row)

        self.z_follow_check = QCheckBox("Controlar distância automaticamente durante a centragem")
        self.z_follow_check.setToolTip(
            "Só ativa depois de configurar e testar os sentidos de aproximação dos dois motores."
        )
        distance_layout.addWidget(self.z_follow_check)
        z_help = QLabel(
            "Põe a pessoa à distância desejada e usa o botão para guardar o alvo. "
            "Usa o jog individual dos motores 2/3 para descobrir os sentidos; "
            "configure-os para que Z+ aumente a separação dos olhos. Teste "
            "primeiro com passos pequenos e braço apoiado. O limite angular é "
            "relativo à posição dos motores ao ligar. A estimativa depende da "
            "pose; mantém o rosto de frente."
        )
        z_help.setWordWrap(True)
        distance_layout.addWidget(z_help)
        right_layout.addWidget(distance_box)

        manual_box = QGroupBox("Controlo manual (jog)")
        manual_layout = QVBoxLayout(manual_box)
        self.jog_buttons = {}
        for dxl_id in MOTOR_IDS:
            row = QHBoxLayout()
            label = QLabel(f"ID {dxl_id}: —")
            label.setMinimumWidth(140)
            minus = QPushButton("−")
            plus = QPushButton("+")
            minus.setFixedWidth(38)
            plus.setFixedWidth(38)
            minus.clicked.connect(lambda _checked=False, i=dxl_id: self._jog(i, -1))
            plus.clicked.connect(lambda _checked=False, i=dxl_id: self._jog(i, +1))
            self.jog_buttons[dxl_id] = (label, minus, plus)
            row.addWidget(label, 1)
            row.addWidget(minus)
            row.addWidget(plus)
            manual_layout.addLayout(row)
        z_jog_row = QHBoxLayout()
        self.z_retract_btn = QPushButton("Z− Afastar")
        self.z_approach_btn = QPushButton("Z+ Aproximar")
        self.z_retract_btn.clicked.connect(lambda: self._jog_z(-1))
        self.z_approach_btn.clicked.connect(lambda: self._jog_z(+1))
        z_jog_row.addWidget(self.z_retract_btn)
        z_jog_row.addWidget(self.z_approach_btn)
        manual_layout.addLayout(z_jog_row)
        right_layout.addWidget(manual_box)
        right_layout.addStretch(1)

        right_scroll = QScrollArea()
        right_scroll.setWidgetResizable(True)
        right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right_scroll.setMinimumWidth(390)
        right_scroll.setMaximumWidth(500)
        right_scroll.setWidget(right)
        content.addWidget(right_scroll, 2)
        root.addLayout(content, 1)

        self.status_label = QLabel("Pronto")
        root.addWidget(self.status_label)
        self.setCentralWidget(central)

    @staticmethod
    def _make_motor_combo() -> QComboBox:
        combo = QComboBox()
        for dxl_id in MOTOR_IDS:
            combo.addItem(f"Motor ID {dxl_id}", dxl_id)
        return combo

    @staticmethod
    def _make_dir_combo() -> QComboBox:
        combo = QComboBox()
        combo.addItem("sentido +1", 1)
        combo.addItem("sentido -1", -1)
        return combo

    @staticmethod
    def _make_z_dir_combo() -> QComboBox:
        combo = QComboBox()
        combo.addItem("não configurado", 0)
        combo.addItem("sentido +1", 1)
        combo.addItem("sentido -1", -1)
        return combo

    @staticmethod
    def _make_z_scale_spin() -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(0.1, 3.0)
        spin.setSingleStep(0.1)
        spin.setDecimals(1)
        spin.setPrefix("×")
        spin.setToolTip("Escala relativa do movimento desta junta no comando Z.")
        return spin

    @staticmethod
    def _axis_row(text: str, motor_combo: QComboBox, dir_combo: QComboBox) -> QHBoxLayout:
        row = QHBoxLayout()
        row.addWidget(QLabel(text))
        row.addWidget(motor_combo)
        row.addWidget(dir_combo)
        return row

    # ------------------------------------------------------ configuração
    @staticmethod
    def _set_combo_by_data(combo: QComboBox, data: int) -> None:
        idx = combo.findData(data)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _apply_config(self) -> None:
        """Preenche os widgets com os valores validados da configuração."""
        port = self.config.get("port")
        if port:
            self.port_combo.setCurrentText(port)
        self._set_combo_by_data(self.baud_combo, self.config.get("baud"))
        self.camera_spin.setValue(self.config.get("camera_index"))
        self._set_combo_by_data(self.x_motor_combo, self.config.get("x_motor_id"))
        self._set_combo_by_data(self.x_dir_combo, self.config.get("x_dir"))
        self._set_combo_by_data(self.y_motor_combo, self.config.get("y_motor_id"))
        self._set_combo_by_data(self.y_dir_combo, self.config.get("y_dir"))
        self.follow_step_spin.setValue(self.config.get("follow_step_deg"))
        self.follow_kp_spin.setValue(self.config.get("follow_kp_deg"))
        self.eye_spacing_target_spin.setValue(
            self.config.get("eye_spacing_target_ratio") * 100.0
        )
        self._set_combo_by_data(self.z_motor_a_combo, self.config.get("z_motor_a_id"))
        self._set_combo_by_data(self.z_motor_a_dir_combo, self.config.get("z_motor_a_dir"))
        self.z_motor_a_scale_spin.setValue(self.config.get("z_motor_a_scale"))
        self._set_combo_by_data(self.z_motor_b_combo, self.config.get("z_motor_b_id"))
        self._set_combo_by_data(self.z_motor_b_dir_combo, self.config.get("z_motor_b_dir"))
        self.z_motor_b_scale_spin.setValue(self.config.get("z_motor_b_scale"))
        self.z_step_spin.setValue(self.config.get("z_step_deg"))
        self.z_kp_spin.setValue(self.config.get("z_kp_deg"))
        self.z_limit_spin.setValue(self.config.get("z_soft_limit_deg"))
        self.z_follow_check.setChecked(self.config.get("z_enabled"))

    def _connect_config_signals(self) -> None:
        """Guarda automaticamente cada alteração através da abstração Config."""
        self.port_combo.currentIndexChanged.connect(self._save_port)
        self.port_combo.lineEdit().editingFinished.connect(self._save_port)
        self.baud_combo.currentIndexChanged.connect(self._save_baud)
        self.camera_spin.valueChanged.connect(self._save_camera_index)
        self.x_motor_combo.currentIndexChanged.connect(self._save_axis)
        self.x_dir_combo.currentIndexChanged.connect(self._save_axis)
        self.y_motor_combo.currentIndexChanged.connect(self._save_axis)
        self.y_dir_combo.currentIndexChanged.connect(self._save_axis)
        self.follow_step_spin.valueChanged.connect(self._save_follow_step)
        self.follow_kp_spin.valueChanged.connect(self._save_follow_kp)
        self.eye_spacing_target_spin.valueChanged.connect(self._save_eye_spacing_target)
        self.z_motor_a_combo.currentIndexChanged.connect(self._save_z_config)
        self.z_motor_a_dir_combo.currentIndexChanged.connect(self._save_z_config)
        self.z_motor_a_scale_spin.valueChanged.connect(self._save_z_config)
        self.z_motor_b_combo.currentIndexChanged.connect(self._save_z_config)
        self.z_motor_b_dir_combo.currentIndexChanged.connect(self._save_z_config)
        self.z_motor_b_scale_spin.valueChanged.connect(self._save_z_config)
        self.z_step_spin.valueChanged.connect(self._save_z_config)
        self.z_kp_spin.valueChanged.connect(self._save_z_config)
        self.z_limit_spin.valueChanged.connect(self._save_z_config)
        self.z_follow_check.toggled.connect(self._save_z_config)

    def _save_port(self) -> None:
        text = self.port_combo.currentText().strip()
        if text:
            self.config.set("port", text)

    def _save_baud(self) -> None:
        data = self.baud_combo.currentData()
        if data is not None:
            self.config.set("baud", int(data))

    def _save_camera_index(self, value: int) -> None:
        self.config.set("camera_index", int(value))

    def _save_axis(self) -> None:
        if self.x_motor_combo.currentData() is not None:
            self.config.set("x_motor_id", int(self.x_motor_combo.currentData()))
            self.config.set("x_dir", int(self.x_dir_combo.currentData()))
            self.config.set("y_motor_id", int(self.y_motor_combo.currentData()))
            self.config.set("y_dir", int(self.y_dir_combo.currentData()))

    def _save_follow_step(self, value: float) -> None:
        self.config.set("follow_step_deg", float(value))

    def _save_follow_kp(self, value: float) -> None:
        self.config.set("follow_kp_deg", float(value))

    def _save_eye_spacing_target(self, value: float) -> None:
        self.config.set("eye_spacing_target_ratio", float(value) / 100.0)
        self._update_eye_spacing_label()

    def _save_z_config(self, *_args) -> None:
        values = (
            ("z_motor_a_id", int(self.z_motor_a_combo.currentData())),
            ("z_motor_a_dir", int(self.z_motor_a_dir_combo.currentData())),
            ("z_motor_a_scale", float(self.z_motor_a_scale_spin.value())),
            ("z_motor_b_id", int(self.z_motor_b_combo.currentData())),
            ("z_motor_b_dir", int(self.z_motor_b_dir_combo.currentData())),
            ("z_motor_b_scale", float(self.z_motor_b_scale_spin.value())),
            ("z_step_deg", float(self.z_step_spin.value())),
            ("z_kp_deg", float(self.z_kp_spin.value())),
            ("z_soft_limit_deg", float(self.z_limit_spin.value())),
            ("z_enabled", self.z_follow_check.isChecked()),
        )
        for key, value in values:
            self.config.set(key, value)
        self._refresh_buttons()

    @Slot()
    def _capture_eye_spacing_target(self) -> None:
        if self.latest_eye_spacing_ratio is None:
            self._show_error("Não há rosto visível para calibrar a distância.")
            return
        self.eye_spacing_target_spin.setValue(self.latest_eye_spacing_ratio * 100.0)
        self._set_status("Alvo da distância guardado a partir da posição atual.")

    # --------------------------------------------------------------- câmara
    @Slot()
    def _toggle_camera(self) -> None:
        if self.camera_worker is not None and self.camera_worker.isRunning():
            if self.follow_active:
                self._stop_follow()
            self.camera_worker.requestInterruption()
            self.camera_worker.wait(5000)
            self.camera_worker = None
            self.camera_btn.setText("Iniciar câmara")
            self.video_label.setText("Pré-visualização parada")
            self.face_label.setText("Rosto: —")
            self.latest_eye_spacing_ratio = None
            self.eye_spacing_label.setText("Separação dos olhos: —")
            self._refresh_buttons()
            return

        self.camera_worker = CameraWorker(self.config)
        self.camera_worker.frame_ready.connect(self._show_frame)
        self.camera_worker.face_ready.connect(self._on_face)
        self.camera_worker.status.connect(self._set_status)
        self.camera_btn.setText("Parar câmara")
        self.camera_worker.start()

    @Slot(QImage)
    def _show_frame(self, image: QImage) -> None:
        self.video_label.setPixmap(
            QPixmap.fromImage(image).scaled(
                self.video_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    @Slot(float, float, float, bool)
    def _on_face(
        self,
        error_x: float,
        error_y: float,
        eye_spacing_ratio: float,
        has_face: bool,
    ) -> None:
        if has_face:
            self.latest_error = (error_x, error_y)
            self.latest_eye_spacing_ratio = eye_spacing_ratio
            self.face_label.setText(
                f"Olhos: X {error_x:+.3f}  Y {error_y:+.3f}  "
                f"(alvo {self.config.get('target_x'):.2f}/{self.config.get('target_y'):.2f})"
            )
        else:
            self.latest_error = None
            self.latest_eye_spacing_ratio = None
            self.face_label.setText("Rosto não detetado")
        self._update_eye_spacing_label()
        self._refresh_buttons()

    def _update_eye_spacing_label(self) -> None:
        target = self.config.get("eye_spacing_target_ratio")
        target_text = f"{target * 100:.1f}%" if target > 0 else "não definido"
        if self.latest_eye_spacing_ratio is None:
            current_text = "—"
        else:
            current_text = f"{self.latest_eye_spacing_ratio * 100:.1f}%"
        self.eye_spacing_label.setText(
            f"Separação dos olhos: atual {current_text} / alvo {target_text} "
            "(% da largura da imagem)"
        )

    # --------------------------------------------------------------- motores
    @Slot()
    def refresh_ports(self) -> None:
        current = self.port_combo.currentText().strip() or self.config.get("port")
        try:
            from serial.tools import list_ports

            ports = [p.device for p in list_ports.comports()]
        except Exception:
            ports = []
        self.port_combo.clear()
        for port in ports:
            self.port_combo.addItem(port)
        if current:
            if self.port_combo.findText(current) < 0:
                self.port_combo.addItem(current)
            self.port_combo.setCurrentText(current)
        elif ports:
            self.port_combo.setCurrentIndex(0)
        else:
            self.port_combo.addItem(self.config.get("port"))

    def _toggle_connection(self) -> None:
        if self.follow_active:
            self._show_error("Para a centragem antes de desligar.")
            return
        if self.motor_connected:
            self.disconnect_requested.emit()
            return
        port = self.port_combo.currentText().strip()
        if not port:
            self._show_error("Indica a porta serial.")
            return
        self.connect_btn.setEnabled(False)
        self.bus_label.setText("A ligar…")
        self.connect_requested.emit(port, int(self.baud_combo.currentData()))

    @Slot(bool)
    def _on_connection(self, connected: bool) -> None:
        self.motor_connected = connected
        self.connect_btn.setEnabled(True)
        self.connect_btn.setText("Desligar motores" if connected else "Ligar motores")
        self.bus_label.setText("Barramento ligado" if connected else "Motores desligados")
        if not connected:
            self._stop_follow()
            self.positions = {}
            self.manual_targets = {}
            self.follow_targets = {}
            self.torque_states = {}
            self.hw_errors = {}
        self._refresh_buttons()

    @Slot(object)
    def _on_states(self, states: dict) -> None:
        self.positions = {dxl_id: d["position_deg"] for dxl_id, d in states.items()}
        self.torque_states = {dxl_id: d["torque"] for dxl_id, d in states.items()}
        self.hw_errors = {dxl_id: d["hw_error"] for dxl_id, d in states.items()}
        self._update_motor_labels()
        self._refresh_buttons()

    def _update_motor_labels(self) -> None:
        for dxl_id, (label, _minus, _plus) in self.jog_buttons.items():
            if dxl_id not in self.positions:
                label.setText(f"ID {dxl_id}: —")
                continue
            real = self.positions[dxl_id]
            target = self.manual_targets.get(dxl_id, real)
            torque = self.torque_states.get(dxl_id)
            hw = self.hw_errors.get(dxl_id)
            parts = [f"ID {dxl_id}: alvo {target:+.1f}° / real {real:+.1f}°"]
            if torque is False:
                parts.append("TORQUE OFF!")
            if hw:
                parts.append(f"HW_ERR {hw}")
            label.setText("  ".join(parts))

    def _jog(self, dxl_id: int, direction: int) -> None:
        if not self.motor_connected:
            self._show_error("Liga os motores primeiro.")
            return
        if self.follow_active:
            self._show_error("Para a centragem antes de mover manualmente.")
            return
        if dxl_id not in self.positions:
            self._show_error(f"Motor ID {dxl_id} não detetado.")
            return
        base = self.manual_targets.get(dxl_id)
        if base is None:
            base = self.positions[dxl_id]
        soft_limit = self.config.get("soft_limit_deg")
        step = self.config.get("manual_step_deg")
        target = max(-soft_limit, min(soft_limit, base + direction * step))
        if abs(target - base) < 1e-6:
            self._set_status(f"ID {dxl_id}: limite atingido (±{soft_limit:.0f}°).")
            return
        self.manual_targets[dxl_id] = target
        self.move_requested.emit(dxl_id, target)
        self._set_status(f"ID {dxl_id}: alvo {target:+.1f}° relativo ao zero.")
        self._update_motor_labels()

    def _z_config_error(self, require_target: bool = False) -> str | None:
        x_id = int(self.x_motor_combo.currentData())
        y_id = int(self.y_motor_combo.currentData())
        motor_a = int(self.z_motor_a_combo.currentData())
        motor_b = int(self.z_motor_b_combo.currentData())
        dir_a = int(self.z_motor_a_dir_combo.currentData())
        dir_b = int(self.z_motor_b_dir_combo.currentData())

        if motor_a == motor_b:
            return "Os dois motores configurados para Z têm de ser diferentes."
        if x_id == y_id:
            return "X e Y têm de usar motores diferentes."
        if motor_a in (x_id, y_id) or motor_b in (x_id, y_id):
            return "Os motores Z têm de ser distintos dos motores X e Y."
        if dir_a == 0 or dir_b == 0:
            return "Configure e teste o sentido Z+ dos dois motores."
        if self.motor_connected and (
            motor_a not in self.positions or motor_b not in self.positions
        ):
            return "Um dos motores Z não foi detetado no barramento."
        if require_target and self.config.get("eye_spacing_target_ratio") <= 0:
            return "Defina primeiro a separação-alvo dos olhos."
        return None

    def _move_z_pair(self, direction: int, during_follow: bool) -> bool:
        """Move os dois motores Z juntos; +1 aproxima, -1 afasta."""
        step = float(self.z_step_spin.value())
        return self._move_z_pair_delta(direction * step, during_follow)

    def _move_z_pair_delta(self, delta_deg: float, during_follow: bool) -> bool:
        """Move o par Z por um delta assinado, em graus lógicos."""
        error = self._z_config_error()
        if error:
            self._show_error(error)
            return False

        settings = (
            (
                int(self.z_motor_a_combo.currentData()),
                int(self.z_motor_a_dir_combo.currentData()),
                float(self.z_motor_a_scale_spin.value()),
            ),
            (
                int(self.z_motor_b_combo.currentData()),
                int(self.z_motor_b_dir_combo.currentData()),
                float(self.z_motor_b_scale_spin.value()),
            ),
        )
        targets = self.follow_targets if during_follow else self.manual_targets
        limit = float(self.z_limit_spin.value())
        proposed = []

        for dxl_id, z_sign, scale in settings:
            base = targets.get(dxl_id, self.positions.get(dxl_id))
            if base is None:
                self._show_error(f"Posição do motor Z ID {dxl_id} indisponível.")
                return False
            target = base + delta_deg * z_sign * scale
            if abs(target) > limit + 1e-9:
                self._set_status(
                    f"Limite Z atingido (±{limit:.1f}° relativos à posição ao ligar)."
                )
                return False
            proposed.append((dxl_id, target))

        for dxl_id, target in proposed:
            targets[dxl_id] = target
        self.move_pair_requested.emit(
            proposed[0][0],
            proposed[0][1],
            proposed[1][0],
            proposed[1][1],
        )
        self.last_z_command_at = time.monotonic()
        self._update_motor_labels()
        return True

    def _jog_z(self, direction: int) -> None:
        if not self.motor_connected:
            self._show_error("Liga os motores primeiro.")
            return
        if self.follow_active:
            self._show_error("Para a centragem antes de testar Z manualmente.")
            return
        camera_running = self.camera_worker is not None and self.camera_worker.isRunning()
        if not camera_running or self.latest_eye_spacing_ratio is None:
            self._show_error("Inicia a câmara e mantém o rosto visível para testar Z.")
            return
        if self._move_z_pair(direction, during_follow=False):
            direction_text = "aproxima" if direction > 0 else "afasta"
            self._set_status(
                f"Comando Z para {direction_text}; confirma que a separação dos olhos "
                "muda no sentido esperado."
            )

    # ---------------------------------------------------------------- follow
    def _toggle_follow(self) -> None:
        if self.follow_active:
            self._stop_follow()
            return
        if not self.motor_connected or not (self.camera_worker and self.camera_worker.isRunning()):
            self._show_error("Liga os motores e a câmara primeiro.")
            return
        x_id = int(self.x_motor_combo.currentData())
        y_id = int(self.y_motor_combo.currentData())
        if x_id == y_id:
            self._show_error("X e Y têm de ser motores diferentes.")
            return
        if self.z_follow_check.isChecked():
            z_error = self._z_config_error(require_target=True)
            if z_error:
                self._show_error(z_error)
                return
        if self.latest_error is None:
            self._show_error("Rosto não visível; a centragem não foi iniciada.")
            return

        motion_axes = "X/Y"
        if self.z_follow_check.isChecked():
            motion_axes += "/Z (aproximação)"
        answer = QMessageBox.warning(
            self,
            "Centragem",
            f"A centragem pode mover os eixos {motion_axes}. Apoia mecanicamente o "
            "braço e mantém as pessoas afastadas. Confirma que os sentidos de Z "
            "foram testados. Continuar?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        self.follow_targets = {
            x_id: self.manual_targets.get(x_id, self.positions.get(x_id, 0.0)),
            y_id: self.manual_targets.get(y_id, self.positions.get(y_id, 0.0)),
        }
        if self.z_follow_check.isChecked():
            z_id_a = int(self.z_motor_a_combo.currentData())
            z_id_b = int(self.z_motor_b_combo.currentData())
            self.follow_targets[z_id_a] = self.manual_targets.get(
                z_id_a,
                self.positions[z_id_a],
            )
            self.follow_targets[z_id_b] = self.manual_targets.get(
                z_id_b,
                self.positions[z_id_b],
            )
        self.follow_active = True
        self.follow_timer.start()
        self.status_label.setText("Centragem ativa.")
        self._refresh_buttons()

    def _follow_tick(self) -> None:
        if not self.follow_active:
            self.follow_timer.stop()
            return
        if not self.motor_connected or not (self.camera_worker and self.camera_worker.isRunning()):
            self._stop_follow()
            return
        if self.latest_error is None:
            return

        error_x, error_y = self.latest_error
        max_step = float(self.follow_step_spin.value())
        kp = self.config.get("follow_kp_deg")
        deadband = self.config.get("follow_deadband")
        soft_limit = self.config.get("soft_limit_deg")
        x_id = int(self.x_motor_combo.currentData())
        x_dir = int(self.x_dir_combo.currentData())
        y_id = int(self.y_motor_combo.currentData())
        y_dir = int(self.y_dir_combo.currentData())

        for dxl_id, axis_error, direction in ((x_id, error_x, x_dir), (y_id, error_y, y_dir)):
            if abs(axis_error) <= deadband:
                continue
            error_outside_deadband = axis_error - math.copysign(deadband, axis_error)
            delta = max(-max_step, min(max_step, direction * kp * error_outside_deadband))
            target = self.follow_targets[dxl_id] + delta
            target = max(-soft_limit, min(soft_limit, target))
            self.follow_targets[dxl_id] = target
            self.move_requested.emit(dxl_id, target)

        if self.z_follow_check.isChecked() and self.latest_eye_spacing_ratio is not None:
            target_spacing = self.config.get("eye_spacing_target_ratio")
            spacing_error = target_spacing - self.latest_eye_spacing_ratio
            z_deadband = self.config.get("eye_spacing_deadband_ratio")
            update_period = self.config.get("z_update_period_ms") / 1000.0
            if (
                abs(spacing_error) > z_deadband
                and time.monotonic() - self.last_z_command_at >= update_period
            ):
                # Eye spacing abaixo do alvo: rosto demasiado longe -> aproximar.
                error_outside_deadband = spacing_error - math.copysign(
                    z_deadband,
                    spacing_error,
                )
                max_step = float(self.z_step_spin.value())
                delta_deg = max(
                    -max_step,
                    min(max_step, self.config.get("z_kp_deg") * error_outside_deadband),
                )
                self._move_z_pair_delta(delta_deg, during_follow=True)

    def _stop_follow(self) -> None:
        self.follow_timer.stop()
        self.follow_active = False
        self.manual_targets.update(self.follow_targets)
        self.status_label.setText("Centragem parada.")
        self._refresh_buttons()

    # ---------------------------------------------------------------- apoio
    def _refresh_buttons(self) -> None:
        camera_running = self.camera_worker is not None and self.camera_worker.isRunning()
        has_face = self.latest_error is not None
        for dxl_id, (_label, minus, plus) in self.jog_buttons.items():
            enabled = (
                self.motor_connected
                and not self.follow_active
                and dxl_id in self.positions
            )
            minus.setEnabled(enabled)
            plus.setEnabled(enabled)

        self.capture_eye_spacing_btn.setEnabled(self.latest_eye_spacing_ratio is not None)
        z_manual_enabled = (
            self.motor_connected
            and not self.follow_active
            and camera_running
            and has_face
            and self._z_config_error() is None
        )
        self.z_retract_btn.setEnabled(z_manual_enabled)
        self.z_approach_btn.setEnabled(z_manual_enabled)

        z_follow_valid = (
            not self.z_follow_check.isChecked()
            or self._z_config_error(require_target=True) is None
        )
        can_follow = (
            self.motor_connected
            and camera_running
            and has_face
            and int(self.x_motor_combo.currentData()) != int(self.y_motor_combo.currentData())
            and z_follow_valid
        )
        self.follow_btn.setEnabled(self.follow_active or can_follow)
        self.follow_btn.setText("Parar centragem" if self.follow_active else "Iniciar centragem")
        if self.z_follow_check.isChecked() and not z_follow_valid:
            self.follow_btn.setToolTip(
                self._z_config_error(require_target=True)
                or "Configuração Z inválida."
            )
        else:
            self.follow_btn.setToolTip("")

        z_config_widgets = (
            self.z_motor_a_combo,
            self.z_motor_a_dir_combo,
            self.z_motor_a_scale_spin,
            self.z_motor_b_combo,
            self.z_motor_b_dir_combo,
            self.z_motor_b_scale_spin,
            self.z_step_spin,
            self.z_kp_spin,
            self.z_limit_spin,
        )
        for widget in z_config_widgets:
            widget.setEnabled(not self.follow_active)
        self.z_follow_check.setEnabled(not self.follow_active)

    @Slot(str)
    def _set_status(self, message: str) -> None:
        self.status_label.setText(message)
        self.status_label.setStyleSheet("")

    @Slot(str)
    def _show_error(self, message: str) -> None:
        self.status_label.setText(message)
        self.status_label.setStyleSheet("color:#b00020;")

    def closeEvent(self, event) -> None:
        if self.motor_connected:
            answer = QMessageBox.warning(
                self,
                "Fechar",
                "Ao fechar será pedido torque-off; o braço pode ceder sob gravidade. "
                "Continuar?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return

        if self.follow_active:
            self._stop_follow()
        if self.camera_worker is not None and self.camera_worker.isRunning():
            self.camera_worker.requestInterruption()
            self.camera_worker.wait(5000)
        if self.motor_connected:
            self.disconnect_requested.emit()
        self.motor_thread.quit()
        self.motor_thread.wait(5000)
        event.accept()


def main() -> int:
    app = QApplication(sys.argv)
    config = Config()
    window = MainWindow(config)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
