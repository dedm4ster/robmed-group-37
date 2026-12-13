"""Qt interface for a four-motor face-centering robot prototype.

Run from this directory after installing requirements-gui.txt:
    python robot_gui.py

The application provides OpenCV face-centre detection, manual motor control,
automatic image-space calibration, and calibrated face-centering.
"""

from __future__ import annotations

import math
import os
import json
import statistics
import sys
import threading
import time
import urllib.request
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from PySide6.QtCore import QObject, QThread, QTimer, Qt, Signal, Slot
from PySide6.QtGui import QCloseEvent, QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)


APP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = APP_DIR / "robot_config.json"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MOTOR_IDS = (1, 2, 3, 4)
SOFT_LIMIT_DEG = 30.0
PROFILE_VELOCITY = 10
PROFILE_ACCELERATION = 5
CALIBRATION_STEP_DEG = 2.0
FOLLOW_PERIOD_MS = 100
FOLLOW_GAIN = 0.30
FOLLOW_DEADBAND = 0.012
FOLLOW_MAX_STEP_DEG = 0.4
CALIBRATION_POSE_TOLERANCE_DEG = 3.0

DEFAULT_CONFIG = {
    "version": 1,
    "camera_source": "http://10.251.0.193:81/stream",
    "model_path": str(APP_DIR / "face_landmarker.task"),
    "serial_port": "COM4" if os.name == "nt" else "/dev/ttyUSB0",
    "baud": 1_000_000,
    "manual_step_deg": 2.0,
    "calibration": None,
}


class ConfigStore:
    """Small, human-readable settings file with atomic replacement."""

    def __init__(self, path: Path = CONFIG_PATH):
        self.path = path
        self.data = dict(DEFAULT_CONFIG)
        self.warning = ""
        if path.is_file():
            try:
                loaded = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict) and loaded.get("version") == 1:
                    self.data.update(loaded)
                else:
                    self.warning = "Configuração inválida/antiga; a usar valores predefinidos."
            except Exception as exc:
                self.warning = f"Não foi possível ler {path.name}: {exc}"

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(
            json.dumps(self.data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, self.path)


class FaceSamples:
    """Thread-safe recent face-centre errors, normalized to image dimensions."""

    def __init__(self, maxlen: int = 100):
        self._samples = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def add(self, error_x: float, error_y: float) -> None:
        with self._lock:
            self._samples.append((time.monotonic(), error_x, error_y))

    def average(self, window_s: float = 0.5, min_count: int = 4):
        now = time.monotonic()
        with self._lock:
            recent = [s for s in self._samples if now - s[0] <= window_s]
        if len(recent) < min_count:
            return None
        return (
            statistics.mean(s[1] for s in recent),
            statistics.mean(s[2] for s in recent),
        )

    def latest(self, max_age_s: float = 0.5):
        now = time.monotonic()
        with self._lock:
            if not self._samples or now - self._samples[-1][0] > max_age_s:
                return None
            sample = self._samples[-1]
        return sample[1], sample[2]

    def is_stable(self, window_s: float = 1.0, max_range: float = 0.04) -> bool:
        now = time.monotonic()
        with self._lock:
            recent = [s for s in self._samples if now - s[0] <= window_s]
        if len(recent) < 8:
            return False
        range_x = max(s[1] for s in recent) - min(s[1] for s in recent)
        range_y = max(s[2] for s in recent) - min(s[2] for s in recent)
        return range_x <= max_range and range_y <= max_range


class CameraWorker(QThread):
    """Run the three-landmark MediaPipe pipeline from camera_only_codeV3.1."""

    frame_ready = Signal(QImage)
    status_changed = Signal(str)
    face_metrics = Signal(str)

    def __init__(self, source: str, model_path: str, face_samples: FaceSamples):
        super().__init__()
        self.source = source.strip()
        self.model_path = Path(model_path).expanduser()
        self.face_samples = face_samples

    def _ensure_model(self) -> None:
        if self.model_path.is_file():
            return
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.model_path.with_suffix(self.model_path.suffix + ".download")
        self.status_changed.emit("A descarregar o modelo MediaPipe…")
        try:
            request = urllib.request.Request(
                MODEL_URL, headers={"User-Agent": "robot-face-tracker/1.0"}
            )
            with urllib.request.urlopen(request, timeout=60) as response:
                temporary.write_bytes(response.read())
            if temporary.stat().st_size < 1_000_000:
                raise IOError("o ficheiro do modelo descarregado parece incompleto")
            os.replace(temporary, self.model_path)
        finally:
            if temporary.exists():
                temporary.unlink()

    @staticmethod
    def _camera_source(source: str):
        # A numeric source selects a local USB camera; URLs select an IP stream.
        if source.isdigit():
            return int(source)
        return source

    def run(self) -> None:
        capture = None
        failed = False
        try:
            if not self.source:
                raise ValueError("Indique o índice da câmara (p. ex. 0) ou o URL do stream.")
            self._ensure_model()

            base_options = python.BaseOptions(model_asset_path=str(self.model_path))
            options = vision.FaceLandmarkerOptions(
                base_options=base_options,
                num_faces=1,
                min_face_detection_confidence=0.5,
            )
            detector = vision.FaceLandmarker.create_from_options(options)

            capture = cv2.VideoCapture(self._camera_source(self.source))
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not capture.isOpened():
                raise IOError(f"Não foi possível abrir a câmara/stream: {self.source}")

            self.status_changed.emit(f"Câmara ligada: {self.source}")
            while not self.isInterruptionRequested():
                ok, frame = capture.read()
                if not ok or frame is None:
                    self.status_changed.emit("Sem imagem da câmara; a tentar novamente…")
                    self.msleep(50)
                    continue

                height, width = frame.shape[:2]
                desired = {
                    "left_eye": (int(width * 0.40), int(height * 0.42)),
                    "right_eye": (int(width * 0.60), int(height * 0.42)),
                    "mouth": (int(width * 0.50), int(height * 0.62)),
                }
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                result = detector.detect(mp_image)

                points = None
                if result.face_landmarks:
                    landmarks = result.face_landmarks[0]
                    points = {
                        "left_eye": (
                            int(landmarks[33].x * width),
                            int(landmarks[33].y * height),
                        ),
                        "right_eye": (
                            int(landmarks[263].x * width),
                            int(landmarks[263].y * height),
                        ),
                        "mouth": (
                            int(landmarks[13].x * width),
                            int(landmarks[13].y * height),
                        ),
                    }

                if points is None:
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
                    self.face_metrics.emit("Rosto não detetado")
                else:
                    for name in ("left_eye", "right_eye", "mouth"):
                        current = points[name]
                        target = desired[name]
                        cv2.circle(frame, current, 6, (0, 255, 0), -1)
                        cv2.circle(frame, target, 7, (0, 0, 255), 2)
                        cv2.line(frame, current, target, (0, 255, 255), 1)

                    eye_mid_x = (points["left_eye"][0] + points["right_eye"][0]) / 2
                    eye_mid_y = (points["left_eye"][1] + points["right_eye"][1]) / 2
                    target_eye_mid_x = (
                        desired["left_eye"][0] + desired["right_eye"][0]
                    ) / 2
                    target_eye_mid_y = (
                        desired["left_eye"][1] + desired["right_eye"][1]
                    ) / 2
                    error_x = eye_mid_x - target_eye_mid_x
                    error_y = eye_mid_y - target_eye_mid_y
                    self.face_samples.add(error_x / width, error_y / height)
                    cv2.putText(
                        frame,
                        f"Erro olhos: x={error_x:+.0f}px y={error_y:+.0f}px",
                        (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    self.face_metrics.emit(
                        f"Olhos: Δx={error_x:+.0f}px, Δy={error_y:+.0f}px  |  "
                        f"Boca: ({points['mouth'][0]}, {points['mouth'][1]}) px"
                    )

                rgb_display = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, channels = rgb_display.shape
                image = QImage(
                    rgb_display.data,
                    w,
                    h,
                    channels * w,
                    QImage.Format.Format_RGB888,
                ).copy()
                self.frame_ready.emit(image)

        except Exception as exc:
            failed = True
            self.status_changed.emit(f"Erro na câmara/MediaPipe: {exc}")
        finally:
            if capture is not None:
                capture.release()
            if detector is not None:
                detector.close()
            if not failed:
                self.status_changed.emit("Câmara parada")


class MotorWorker(QObject):
    """Owns the serial bus; all Dynamixel I/O stays off the GUI thread."""

    connection_changed = Signal(bool)
    status_changed = Signal(str)
    error_occurred = Signal(str)
    states_ready = Signal(object)
    finished = Signal()

    def __init__(self):
        super().__init__()
        self.bus = None
        self.ids = MOTOR_IDS
        self.models: dict[int, int] = {}
        self.zero_positions: dict[int, float] = {}
        self.latest_positions: dict[int, float] = {}
        self.timer = None
        self.poll_count = 0
        self.status_cache: dict[int, tuple[bool | None, int | None]] = {}
        self.prepared: set[int] = set()

    @Slot(str, int)
    def connect_bus(self, port_name: str, baud: int) -> None:
        if self.bus is not None:
            self._close_bus()
        try:
            from dxl_bus import ADDR, DynamixelBus

            self.bus = DynamixelBus(port_name, baud=baud)
            self.bus.open()
            self.models = {}
            for dxl_id in self.ids:
                self.bus.ping(dxl_id)
                self.models[dxl_id] = self.bus.models[dxl_id]

            initial = self.bus.read_states_with_pwm(self.ids)
            self.latest_positions = {i: initial[i][0] for i in self.ids}
            # The pose at connection time is the temporary zero for manual jogging.
            self.zero_positions = dict(self.latest_positions)
            self.poll_count = 0
            self.status_cache = {}
            self.prepared = set()

            self.timer = QTimer(self)
            self.timer.timeout.connect(self._poll)
            self.timer.start(200)
            self._publish_states(initial, refresh_status=True)
            self.connection_changed.emit(True)
            self.status_changed.emit(
                f"Ligado a {port_name} @ {baud} baud; IDs {', '.join(map(str, self.ids))} detetados"
            )
        except Exception as exc:
            self.error_occurred.emit(f"Falha ao ligar aos motores: {exc}")
            self.connection_changed.emit(False)
            # A failed discovery must not alter torque on any motor.
            if self.bus is not None:
                try:
                    self.bus.port.closePort()
                except Exception:
                    pass
                self.bus = None

    def _publish_states(self, states, refresh_status: bool = False) -> None:
        from dxl_bus import ADDR

        snapshot = {}
        for dxl_id in self.ids:
            q, velocity, effort_raw, pwm_raw = states[dxl_id]
            model = self.models.get(dxl_id)
            if refresh_status or dxl_id not in self.status_cache:
                try:
                    torque_enabled = bool(
                        self.bus.read(dxl_id, ADDR["TORQUE_ENABLE"], 1, signed=False)
                    )
                    hardware_error = self.bus.hardware_error(dxl_id)
                    self.status_cache[dxl_id] = (torque_enabled, hardware_error)
                except Exception:
                    self.status_cache[dxl_id] = (None, None)
            torque_enabled, hardware_error = self.status_cache.get(
                dxl_id, (None, None)
            )
            if torque_enabled is False:
                self.prepared.discard(dxl_id)

            if model == 1060:
                effort_text = f"{effort_raw * 0.1:.1f}% carga estimada"
            elif model == 1200:
                effort_text = f"{effort_raw} mA"
            else:
                effort_text = str(effort_raw)

            snapshot[dxl_id] = {
                "model": self.bus.model_name(dxl_id),
                "position_deg": math.degrees(q - self.zero_positions.get(dxl_id, q)),
                "encoder_deg": math.degrees(q),
                "velocity_deg_s": math.degrees(velocity),
                "effort": effort_text,
                "pwm_percent": pwm_raw * 100.0 / 885.0,
                "torque": torque_enabled,
                "hardware_error": hardware_error,
            }
        self.states_ready.emit(snapshot)

    @Slot()
    def _poll(self) -> None:
        if self.bus is None:
            return
        try:
            states = self.bus.read_states_with_pwm(self.ids)
            self.latest_positions = {i: states[i][0] for i in self.ids}
            self.poll_count += 1
            self._publish_states(states, refresh_status=(self.poll_count % 5 == 0))
        except Exception as exc:
            self.error_occurred.emit(f"Leitura do barramento falhou: {exc}")
            self.status_changed.emit(
                "Falha de comunicação; os watchdogs dos motores, se configurados, poderão atuar."
            )
            if self.timer is not None:
                self.timer.stop()

    @Slot(int, float)
    def move_motor(self, dxl_id: int, relative_degrees: float) -> None:
        if self.bus is None:
            self.error_occurred.emit("Ligue aos motores antes de os mover.")
            return
        if dxl_id not in self.ids:
            self.error_occurred.emit(f"ID de motor inválido: {dxl_id}")
            return
        if not math.isfinite(relative_degrees) or abs(relative_degrees) > SOFT_LIMIT_DEG:
            self.error_occurred.emit(
                f"Alvo fora do limite inicial de ±{SOFT_LIMIT_DEG:.0f}° relativo ao zero atual."
            )
            return

        from dxl_bus import ADDR, MODE

        target = self.zero_positions[dxl_id] + math.radians(relative_degrees)
        # Position mode on these motors is single-turn; reject, never wrap a goal.
        if target < -math.pi or target > math.pi - 2 * math.pi / 4096:
            self.error_occurred.emit(
                f"ID {dxl_id}: alvo excede o intervalo de posição de uma volta."
            )
            return

        try:
            mode = self.bus.read(
                dxl_id, ADDR["OPERATING_MODE"], 1, signed=False
            )
            torque = bool(
                self.bus.read(dxl_id, ADDR["TORQUE_ENABLE"], 1, signed=False)
            )
            if mode != MODE["POSITION"]:
                self.bus.set_mode(dxl_id, MODE["POSITION"])
                torque = False
                self.prepared.discard(dxl_id)

            needs_setup = dxl_id not in self.prepared or not torque
            if not torque:
                self.bus.set_position_gains(dxl_id, kp=180, kd=0)
            if needs_setup:
                self.bus.clear_bus_watchdog(dxl_id)
                self.bus.set_bus_watchdog(dxl_id, 1000)
                self.bus.write(dxl_id, ADDR["PROFILE_VEL"], 4, PROFILE_VELOCITY)
                self.bus.write(dxl_id, ADDR["PROFILE_ACC"], 4, PROFILE_ACCELERATION)
            # Write the goal before enabling torque to reduce unexpected jumps.
            self.bus.command_position(dxl_id, target)
            if not torque:
                self.bus.torque(dxl_id, True)
            self.prepared.add(dxl_id)
            self.status_cache[dxl_id] = (
                True,
                self.status_cache.get(dxl_id, (None, None))[1],
            )
            self.status_changed.emit(
                f"ID {dxl_id}: alvo manual {relative_degrees:+.1f}° relativo ao zero"
            )
        except Exception as exc:
            self.error_occurred.emit(f"Falha ao comandar ID {dxl_id}: {exc}")

    @Slot()
    def zero_all(self) -> None:
        if self.bus is None:
            self.error_occurred.emit("Ligue aos motores para definir os zeros.")
            return
        try:
            states = self.bus.read_states_with_pwm(self.ids)
            self.latest_positions = {i: states[i][0] for i in self.ids}
            self.zero_positions = dict(self.latest_positions)
            self._publish_states(states, refresh_status=True)
            self.status_changed.emit(
                "Zeros definidos nas posições atuais; nenhum motor foi movido."
            )
        except Exception as exc:
            self.error_occurred.emit(f"Não foi possível definir os zeros: {exc}")

    @Slot(int)
    def torque_off_motor(self, dxl_id: int) -> None:
        if self.bus is None:
            return
        try:
            self.bus.torque(dxl_id, False)
            self.prepared.discard(dxl_id)
            self.status_changed.emit(
                f"Torque desligado no ID {dxl_id}; o braço pode ceder sob gravidade."
            )
        except Exception as exc:
            self.error_occurred.emit(f"Não foi possível desligar torque no ID {dxl_id}: {exc}")

    def _close_bus(self) -> None:
        if self.timer is not None:
            self.timer.stop()
            self.timer.deleteLater()
            self.timer = None
        if self.bus is not None:
            try:
                # DynamixelBus.close() attempts torque-off before closing the port.
                self.bus.close()
            except Exception as exc:
                self.error_occurred.emit(f"Erro ao fechar o barramento: {exc}")
            self.bus = None
        self.connection_changed.emit(False)

    @Slot()
    def disconnect_bus(self) -> None:
        self._close_bus()
        self.status_changed.emit("Barramento desligado; foi solicitado torque-off.")

    @Slot()
    def shutdown(self) -> None:
        self._close_bus()
        self.finished.emit()


class MotorPanel(QGroupBox):
    move_requested = Signal(int, float)
    torque_off_requested = Signal(int)

    def __init__(self, dxl_id: int, step_control: QDoubleSpinBox, parent=None):
        super().__init__(f"Motor ID {dxl_id}", parent)
        self.dxl_id = dxl_id
        self.step_control = step_control
        self.target = QDoubleSpinBox()
        self.target.setRange(-SOFT_LIMIT_DEG, SOFT_LIMIT_DEG)
        self.target.setDecimals(1)
        self.target.setSingleStep(1.0)
        self.target.setSuffix("°")

        self.model_label = QLabel("Modelo: —")
        self.position_label = QLabel("Posição relativa: —")
        self.velocity_label = QLabel("Velocidade: —")
        self.effort_label = QLabel("Esforço: —")
        self.pwm_label = QLabel("PWM presente: —")
        self.torque_label = QLabel("Torque: —")
        self.error_label = QLabel("Erro hardware: —")

        move_minus = QPushButton("− passo")
        move_plus = QPushButton("+ passo")
        move_target = QPushButton("Mover ao alvo")
        torque_off = QPushButton("Torque OFF")
        torque_off.setToolTip(
            "Desliga o torque deste motor. O braço pode ceder sob gravidade."
        )

        move_minus.clicked.connect(lambda _checked=False: self._jog(-1))
        move_plus.clicked.connect(lambda _checked=False: self._jog(1))
        move_target.clicked.connect(
            lambda: self.move_requested.emit(self.dxl_id, self.target.value())
        )
        torque_off.clicked.connect(
            lambda: self.torque_off_requested.emit(self.dxl_id)
        )

        layout = QVBoxLayout(self)
        for label in (
            self.model_label,
            self.position_label,
            self.velocity_label,
            self.effort_label,
            self.pwm_label,
            self.torque_label,
            self.error_label,
        ):
            layout.addWidget(label)

        target_row = QHBoxLayout()
        target_row.addWidget(QLabel("Alvo:"))
        target_row.addWidget(self.target)
        target_row.addWidget(move_target)
        layout.addLayout(target_row)

        jog_row = QHBoxLayout()
        jog_row.addWidget(move_minus)
        jog_row.addWidget(move_plus)
        jog_row.addWidget(torque_off)
        layout.addLayout(jog_row)

    def _jog(self, direction: int) -> None:
        target = self.target.value() + direction * self.step_control.value()
        target = max(-SOFT_LIMIT_DEG, min(SOFT_LIMIT_DEG, target))
        self.target.setValue(target)
        self.move_requested.emit(self.dxl_id, target)

    def update_state(self, state: dict) -> None:
        self.model_label.setText(f"Modelo: {state['model']}")
        self.position_label.setText(
            f"Posição relativa ao zero: {state['position_deg']:+.1f}° "
            f"(encoder {state['encoder_deg']:+.1f}°)"
        )
        self.velocity_label.setText(
            f"Velocidade: {state['velocity_deg_s']:+.1f}°/s"
        )
        self.effort_label.setText(f"Esforço medido: {state['effort']}")
        self.pwm_label.setText(f"PWM presente: {state['pwm_percent']:+.1f}%")
        torque = state["torque"]
        self.torque_label.setText(
            "Torque: ligado" if torque is True else
            "Torque: desligado" if torque is False else "Torque: sem leitura"
        )
        hw_error = state["hardware_error"]
        if hw_error is None:
            self.error_label.setText("Erro hardware: sem leitura")
        elif hw_error == 0:
            self.error_label.setText("Erro hardware: nenhum")
            self.error_label.setStyleSheet("")
        else:
            self.error_label.setText(f"Erro hardware: 0x{hw_error:02X}")
            self.error_label.setStyleSheet("color: #b00020; font-weight: bold;")


class RobotWindow(QMainWindow):
    connect_requested = Signal(str, int)
    disconnect_requested = Signal()
    move_requested = Signal(int, float)
    zero_requested = Signal()
    torque_off_requested = Signal(int)
    shutdown_requested = Signal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("RobMed — Seguimento facial")
        self.resize(1400, 900)
        self.config_store = ConfigStore()
        self.config = self.config_store.data
        self.camera_worker = None
        self.motor_connected = False
        self.motor_states = {}
        self.face_samples = FaceSamples()
        self.calibration_active = False
        self.calibration_returning = False
        self.calibration_valid = False
        self.calibration_phase = ""
        self.calibration_index = 0
        self.calibration_data = self.config.get("calibration")
        self.calibration_columns = {}
        self.calibration_base_rel = {}
        self.calibration_pose_encoder_deg = {}
        self.calibration_before = None
        self.calibration_delta_deg = 0.0
        self.calibration_target_rel = 0.0
        self.calibration_deadline = 0.0
        self.calibration_settle_at = None
        self.follow_active = False
        self.follow_targets = {}
        self._checked_saved_pose = False

        self.config_save_timer = QTimer(self)
        self.config_save_timer.setSingleShot(True)
        self.config_save_timer.setInterval(500)
        self.config_save_timer.timeout.connect(self._save_config)
        self.calibration_timer = QTimer(self)
        self.calibration_timer.setInterval(100)
        self.calibration_timer.timeout.connect(self._calibration_tick)
        self.follow_timer = QTimer(self)
        self.follow_timer.setInterval(FOLLOW_PERIOD_MS)
        self.follow_timer.timeout.connect(self._follow_tick)

        self.motor_thread = QThread(self)
        self.motor_worker = MotorWorker()
        self.motor_worker.moveToThread(self.motor_thread)
        self.connect_requested.connect(self.motor_worker.connect_bus)
        self.disconnect_requested.connect(self.motor_worker.disconnect_bus)
        self.move_requested.connect(self.motor_worker.move_motor)
        self.zero_requested.connect(self.motor_worker.zero_all)
        self.torque_off_requested.connect(self.motor_worker.torque_off_motor)
        self.shutdown_requested.connect(self.motor_worker.shutdown)
        self.motor_worker.connection_changed.connect(self._on_motor_connection)
        self.motor_worker.status_changed.connect(self._set_status)
        self.motor_worker.error_occurred.connect(self._show_error)
        self.motor_worker.states_ready.connect(self._update_motor_states)
        self.motor_worker.finished.connect(
            self.motor_thread.quit, Qt.ConnectionType.DirectConnection
        )
        self.motor_thread.start()

        self._build_ui()
        self.refresh_ports()
        if self.config_store.warning:
            self._show_error(self.config_store.warning)
        else:
            self._save_config()

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)

        warning = QLabel(
            "Calibração e seguimento movem os motores. Apoie mecanicamente o braço, "
            "mantenha a pessoa e as mãos fora da zona de movimento. A câmara usa "
            "MediaPipe Face Landmarker com os três pontos do notebook V3.1."
        )
        warning.setWordWrap(True)
        warning.setStyleSheet(
            "background:#fff1cc; color:#593c00; padding:8px; font-weight:bold;"
        )
        root.addWidget(warning)

        connection_box = QGroupBox("Barramento Dynamixel")
        connection_layout = QHBoxLayout(connection_box)
        self.port_combo = QComboBox()
        self.port_combo.setEditable(True)
        self.port_combo.setMinimumWidth(180)
        self.port_combo.setCurrentText(str(self.config.get("serial_port", DEFAULT_CONFIG["serial_port"])))
        self.refresh_button = QPushButton("Atualizar portas")
        self.refresh_button.clicked.connect(self.refresh_ports)
        self.baud_combo = QComboBox()
        for baud in (57600, 115200, 1_000_000):
            self.baud_combo.addItem(f"{baud:,} baud".replace(",", " "), baud)
        baud_index = self.baud_combo.findData(int(self.config.get("baud", 1_000_000)))
        self.baud_combo.setCurrentIndex(baud_index if baud_index >= 0 else 2)
        self.connect_button = QPushButton("Ligar motores (IDs 1–4)")
        self.connect_button.clicked.connect(self._toggle_motor_connection)
        self.zero_button = QPushButton("Definir zero na pose atual")
        self.zero_button.setToolTip(
            "Atualiza apenas a referência dos quatro motores; não os move."
        )
        self.zero_button.clicked.connect(self._zero_all)
        self.motor_connection_label = QLabel("Motores desligados")
        connection_layout.addWidget(QLabel("Porta:"))
        connection_layout.addWidget(self.port_combo)
        connection_layout.addWidget(self.refresh_button)
        connection_layout.addWidget(QLabel("Baud:"))
        connection_layout.addWidget(self.baud_combo)
        connection_layout.addWidget(self.connect_button)
        connection_layout.addWidget(self.zero_button)
        connection_layout.addWidget(self.motor_connection_label, 1)
        root.addWidget(connection_box)

        camera_box = QGroupBox("Câmara e deteção facial (MediaPipe V3.1)")
        camera_layout = QHBoxLayout(camera_box)
        self.camera_source = QLineEdit(str(self.config.get("camera_source", "")))
        self.camera_source.setPlaceholderText("URL do stream ou índice, p. ex. 0")
        self.model_path = QLineEdit(
            str(self.config.get("model_path", APP_DIR / "face_landmarker.task"))
        )
        self.model_browse_button = QPushButton("Modelo…")
        self.model_browse_button.clicked.connect(self._browse_model)
        self.camera_button = QPushButton("Iniciar câmara")
        self.camera_button.clicked.connect(self._toggle_camera)
        camera_layout.addWidget(QLabel("Origem:"))
        camera_layout.addWidget(self.camera_source, 2)
        camera_layout.addWidget(QLabel("Modelo:"))
        camera_layout.addWidget(self.model_path, 2)
        camera_layout.addWidget(self.model_browse_button)
        camera_layout.addWidget(self.camera_button)
        root.addWidget(camera_box)

        content = QHBoxLayout()
        self.video_label = QLabel(
            "Pré-visualização da câmara\n"
            "O modelo face_landmarker.task será descarregado ao iniciar, se faltar."
        )
        self.video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video_label.setMinimumSize(640, 480)
        self.video_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self.video_label.setStyleSheet("background:#202020; color:#eeeeee;")
        content.addWidget(self.video_label, 3)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        self.face_status = QLabel("Rosto: —")
        self.face_status.setWordWrap(True)
        right_layout.addWidget(self.face_status)
        calibration_row = QHBoxLayout()
        self.calibration_button = QPushButton("Calibrar motores")
        self.calibration_button.setEnabled(False)
        self.calibration_button.clicked.connect(self._start_calibration)
        self.follow_button = QPushButton("Iniciar seguimento")
        self.follow_button.setEnabled(False)
        self.follow_button.clicked.connect(self._toggle_follow)
        calibration_row.addWidget(self.calibration_button)
        calibration_row.addWidget(self.follow_button)
        right_layout.addLayout(calibration_row)
        self.calibration_status = QLabel("Calibração: necessária")
        self.calibration_status.setWordWrap(True)
        right_layout.addWidget(self.calibration_status)

        step_row = QHBoxLayout()
        step_row.addWidget(QLabel("Passo manual:"))
        self.step_control = QDoubleSpinBox()
        self.step_control.setRange(0.1, 10.0)
        self.step_control.setValue(
            max(0.1, min(10.0, float(self.config.get("manual_step_deg", 2.0))))
        )
        self.step_control.setSingleStep(0.5)
        self.step_control.setSuffix("°")
        step_row.addWidget(self.step_control)
        right_layout.addLayout(step_row)

        motor_scroll = QScrollArea()
        motor_scroll.setWidgetResizable(True)
        motor_container = QWidget()
        motor_layout = QVBoxLayout(motor_container)
        self.motor_panels = {}
        for dxl_id in MOTOR_IDS:
            panel = MotorPanel(dxl_id, self.step_control)
            panel.move_requested.connect(self._manual_move)
            panel.torque_off_requested.connect(self._confirm_torque_off)
            motor_layout.addWidget(panel)
            self.motor_panels[dxl_id] = panel
        motor_layout.addStretch(1)
        motor_scroll.setWidget(motor_container)
        right_layout.addWidget(motor_scroll, 1)
        content.addWidget(right, 2)
        root.addLayout(content, 1)

        self.config_label = QLabel(f"Configuração automática: {CONFIG_PATH.name}")
        root.addWidget(self.config_label)
        self.status_label = QLabel("Pronto")
        root.addWidget(self.status_label)
        self.setCentralWidget(central)

        self.port_combo.currentTextChanged.connect(self._schedule_config_save)
        self.baud_combo.currentIndexChanged.connect(
            lambda _index: self._schedule_config_save()
        )
        self.camera_source.textEdited.connect(self._schedule_config_save)
        self.model_path.textEdited.connect(self._schedule_config_save)
        self.step_control.valueChanged.connect(
            lambda _value: self._schedule_config_save()
        )

    @Slot()
    def refresh_ports(self) -> None:
        previous = self.port_combo.currentText().strip()
        ports = []
        try:
            from serial.tools import list_ports

            ports = [port.device for port in list_ports.comports()]
        except Exception:
            pass

        self.port_combo.clear()
        for port in ports:
            self.port_combo.addItem(port)
        defaults = ("COM4",) if os.name == "nt" else ("/dev/ttyUSB0", "/dev/ttyACM0")
        for port in defaults:
            if self.port_combo.findText(port) < 0:
                self.port_combo.addItem(port)
        if previous:
            self.port_combo.setCurrentText(previous)
        elif ports:
            self.port_combo.setCurrentIndex(0)
        elif self.port_combo.count():
            self.port_combo.setCurrentIndex(0)

    def _schedule_config_save(self, *_args) -> None:
        self.config_save_timer.start()

    @Slot()
    def _save_config(self) -> None:
        self.config.update(
            camera_source=self.camera_source.text().strip(),
            model_path=self.model_path.text().strip(),
            serial_port=self.port_combo.currentText().strip(),
            baud=int(self.baud_combo.currentData()),
            manual_step_deg=float(self.step_control.value()),
        )
        try:
            self.config_store.save()
            self.config_label.setText(f"Configuração guardada automaticamente: {CONFIG_PATH.name}")
            self.config_label.setStyleSheet("")
        except Exception as exc:
            self.config_label.setText(f"Erro ao guardar configuração: {exc}")
            self.config_label.setStyleSheet("color:#b00020;")

    def _camera_is_running(self) -> bool:
        return self.camera_worker is not None and self.camera_worker.isRunning()

    def _refresh_action_buttons(self) -> None:
        face_ready = self.face_samples.latest(max_age_s=0.7) is not None
        self.calibration_button.setText(
            "Cancelar calibração" if self.calibration_active else "Calibrar motores"
        )
        self.calibration_button.setEnabled(
            self.calibration_active
            or (
                self.motor_connected
                and self._camera_is_running()
                and face_ready
                and not self.follow_active
                and not self.calibration_returning
            )
        )
        self.follow_button.setText(
            "Parar seguimento" if self.follow_active else "Iniciar seguimento"
        )
        self.follow_button.setEnabled(
            self.follow_active
            or (
                self.motor_connected
                and self._camera_is_running()
                and self.calibration_valid
                and face_ready
                and not self.calibration_active
                and not self.calibration_returning
            )
        )

    @Slot(str)
    def _on_face_metrics(self, message: str) -> None:
        self.face_status.setText(message)
        self._refresh_action_buttons()

    @Slot(int, float)
    def _manual_move(self, dxl_id: int, relative_degrees: float) -> None:
        if self.calibration_active or self.calibration_returning or self.follow_active:
            self._show_error("Pare a calibração/seguimento antes do controlo manual.")
            return
        self.move_requested.emit(dxl_id, relative_degrees)

    def _check_saved_calibration_pose(self) -> None:
        if self.calibration_active or self.follow_active or not self.motor_connected:
            return
        calibration = self.config.get("calibration")
        if not self._calibration_schema_valid(calibration):
            self.calibration_data = None
            self.calibration_valid = False
            self.calibration_status.setText("Calibração: necessária")
            self._refresh_action_buttons()
            return
        pose = calibration.get("pose_encoder_deg") if isinstance(calibration, dict) else None
        setup_matches = (
            calibration.get("camera_source") == self.camera_source.text().strip()
            and calibration.get("model_path") == self.model_path.text().strip()
            and calibration.get("serial_port") == self.port_combo.currentText().strip()
            and calibration.get("baud") == int(self.baud_combo.currentData())
        )
        if not isinstance(pose, dict) or not all(i in self.motor_states for i in MOTOR_IDS):
            self.calibration_valid = False
            self.calibration_status.setText("Calibração: necessária")
            self._refresh_action_buttons()
            return

        def angle_difference(a, b):
            return (a - b + 180.0) % 360.0 - 180.0

        matches = setup_matches and all(
            abs(angle_difference(
                float(self.motor_states[i]["encoder_deg"]),
                float(pose.get(str(i), float("inf"))),
            )) <= CALIBRATION_POSE_TOLERANCE_DEG
            for i in MOTOR_IDS
        )
        self.calibration_data = calibration
        self.calibration_valid = matches
        if matches:
            ids = calibration.get("motors", [])
            self.calibration_status.setText(
                f"Calibração válida: eixos de seguimento IDs {ids[0]} e {ids[1]}"
            )
        else:
            self.calibration_status.setText(
                "Calibração guardada, mas a pose mudou; calibre novamente."
            )
        self._refresh_action_buttons()

    @staticmethod
    def _calibration_schema_valid(calibration) -> bool:
        if not isinstance(calibration, dict):
            return False
        motors = calibration.get("motors")
        jacobian = calibration.get("jacobian")
        pose = calibration.get("pose_encoder_deg")
        if (
            not isinstance(motors, list)
            or len(motors) != 2
            or motors[0] == motors[1]
            or any(motor not in MOTOR_IDS for motor in motors)
            or not isinstance(calibration.get("camera_source"), str)
            or not isinstance(calibration.get("model_path"), str)
            or not isinstance(calibration.get("serial_port"), str)
            or not isinstance(calibration.get("baud"), int)
            or not isinstance(jacobian, list)
            or len(jacobian) != 2
            or any(not isinstance(row, list) or len(row) != 2 for row in jacobian)
            or not isinstance(pose, dict)
        ):
            return False
        try:
            values = [float(value) for row in jacobian for value in row]
            values.extend(float(pose[str(i)]) for i in MOTOR_IDS)
        except (TypeError, ValueError, KeyError):
            return False
        if not all(math.isfinite(value) for value in values):
            return False
        determinant = (
            float(jacobian[0][0]) * float(jacobian[1][1])
            - float(jacobian[0][1]) * float(jacobian[1][0])
        )
        return abs(determinant) >= 1e-8

    @Slot()
    def _start_calibration(self) -> None:
        if self.calibration_active:
            self._abort_calibration("Calibração cancelada pelo utilizador.")
            return
        if self.calibration_returning:
            self._show_error("Aguarde o robô regressar à pose inicial.")
            return
        if not self.motor_connected or not self._camera_is_running():
            self._show_error("Ligue os motores e a câmara antes de calibrar.")
            return
        if not self.face_samples.is_stable():
            self._show_error("Mantenha o rosto visível e imóvel durante a calibração.")
            return
        if not all(i in self.motor_states for i in MOTOR_IDS):
            self._show_error("Ainda não há estado atualizado dos quatro motores.")
            return

        answer = QMessageBox.warning(
            self,
            "Calibração automática",
            "A calibração irá ativar o torque dos quatro motores, testar cada um "
            f"com um movimento de {CALIBRATION_STEP_DEG:g}° e regressar à pose inicial. "
            "Apoie o braço, mantenha a pessoa imóvel e a zona livre. Continuar?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        self.calibration_base_rel = {
            i: float(self.motor_states[i]["position_deg"]) for i in MOTOR_IDS
        }
        self.calibration_pose_encoder_deg = {
            i: float(self.motor_states[i]["encoder_deg"]) for i in MOTOR_IDS
        }
        self.calibration_columns = {}
        self.calibration_index = 0
        self.calibration_active = True
        self.calibration_phase = "prepare"
        self.calibration_before = None
        self.calibration_settle_at = None
        self.calibration_deadline = time.monotonic() + 0.8
        self.calibration_valid = False
        self.calibration_status.setText("Calibração: a fixar a pose inicial…")
        self._refresh_action_buttons()

        # Hold all joints at the measured pose; then perturb only one joint at a time.
        for dxl_id in MOTOR_IDS:
            self.move_requested.emit(dxl_id, self.calibration_base_rel[dxl_id])
            self.motor_panels[dxl_id].target.setValue(self.calibration_base_rel[dxl_id])
        self.calibration_timer.start()

    def _calibration_tick(self) -> None:
        if not self.calibration_active:
            self.calibration_timer.stop()
            return
        if not self.motor_connected or not self._camera_is_running():
            self._abort_calibration("Ligação perdida durante a calibração.")
            return
        if self.face_samples.latest(max_age_s=0.8) is None:
            self._abort_calibration("Rosto perdido; calibração cancelada.")
            return

        now = time.monotonic()
        if self.calibration_phase == "prepare":
            if now < self.calibration_deadline:
                return
            baseline = self.face_samples.average(window_s=0.5, min_count=4)
            if baseline is None:
                return
            if self.calibration_index >= len(MOTOR_IDS):
                self._finish_calibration()
                return

            dxl_id = MOTOR_IDS[self.calibration_index]
            state = self.motor_states.get(dxl_id)
            if state is None:
                self._abort_calibration(f"Sem leitura do motor ID {dxl_id}.")
                return
            encoder_deg = float(state["encoder_deg"])
            signed_step = (
                CALIBRATION_STEP_DEG
                if encoder_deg + CALIBRATION_STEP_DEG <= 179.5
                else -CALIBRATION_STEP_DEG
            )
            target_rel = self.calibration_base_rel[dxl_id] + signed_step
            if abs(target_rel) > SOFT_LIMIT_DEG:
                self._abort_calibration(
                    f"ID {dxl_id}: o passo de calibração excede o limite relativo."
                )
                return
            self.calibration_before = baseline
            self.calibration_delta_deg = signed_step
            self.calibration_target_rel = target_rel
            self.calibration_deadline = now + 3.0
            self.calibration_settle_at = None
            self.calibration_phase = "out"
            self.calibration_status.setText(
                f"Calibração: a testar ID {dxl_id} "
                f"({self.calibration_index + 1}/{len(MOTOR_IDS)})…"
            )
            self.move_requested.emit(dxl_id, target_rel)
            self.motor_panels[dxl_id].target.setValue(target_rel)
            return

        dxl_id = MOTOR_IDS[self.calibration_index]
        state = self.motor_states.get(dxl_id)
        if state is None:
            self._abort_calibration(f"Sem leitura do motor ID {dxl_id}.")
            return

        if self.calibration_phase == "out":
            reached = (
                abs(float(state["position_deg"]) - self.calibration_target_rel) <= 0.8
            )
            if reached:
                if self.calibration_settle_at is None:
                    self.calibration_settle_at = now + 0.4
                    return
                if now < self.calibration_settle_at:
                    return
                after = self.face_samples.average(window_s=0.5, min_count=4)
                if after is None:
                    return
                delta_rad = math.radians(self.calibration_delta_deg)
                self.calibration_columns[dxl_id] = (
                    (after[0] - self.calibration_before[0]) / delta_rad,
                    (after[1] - self.calibration_before[1]) / delta_rad,
                )
                self.calibration_phase = "back"
                self.calibration_deadline = now + 3.0
                self.calibration_settle_at = None
                self.move_requested.emit(
                    dxl_id, self.calibration_base_rel[dxl_id]
                )
                self.motor_panels[dxl_id].target.setValue(
                    self.calibration_base_rel[dxl_id]
                )
            elif now > self.calibration_deadline:
                self._abort_calibration(f"ID {dxl_id} não chegou ao alvo de teste.")
            return

        if self.calibration_phase == "back":
            base = self.calibration_base_rel[dxl_id]
            reached = abs(float(state["position_deg"]) - base) <= 0.8
            if reached:
                if self.calibration_settle_at is None:
                    self.calibration_settle_at = now + 0.35
                    return
                if now < self.calibration_settle_at:
                    return
                after_return = self.face_samples.average(window_s=0.5, min_count=4)
                if after_return is None:
                    return
                drift = math.hypot(
                    after_return[0] - self.calibration_before[0],
                    after_return[1] - self.calibration_before[1],
                )
                if drift > 0.06:
                    self._abort_calibration(
                        "A posição do rosto mudou durante o teste. "
                        "Mantenha-o imóvel e tente novamente."
                    )
                    return
                self.calibration_index += 1
                self.calibration_phase = "prepare"
                self.calibration_deadline = now + 0.2
                self.calibration_settle_at = None
            elif now > self.calibration_deadline:
                self._abort_calibration(f"ID {dxl_id} não regressou à pose inicial.")

    @staticmethod
    def _choose_motor_pair(columns):
        best = None
        best_score = 0.0
        ids = sorted(columns)
        for index, first in enumerate(ids):
            a = columns[first]
            norm_a = math.hypot(a[0], a[1])
            if norm_a < 0.12:
                continue
            for second in ids[index + 1:]:
                b = columns[second]
                norm_b = math.hypot(b[0], b[1])
                if norm_b < 0.12:
                    continue
                determinant = a[0] * b[1] - b[0] * a[1]
                independence = abs(determinant) / (norm_a * norm_b)
                if independence < 0.25:
                    continue
                score = min(norm_a, norm_b) * independence
                if score > best_score:
                    best = (first, second)
                    best_score = score
        return best

    def _finish_calibration(self) -> None:
        self.calibration_timer.stop()
        pair = self._choose_motor_pair(self.calibration_columns)
        self.calibration_active = False
        self.calibration_phase = ""
        if pair is None:
            self._abort_calibration(
                "Não foi possível encontrar dois eixos independentes. "
                "Verifique a pose da câmara/rosto e tente novamente."
            )
            return

        first, second = pair
        a = self.calibration_columns[first]
        b = self.calibration_columns[second]
        self.calibration_data = {
            "motors": [first, second],
            "jacobian": [[a[0], b[0]], [a[1], b[1]]],
            "columns": {
                str(i): [column[0], column[1]]
                for i, column in self.calibration_columns.items()
            },
            "pose_encoder_deg": {
                str(i): self.calibration_pose_encoder_deg[i] for i in MOTOR_IDS
            },
            "camera_source": self.camera_source.text().strip(),
            "model_path": self.model_path.text().strip(),
            "serial_port": self.port_combo.currentText().strip(),
            "baud": int(self.baud_combo.currentData()),
            "step_deg": CALIBRATION_STEP_DEG,
        }
        self.config["calibration"] = self.calibration_data
        self.calibration_valid = True
        self.calibration_status.setText(
            f"Calibração concluída: eixos de seguimento IDs {first} e {second}"
        )
        self._save_config()
        self.status_label.setStyleSheet("")
        self.status_label.setText(
            "Calibração guardada automaticamente em robot_config.json."
        )
        self._refresh_action_buttons()

    def _abort_calibration(self, reason: str) -> None:
        was_active = self.calibration_active
        self.calibration_timer.stop()
        self.calibration_active = False
        self.calibration_phase = ""
        if was_active and self.motor_connected:
            self.calibration_returning = True
            for dxl_id in MOTOR_IDS:
                base = self.calibration_base_rel.get(dxl_id)
                if base is not None:
                    self.move_requested.emit(dxl_id, base)
                    self.motor_panels[dxl_id].target.setValue(base)
        self.calibration_status.setText(f"Calibração cancelada: {reason}")
        self._set_status(reason)
        self._check_saved_calibration_pose()
        self._refresh_action_buttons()

    def _calibration_pose_matches(self) -> bool:
        calibration = self.config.get("calibration")
        if not self._calibration_schema_valid(calibration):
            return False
        if (
            calibration.get("camera_source") != self.camera_source.text().strip()
            or calibration.get("model_path") != self.model_path.text().strip()
            or calibration.get("serial_port") != self.port_combo.currentText().strip()
            or calibration.get("baud") != int(self.baud_combo.currentData())
        ):
            return False
        pose = calibration.get("pose_encoder_deg")
        if not isinstance(pose, dict) or not all(i in self.motor_states for i in MOTOR_IDS):
            return False
        return all(
            abs(
                (float(self.motor_states[i]["encoder_deg"])
                 - float(pose.get(str(i), 1e9)) + 180.0) % 360.0 - 180.0
            ) <= CALIBRATION_POSE_TOLERANCE_DEG
            for i in MOTOR_IDS
        )

    @Slot()
    def _toggle_follow(self) -> None:
        if self.follow_active:
            self._stop_follow()
            return
        if self.calibration_returning:
            self._show_error("Aguarde o robô regressar à pose inicial.")
            return
        if not self.motor_connected or not self._camera_is_running():
            self._show_error("Ligue os motores e a câmara antes do seguimento.")
            return
        if not self.calibration_valid or not self._calibration_pose_matches():
            self._show_error("Calibração inválida para a pose atual; calibre novamente.")
            self.calibration_valid = False
            self._refresh_action_buttons()
            return
        face = self.face_samples.latest()
        if face is None:
            self._show_error("O rosto não está visível; o seguimento não foi iniciado.")
            return
        answer = QMessageBox.warning(
            self,
            "Seguimento automático",
            "O robô irá mover os motores calibrados para centrar o rosto. "
            "Mantenha a pessoa afastada e a zona de movimento livre. Continuar?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        calibration = self.calibration_data
        self.follow_targets = {
            i: float(self.motor_states[i]["position_deg"]) for i in MOTOR_IDS
        }
        # Enable position-hold at the current pose for every joint.
        for dxl_id in MOTOR_IDS:
            self.move_requested.emit(dxl_id, self.follow_targets[dxl_id])
        self.follow_active = True
        self.follow_timer.start()
        self.calibration_status.setText(
            f"Seguimento ativo nos IDs {calibration['motors'][0]} e "
            f"{calibration['motors'][1]}; os outros eixos mantêm a pose."
        )
        self._refresh_action_buttons()

    def _follow_tick(self) -> None:
        if not self.follow_active:
            self.follow_timer.stop()
            return
        if not self.motor_connected or not self._camera_is_running():
            self._stop_follow()
            return
        error = self.face_samples.latest(max_age_s=0.6)
        if error is None:
            self.calibration_status.setText(
                "Seguimento em pausa: rosto perdido; motores mantêm a última pose."
            )
            return

        ex = 0.0 if abs(error[0]) < FOLLOW_DEADBAND else error[0]
        ey = 0.0 if abs(error[1]) < FOLLOW_DEADBAND else error[1]
        if ex == 0.0 and ey == 0.0:
            return

        calibration = self.calibration_data
        j = calibration["jacobian"]
        determinant = j[0][0] * j[1][1] - j[0][1] * j[1][0]
        if abs(determinant) < 1e-8:
            self._stop_follow()
            self._show_error("Matriz de calibração inválida; seguimento parado.")
            return

        # dq = -gain * inverse(J) * image_error
        delta_first = -FOLLOW_GAIN * (j[1][1] * ex - j[0][1] * ey) / determinant
        delta_second = -FOLLOW_GAIN * (-j[1][0] * ex + j[0][0] * ey) / determinant
        deltas = (
            (calibration["motors"][0], math.degrees(delta_first)),
            (calibration["motors"][1], math.degrees(delta_second)),
        )
        for dxl_id, delta in deltas:
            delta = max(-FOLLOW_MAX_STEP_DEG, min(FOLLOW_MAX_STEP_DEG, delta))
            target = self.follow_targets[dxl_id] + delta
            target = max(-SOFT_LIMIT_DEG, min(SOFT_LIMIT_DEG, target))
            if abs(target - self.follow_targets[dxl_id]) < 0.03:
                continue
            self.follow_targets[dxl_id] = target
            self.motor_panels[dxl_id].target.setValue(target)
            self.move_requested.emit(dxl_id, target)

    def _stop_follow(self) -> None:
        was_active = self.follow_active
        self.follow_timer.stop()
        self.follow_active = False
        if was_active:
            self.calibration_status.setText(
                "Seguimento parado; motores mantêm a última pose."
            )
        self._refresh_action_buttons()

    @Slot()
    def _toggle_motor_connection(self) -> None:
        if self.calibration_active or self.calibration_returning or self.follow_active:
            self._show_error("Pare o seguimento/calibração antes de desligar os motores.")
            return
        if self.motor_connected:
            answer = QMessageBox.warning(
                self,
                "Desligar motores",
                "Ao desligar, será pedido torque-off aos motores. "
                "O braço pode ceder sob gravidade. Confirma?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer == QMessageBox.StandardButton.Yes:
                self.disconnect_requested.emit()
            return

        port = self.port_combo.currentText().strip()
        if not port:
            self._show_error("Selecione ou escreva a porta serial.")
            return
        self.connect_button.setEnabled(False)
        self.motor_connection_label.setText("A ligar…")
        self.connect_requested.emit(port, int(self.baud_combo.currentData()))

    @Slot(bool)
    def _on_motor_connection(self, connected: bool) -> None:
        self.motor_connected = connected
        self.connect_button.setEnabled(True)
        self.connect_button.setText(
            "Desligar motores" if connected else "Ligar motores (IDs 1–4)"
        )
        self.motor_connection_label.setText(
            "Quatro motores ligados" if connected else "Motores desligados"
        )
        if not connected:
            for panel in self.motor_panels.values():
                panel.target.setValue(0.0)
            self.calibration_valid = False
            self.calibration_returning = False
            self._stop_follow()
        else:
            self._checked_saved_pose = False
            self._check_saved_calibration_pose()
        self._refresh_action_buttons()

    @Slot(object)
    def _update_motor_states(self, states) -> None:
        self.motor_states = states
        for dxl_id, state in states.items():
            self.motor_panels[dxl_id].update_state(state)
            if self.follow_active and dxl_id in self.follow_targets:
                self.motor_panels[dxl_id].target.setValue(self.follow_targets[dxl_id])
        if self.calibration_returning and all(i in states for i in MOTOR_IDS):
            returned = all(
                abs(
                    float(states[i]["position_deg"])
                    - self.calibration_base_rel.get(i, float("inf"))
                ) <= 0.8
                for i in MOTOR_IDS
            )
            if returned:
                self.calibration_returning = False
                self.calibration_status.setText(
                    "Pose inicial recuperada; pode repetir a calibração."
                )
                self._refresh_action_buttons()
        self._check_saved_calibration_pose()

    @Slot()
    def _zero_all(self) -> None:
        if (
            not self.motor_connected
            or self.calibration_active
            or self.calibration_returning
            or self.follow_active
        ):
            self._show_error(
                "Ligue aos motores e pare a calibração/seguimento antes de definir os zeros."
            )
            return
        answer = QMessageBox.question(
            self,
            "Definir zeros",
            "Usar as posições atuais como zero dos quatro motores? "
            "Esta ação não move o robô.",
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.zero_requested.emit()
            self.config["calibration"] = None
            self.calibration_data = None
            self.calibration_valid = False
            self._schedule_config_save()
            self.calibration_status.setText("Calibração: necessária após alterar o zero")
            self.follow_button.setEnabled(False)
            for panel in self.motor_panels.values():
                panel.target.setValue(0.0)

    @Slot(int)
    def _confirm_torque_off(self, dxl_id: int) -> None:
        if self.calibration_active or self.calibration_returning or self.follow_active:
            self._show_error("Pare a calibração/seguimento antes de desligar torque.")
            return
        answer = QMessageBox.warning(
            self,
            "Desligar torque",
            f"Desligar o torque do motor {dxl_id}? O braço pode ceder sob gravidade.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.torque_off_requested.emit(dxl_id)

    @Slot()
    def _browse_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Selecionar modelo MediaPipe",
            self.model_path.text(),
            "MediaPipe task (*.task);;Todos os ficheiros (*)",
        )
        if path:
            self.model_path.setText(path)

    @Slot()
    def _toggle_camera(self) -> None:
        if self.camera_worker is not None and self.camera_worker.isRunning():
            if self.calibration_active:
                self._abort_calibration("Câmara parada durante a calibração.")
            if self.follow_active:
                self._stop_follow()
            self.camera_worker.requestInterruption()
            if not self.camera_worker.wait(5000):
                self._show_error("A câmara ainda não terminou de fechar.")
                return
            self.camera_worker = None
            self.camera_button.setText("Iniciar câmara")
            self.video_label.setText("Pré-visualização parada")
            self.face_status.setText("Rosto: —")
            self._refresh_action_buttons()
            return

        self.face_samples = FaceSamples()
        self.camera_worker = CameraWorker(
            self.camera_source.text(),
            self.model_path.text(),
            self.face_samples,
        )
        self.camera_worker.frame_ready.connect(self._show_frame)
        self.camera_worker.status_changed.connect(self._set_status)
        self.camera_worker.face_metrics.connect(self._on_face_metrics)
        self.camera_worker.finished.connect(self._camera_finished)
        self.camera_button.setText("Parar câmara")
        self.camera_worker.start()

    @Slot(QImage)
    def _show_frame(self, image: QImage) -> None:
        pixmap = QPixmap.fromImage(image)
        self.video_label.setPixmap(
            pixmap.scaled(
                self.video_label.size(),
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )

    @Slot()
    def _camera_finished(self) -> None:
        self.camera_button.setText("Iniciar câmara")
        if self.follow_active:
            self._stop_follow()
        if self.calibration_active:
            self._abort_calibration("Câmara desligada durante a calibração.")
        self._refresh_action_buttons()

    @Slot(str)
    def _set_status(self, message: str) -> None:
        self.status_label.setText(message)

    @Slot(str)
    def _show_error(self, message: str) -> None:
        self.status_label.setText(message)
        self.status_label.setStyleSheet("color:#b00020;")

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.calibration_active:
            self._abort_calibration("Fecho pedido; a regressar à pose inicial.")
            QMessageBox.information(
                self,
                "Calibração interrompida",
                "A calibração foi interrompida e foi pedido o regresso à pose inicial. "
                "Confirme que o braço parou antes de fechar a aplicação.",
            )
            event.ignore()
            return
        if self.calibration_returning:
            QMessageBox.information(
                self,
                "A aguardar regresso",
                "Aguarde os motores regressarem à pose inicial antes de fechar.",
            )
            event.ignore()
            return
        if self.follow_active:
            self._stop_follow()

        if self.motor_connected:
            answer = QMessageBox.warning(
                self,
                "Fechar aplicação",
                "Ao fechar, será pedido torque-off aos motores. "
                "O braço pode ceder sob gravidade. Confirma?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return

        self._save_config()

        if self.camera_worker is not None and self.camera_worker.isRunning():
            self.camera_worker.requestInterruption()
            if not self.camera_worker.wait(5000):
                QMessageBox.warning(
                    self,
                    "Câmara ainda ativa",
                    "A câmara ainda não terminou. Feche-a antes de sair.",
                )
                event.ignore()
                return

        self.shutdown_requested.emit()
        if not self.motor_thread.wait(5000):
            QMessageBox.warning(
                self,
                "Barramento ainda ativo",
                "A comunicação com os motores ainda não terminou. Tente fechar novamente.",
            )
            event.ignore()
            return
        event.accept()


def main() -> int:
    app = QApplication(sys.argv)
    window = RobotWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
