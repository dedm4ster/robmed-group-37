"""Qt interface for a four-motor face-centering robot prototype.

Run from this directory after installing requirements-gui.txt:
    python robot_gui.py

The application provides MediaPipe face landmarks, manual motor calibration,
manual motor control, and calibrated XYZ face-centering.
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
from itertools import combinations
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
    QGridLayout,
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
MAX_RELATIVE_LIMIT_DEG = 180.0
PROFILE_VELOCITY = 10
PROFILE_ACCELERATION = 5
PROFILE_VELOCITY_UNIT_DEG_S = 0.229 * 6.0
PROFILE_ACCELERATION_UNIT_DEG_S2 = 21.4577
CALIBRATION_MIN_DELTA_DEG = 4.0
CALIBRATION_MAX_DELTA_DEG = 15.0
CALIBRATION_MIN_FEATURE_DELTA = 0.005
FOLLOW_PERIOD_MS = 100
FOLLOW_GAIN = 0.30
FOLLOW_DEADBAND = 0.012
FOLLOW_MAX_STEP_DEG = 0.4
CALIBRATION_POSE_TOLERANCE_DEG = 3.0
TARGET_EYE_SEPARATION_FRAC = 0.20

DEFAULT_MOTOR_LIMITS = {
    dxl_id: (-SOFT_LIMIT_DEG, SOFT_LIMIT_DEG) for dxl_id in MOTOR_IDS
}
DEFAULT_MOTOR_SETTINGS = {
    dxl_id: {
        "center_offset_deg": 0.0,
        "direction": 1,
        "max_velocity_deg_s": PROFILE_VELOCITY * PROFILE_VELOCITY_UNIT_DEG_S,
        "max_acceleration_deg_s2": PROFILE_ACCELERATION
        * PROFILE_ACCELERATION_UNIT_DEG_S2,
    }
    for dxl_id in MOTOR_IDS
}


def normalize_motor_limits(configured) -> dict[int, tuple[float, float]]:
    """Load per-motor soft limits, falling back safely for invalid entries."""
    limits = dict(DEFAULT_MOTOR_LIMITS)
    if not isinstance(configured, dict):
        return limits
    for dxl_id in MOTOR_IDS:
        entry = configured.get(str(dxl_id), configured.get(dxl_id))
        if not isinstance(entry, dict):
            continue
        try:
            minimum = float(entry["min_deg"])
            maximum = float(entry["max_deg"])
        except (KeyError, TypeError, ValueError):
            continue
        if (
            math.isfinite(minimum)
            and math.isfinite(maximum)
            and -MAX_RELATIVE_LIMIT_DEG <= minimum < maximum <= MAX_RELATIVE_LIMIT_DEG
        ):
            limits[dxl_id] = (minimum, maximum)
    return limits


def serialize_motor_limits(
    limits: dict[int, tuple[float, float]]
) -> dict[str, dict[str, float]]:
    return {
        str(dxl_id): {"min_deg": minimum, "max_deg": maximum}
        for dxl_id, (minimum, maximum) in limits.items()
    }


def normalize_motor_settings(configured) -> dict[int, dict]:
    settings = {dxl_id: dict(value) for dxl_id, value in DEFAULT_MOTOR_SETTINGS.items()}
    if not isinstance(configured, dict):
        return settings
    for dxl_id in MOTOR_IDS:
        entry = configured.get(str(dxl_id), configured.get(dxl_id))
        if not isinstance(entry, dict):
            continue
        try:
            offset = float(entry.get("center_offset_deg", 0.0))
            raw_direction = entry.get("direction", 1)
            if isinstance(raw_direction, bool) or raw_direction not in (-1, 1):
                continue
            direction = int(raw_direction)
            velocity = float(entry.get(
                "max_velocity_deg_s",
                DEFAULT_MOTOR_SETTINGS[dxl_id]["max_velocity_deg_s"],
            ))
            acceleration = float(entry.get(
                "max_acceleration_deg_s2",
                DEFAULT_MOTOR_SETTINGS[dxl_id]["max_acceleration_deg_s2"],
            ))
        except (TypeError, ValueError):
            continue
        if (
            math.isfinite(offset)
            and abs(offset) <= MAX_RELATIVE_LIMIT_DEG
            and direction in (-1, 1)
            and math.isfinite(velocity)
            and PROFILE_VELOCITY_UNIT_DEG_S <= velocity <= 180.0
            and math.isfinite(acceleration)
            and PROFILE_ACCELERATION_UNIT_DEG_S2 <= acceleration <= 1000.0
        ):
            settings[dxl_id] = {
                "center_offset_deg": offset,
                "direction": direction,
                "max_velocity_deg_s": velocity,
                "max_acceleration_deg_s2": acceleration,
            }
    return settings


def serialize_motor_settings(settings: dict[int, dict]) -> dict[str, dict]:
    return {
        str(dxl_id): dict(value)
        for dxl_id, value in settings.items()
    }


DEFAULT_CONFIG = {
    "version": 1,
    "camera_source": "http://10.251.0.193:81/stream",
    "model_path": str(APP_DIR / "face_landmarker.task"),
    "serial_port": "COM4" if os.name == "nt" else "/dev/ttyUSB0",
    "baud": 1_000_000,
    "manual_step_deg": 2.0,
    "motor_limits": serialize_motor_limits(DEFAULT_MOTOR_LIMITS),
    "motor_settings": serialize_motor_settings(DEFAULT_MOTOR_SETTINGS),
    "calibration": None,
    "manual_calibration": {
        "columns": {},
        "pose_encoder_deg": None,
        "setup": None,
        "motor_directions": {str(i): 1 for i in MOTOR_IDS},
    },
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

    def add(self, error_x: float, error_y: float, error_z: float) -> None:
        with self._lock:
            self._samples.append((time.monotonic(), error_x, error_y, error_z))

    def average(self, window_s: float = 0.5, min_count: int = 4):
        now = time.monotonic()
        with self._lock:
            recent = [s for s in self._samples if now - s[0] <= window_s]
        if len(recent) < min_count:
            return None
        return (
            statistics.mean(s[1] for s in recent),
            statistics.mean(s[2] for s in recent),
            statistics.mean(s[3] for s in recent),
        )

    def latest(self, max_age_s: float = 0.5):
        now = time.monotonic()
        with self._lock:
            if not self._samples or now - self._samples[-1][0] > max_age_s:
                return None
            sample = self._samples[-1]
        return sample[1], sample[2], sample[3]

    def is_stable(self, window_s: float = 1.0, max_range: float = 0.04) -> bool:
        now = time.monotonic()
        with self._lock:
            recent = [s for s in self._samples if now - s[0] <= window_s]
        if len(recent) < 8:
            return False
        range_x = max(s[1] for s in recent) - min(s[1] for s in recent)
        range_y = max(s[2] for s in recent) - min(s[2] for s in recent)
        range_z = max(s[3] for s in recent) - min(s[3] for s in recent)
        return (
            range_x <= max_range
            and range_y <= max_range
            and range_z <= max_range
        )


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
                    eye_separation = math.hypot(
                        points["right_eye"][0] - points["left_eye"][0],
                        points["right_eye"][1] - points["left_eye"][1],
                    )
                    eye_separation_frac = eye_separation / width
                    error_z = eye_separation_frac - TARGET_EYE_SEPARATION_FRAC
                    self.face_samples.add(
                        error_x / width,
                        error_y / height,
                        error_z,
                    )
                    cv2.putText(
                        frame,
                        f"XY: {error_x:+.0f}px, {error_y:+.0f}px  "
                        f"Z: olhos {eye_separation_frac:.3f} (alvo "
                        f"{TARGET_EYE_SEPARATION_FRAC:.2f})",
                        (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    self.face_metrics.emit(
                        f"Olhos: Δx={error_x:+.0f}px, Δy={error_y:+.0f}px  |  "
                        f"Z: separação={eye_separation:.0f}px "
                        f"(alvo {TARGET_EYE_SEPARATION_FRAC * width:.0f}px)"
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

    def __init__(self, motor_limits=None, motor_settings=None):
        super().__init__()
        self.bus = None
        self.ids = MOTOR_IDS
        self.motor_limits = normalize_motor_limits(
            serialize_motor_limits(motor_limits or DEFAULT_MOTOR_LIMITS)
        )
        self.motor_settings = normalize_motor_settings(
            serialize_motor_settings(motor_settings or DEFAULT_MOTOR_SETTINGS)
        )
        self.models: dict[int, int] = {}
        self.zero_positions: dict[int, float] = {}
        self.latest_positions: dict[int, float] = {}
        self.timer = None
        self.poll_count = 0
        self.status_cache: dict[int, tuple[bool | None, int | None]] = {}
        self.prepared: set[int] = set()

    @Slot(object)
    def set_motor_limits(self, motor_limits) -> None:
        self.motor_limits = normalize_motor_limits(motor_limits)

    @Slot(object)
    def set_motor_settings(self, motor_settings) -> None:
        updated = normalize_motor_settings(motor_settings)
        for dxl_id in self.ids:
            if (
                updated[dxl_id]["max_velocity_deg_s"]
                != self.motor_settings[dxl_id]["max_velocity_deg_s"]
                or updated[dxl_id]["max_acceleration_deg_s2"]
                != self.motor_settings[dxl_id]["max_acceleration_deg_s2"]
            ):
                self.prepared.discard(dxl_id)
        self.motor_settings = updated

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
                "position_deg": self.motor_settings[dxl_id]["direction"] * (
                    math.degrees(q - self.zero_positions.get(dxl_id, q))
                    - self.motor_settings[dxl_id]["center_offset_deg"]
                ),
                "encoder_deg": math.degrees(q),
                "velocity_deg_s": (
                    self.motor_settings[dxl_id]["direction"]
                    * math.degrees(velocity)
                ),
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
        minimum, maximum = self.motor_limits[dxl_id]
        if (
            not math.isfinite(relative_degrees)
            or not minimum <= relative_degrees <= maximum
        ):
            self.error_occurred.emit(
                f"ID {dxl_id}: alvo fora dos limites configurados "
                f"({minimum:+.1f}° a {maximum:+.1f}° relativo ao zero)."
            )
            return

        from dxl_bus import ADDR, MODE

        settings = self.motor_settings[dxl_id]
        physical_degrees = (
            settings["center_offset_deg"]
            + settings["direction"] * relative_degrees
        )
        target = self.zero_positions[dxl_id] + math.radians(physical_degrees)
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
                profile_velocity = round(
                    settings["max_velocity_deg_s"] / PROFILE_VELOCITY_UNIT_DEG_S
                )
                profile_acceleration = round(
                    settings["max_acceleration_deg_s2"]
                    / PROFILE_ACCELERATION_UNIT_DEG_S2
                )
                self.bus.write(
                    dxl_id, ADDR["PROFILE_VEL"], 4,
                    max(1, min(32767, profile_velocity)),
                )
                self.bus.write(
                    dxl_id, ADDR["PROFILE_ACC"], 4,
                    max(1, min(32767, profile_acceleration)),
                )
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
    limits_changed = Signal(int, float, float)
    settings_changed = Signal(int, float, int, float, float)

    def __init__(
        self,
        dxl_id: int,
        step_control: QDoubleSpinBox,
        limits: tuple[float, float] = (-SOFT_LIMIT_DEG, SOFT_LIMIT_DEG),
        settings: dict | None = None,
        parent=None,
    ):
        super().__init__(f"Motor ID {dxl_id}", parent)
        self.dxl_id = dxl_id
        self.step_control = step_control
        self._updating_limits = False
        self._updating_settings = False
        self.target = QDoubleSpinBox()
        self.target.setRange(*limits)
        self.target.setDecimals(1)
        self.target.setSingleStep(1.0)
        self.target.setSuffix("°")
        self.minimum_limit = QDoubleSpinBox()
        self.maximum_limit = QDoubleSpinBox()
        for control in (self.minimum_limit, self.maximum_limit):
            control.setRange(-MAX_RELATIVE_LIMIT_DEG, MAX_RELATIVE_LIMIT_DEG)
            control.setDecimals(1)
            control.setSingleStep(1.0)
            control.setSuffix("°")
        self.set_limits(*limits)
        self.minimum_limit.editingFinished.connect(self._publish_limits)
        self.maximum_limit.editingFinished.connect(self._publish_limits)
        settings = settings or DEFAULT_MOTOR_SETTINGS[dxl_id]
        self.center_offset = QDoubleSpinBox()
        self.center_offset.setRange(-MAX_RELATIVE_LIMIT_DEG, MAX_RELATIVE_LIMIT_DEG)
        self.center_offset.setDecimals(1)
        self.center_offset.setSingleStep(1.0)
        self.center_offset.setSuffix("°")
        self.center_offset.setToolTip(
            "Deslocamento do centro lógico face ao zero lido quando os motores ligam."
        )
        self.direction_combo = QComboBox()
        self.direction_combo.addItem("Normal", 1)
        self.direction_combo.addItem("Invertida", -1)
        self.direction_combo.setToolTip(
            "Inverte o sentido lógico do motor; altera o sinal da calibração visual."
        )
        self.max_velocity = QDoubleSpinBox()
        self.max_velocity.setRange(PROFILE_VELOCITY_UNIT_DEG_S, 180.0)
        self.max_velocity.setDecimals(2)
        self.max_velocity.setSingleStep(1.0)
        self.max_velocity.setSuffix("°/s")
        self.max_velocity.setToolTip(
            "Velocidade máxima configurada no perfil de movimento do Dynamixel."
        )
        self.max_acceleration = QDoubleSpinBox()
        self.max_acceleration.setRange(
            PROFILE_ACCELERATION_UNIT_DEG_S2, 1000.0
        )
        self.max_acceleration.setDecimals(1)
        self.max_acceleration.setSingleStep(5.0)
        self.max_acceleration.setSuffix("°/s²")
        self.max_acceleration.setToolTip(
            "Aceleração máxima configurada no perfil de movimento do Dynamixel."
        )
        self.set_settings(settings)
        for control in (self.center_offset, self.max_velocity, self.max_acceleration):
            control.editingFinished.connect(self._publish_settings)
        self.direction_combo.currentIndexChanged.connect(self._publish_settings)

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

        limits_row = QHBoxLayout()
        limits_row.addWidget(QLabel("Swing — mín.:"))
        limits_row.addWidget(self.minimum_limit)
        limits_row.addWidget(QLabel("máx.:"))
        limits_row.addWidget(self.maximum_limit)
        layout.addLayout(limits_row)

        settings_row = QHBoxLayout()
        settings_row.addWidget(QLabel("Centro/offset:"))
        settings_row.addWidget(self.center_offset)
        settings_row.addWidget(QLabel("Direção:"))
        settings_row.addWidget(self.direction_combo)
        layout.addLayout(settings_row)

        speed_row = QHBoxLayout()
        speed_row.addWidget(QLabel("Velocidade máx.:"))
        speed_row.addWidget(self.max_velocity)
        speed_row.addWidget(QLabel("Aceleração máx.:"))
        speed_row.addWidget(self.max_acceleration)
        layout.addLayout(speed_row)

        jog_row = QHBoxLayout()
        jog_row.addWidget(move_minus)
        jog_row.addWidget(move_plus)
        jog_row.addWidget(torque_off)
        layout.addLayout(jog_row)

    def _jog(self, direction: int) -> None:
        target = self.target.value() + direction * self.step_control.value()
        target = max(self.minimum_limit.value(), min(self.maximum_limit.value(), target))
        self.target.setValue(target)
        self.move_requested.emit(self.dxl_id, target)

    def set_limits(self, minimum: float, maximum: float) -> None:
        self._updating_limits = True
        try:
            self.minimum_limit.setValue(minimum)
            self.maximum_limit.setValue(maximum)
            self.target.setRange(minimum, maximum)
        finally:
            self._updating_limits = False

    def set_limits_enabled(self, enabled: bool) -> None:
        self.minimum_limit.setEnabled(enabled)
        self.maximum_limit.setEnabled(enabled)
        self.center_offset.setEnabled(enabled)
        self.direction_combo.setEnabled(enabled)
        self.max_velocity.setEnabled(enabled)
        self.max_acceleration.setEnabled(enabled)

    def set_settings(self, settings: dict) -> None:
        self._updating_settings = True
        try:
            self.center_offset.setValue(settings["center_offset_deg"])
            self.direction_combo.setCurrentIndex(
                self.direction_combo.findData(settings["direction"])
            )
            self.max_velocity.setValue(settings["max_velocity_deg_s"])
            self.max_acceleration.setValue(settings["max_acceleration_deg_s2"])
        finally:
            self._updating_settings = False

    def _publish_settings(self, *_args) -> None:
        if self._updating_settings:
            return
        self.settings_changed.emit(
            self.dxl_id,
            self.center_offset.value(),
            int(self.direction_combo.currentData()),
            self.max_velocity.value(),
            self.max_acceleration.value(),
        )

    def _publish_limits(self) -> None:
        if self._updating_limits:
            return
        self.limits_changed.emit(
            self.dxl_id,
            self.minimum_limit.value(),
            self.maximum_limit.value(),
        )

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
    motor_limits_changed = Signal(object)
    motor_settings_changed = Signal(object)
    zero_requested = Signal()
    torque_off_requested = Signal(int)
    shutdown_requested = Signal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("RobMed — Seguimento facial")
        self.resize(1400, 900)
        self.config_store = ConfigStore()
        self.config = self.config_store.data
        self.motor_limits = normalize_motor_limits(self.config.get("motor_limits"))
        self.config["motor_limits"] = serialize_motor_limits(self.motor_limits)
        self.motor_settings = normalize_motor_settings(self.config.get("motor_settings"))
        self.config["motor_settings"] = serialize_motor_settings(self.motor_settings)
        self.camera_worker = None
        self.motor_connected = False
        self.motor_states = {}
        self.face_samples = FaceSamples()
        self.calibration_valid = False
        self.calibration_data = self.config.get("calibration")
        manual_cal = self.config.get("manual_calibration") or {}
        self.calibration_columns = {
            int(key): tuple(float(v) for v in column)
            for key, column in manual_cal.get("columns", {}).items()
            if int(key) in MOTOR_IDS and len(column) == 3
        }
        self.manual_calibration_pose_encoder_deg = manual_cal.get("pose_encoder_deg")
        self.manual_calibration_setup = manual_cal.get("setup")
        raw_calibration_directions = manual_cal.get(
            "motor_directions", {str(i): 1 for i in MOTOR_IDS}
        )
        self.manual_calibration_motor_directions = (
            raw_calibration_directions
            if isinstance(raw_calibration_directions, dict)
            else {}
        )
        if not self._calibration_directions_match(
            self.manual_calibration_motor_directions
        ):
            self.calibration_columns = {}
            self.calibration_data = None
            self.config["calibration"] = None
            self.manual_calibration_pose_encoder_deg = None
            self.manual_calibration_setup = None
            self.manual_calibration_motor_directions = self._current_motor_directions()
            self.config["manual_calibration"] = {
                "columns": {},
                "pose_encoder_deg": None,
                "setup": None,
                "motor_directions": self.manual_calibration_motor_directions,
            }
        self.manual_calibration_start = None
        self.follow_active = False
        self.follow_targets = {}
        self.calibration_coefficient_controls = {}
        self.calibration_row_status = {}

        self.config_save_timer = QTimer(self)
        self.config_save_timer.setSingleShot(True)
        self.config_save_timer.setInterval(500)
        self.config_save_timer.timeout.connect(self._save_config)
        self.follow_timer = QTimer(self)
        self.follow_timer.setInterval(FOLLOW_PERIOD_MS)
        self.follow_timer.timeout.connect(self._follow_tick)

        self.motor_thread = QThread(self)
        self.motor_worker = MotorWorker(self.motor_limits, self.motor_settings)
        self.motor_worker.moveToThread(self.motor_thread)
        self.connect_requested.connect(self.motor_worker.connect_bus)
        self.disconnect_requested.connect(self.motor_worker.disconnect_bus)
        self.move_requested.connect(self.motor_worker.move_motor)
        self.motor_limits_changed.connect(self.motor_worker.set_motor_limits)
        self.motor_settings_changed.connect(self.motor_worker.set_motor_settings)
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
        calibration_box = QGroupBox("Calibração manual X/Y/Z")
        calibration_layout = QVBoxLayout(calibration_box)
        instructions = QLabel(
            "X/Y usam o ponto médio dos olhos; Z usa a separação aparente entre eles. "
            "Escolhe um motor, regista a pose, move-o manualmente 4–15° e regista "
            "o efeito. Repete para os quatro; regressa à pose de referência entre medições. "
            "Os coeficientes X/Y/Z são calculados automaticamente e apresentados "
            "apenas para consulta. "
            "A configuração mecânica de cada motor está nos respetivos painéis."
        )
        instructions.setWordWrap(True)
        calibration_layout.addWidget(instructions)
        calibration_row = QHBoxLayout()
        self.calibration_motor_combo = QComboBox()
        for dxl_id in MOTOR_IDS:
            self.calibration_motor_combo.addItem(f"Motor ID {dxl_id}", dxl_id)
        self.calibration_button = QPushButton("Registar antes")
        self.calibration_button.setEnabled(False)
        self.calibration_button.clicked.connect(self._capture_calibration_before)
        self.calibration_result_button = QPushButton("Registar efeito")
        self.calibration_result_button.setEnabled(False)
        self.calibration_result_button.clicked.connect(self._capture_calibration_after)
        self.follow_button = QPushButton("Iniciar seguimento")
        self.follow_button.setEnabled(False)
        self.follow_button.clicked.connect(self._toggle_follow)
        calibration_row.addWidget(self.calibration_motor_combo)
        calibration_row.addWidget(self.calibration_button)
        calibration_row.addWidget(self.calibration_result_button)
        calibration_row.addWidget(self.follow_button)
        calibration_layout.addLayout(calibration_row)

        coefficients = QGridLayout()
        for column, heading in enumerate(
            ("Motor", "X (%/°)", "Y (%/°)", "Z (%/°)", "Estado")
        ):
            coefficients.addWidget(QLabel(heading), 0, column)
        for row, dxl_id in enumerate(MOTOR_IDS, start=1):
            coefficients.addWidget(QLabel(f"ID {dxl_id}"), row, 0)
            self.calibration_coefficient_controls[dxl_id] = []
            for axis in range(3):
                control = QDoubleSpinBox()
                control.setRange(-1_000_000.0, 1_000_000.0)
                control.setDecimals(4)
                control.setSingleStep(0.01)
                control.setSuffix("%/°")
                control.setToolTip(
                    "Efeito estimado neste eixo da imagem por grau de rotação do motor."
                )
                control.setEnabled(False)
                coefficients.addWidget(control, row, axis + 1)
                self.calibration_coefficient_controls[dxl_id].append(control)
            status = QLabel("Por configurar")
            self.calibration_row_status[dxl_id] = status
            coefficients.addWidget(status, row, 4)
        calibration_layout.addLayout(coefficients)

        self.calibration_status = QLabel("Calibração: necessária")
        self.calibration_status.setWordWrap(True)
        calibration_layout.addWidget(self.calibration_status)
        right_layout.addWidget(calibration_box)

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
            panel = MotorPanel(
                dxl_id,
                self.step_control,
                self.motor_limits[dxl_id],
                self.motor_settings[dxl_id],
            )
            panel.move_requested.connect(self._manual_move)
            panel.limits_changed.connect(self._update_motor_limits)
            panel.settings_changed.connect(self._update_motor_settings)
            panel.torque_off_requested.connect(self._confirm_torque_off)
            motor_layout.addWidget(panel)
            self.motor_panels[dxl_id] = panel
        motor_layout.addStretch(1)
        motor_scroll.setWidget(motor_container)
        right_layout.addWidget(motor_scroll, 1)
        content.addWidget(right, 2)
        root.addLayout(content, 1)

        config_row = QHBoxLayout()
        self.config_label = QLabel(f"Configuração local: {CONFIG_PATH}")
        self.config_label.setWordWrap(True)
        self.export_config_button = QPushButton("Exportar configuração…")
        self.export_config_button.clicked.connect(self._export_config)
        self.import_config_button = QPushButton("Importar configuração…")
        self.import_config_button.clicked.connect(self._import_config)
        config_row.addWidget(self.config_label, 1)
        config_row.addWidget(self.export_config_button)
        config_row.addWidget(self.import_config_button)
        root.addLayout(config_row)
        self.status_label = QLabel("Pronto")
        root.addWidget(self.status_label)
        self.setCentralWidget(central)

        self.port_combo.currentTextChanged.connect(self._schedule_config_save)
        self.baud_combo.currentIndexChanged.connect(
            lambda _index: self._schedule_config_save()
        )
        self.camera_source.textChanged.connect(self._schedule_config_save)
        self.model_path.textChanged.connect(self._schedule_config_save)
        self.step_control.valueChanged.connect(
            lambda _value: self._schedule_config_save()
        )
        self._update_calibration_values()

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
    def _save_config(self) -> bool:
        self.config.update(
            camera_source=self.camera_source.text().strip(),
            model_path=self.model_path.text().strip(),
            serial_port=self.port_combo.currentText().strip(),
            baud=int(self.baud_combo.currentData()),
            manual_step_deg=float(self.step_control.value()),
            motor_limits=serialize_motor_limits(self.motor_limits),
            motor_settings=serialize_motor_settings(self.motor_settings),
        )
        try:
            self.config_store.save()
            self.config_label.setText(f"Configuração local: {CONFIG_PATH}")
            self.config_label.setStyleSheet("")
            return True
        except Exception as exc:
            self.config_label.setText(f"Erro ao guardar configuração: {exc}")
            self.config_label.setStyleSheet("color:#b00020;")
            return False

    @staticmethod
    def _validate_imported_config(loaded) -> dict:
        if not isinstance(loaded, dict) or loaded.get("version") != 1:
            raise ValueError("O ficheiro não é uma configuração RobMed versão 1.")

        config = dict(DEFAULT_CONFIG)
        config.update(loaded)
        for key in ("camera_source", "model_path", "serial_port"):
            if not isinstance(config.get(key), str):
                raise ValueError(f"O campo «{key}» tem de ser texto.")

        baud = config.get("baud")
        if isinstance(baud, bool) or baud not in (57600, 115200, 1_000_000):
            raise ValueError("O baud rate não é suportado.")
        config["baud"] = int(baud)

        try:
            manual_step = float(config.get("manual_step_deg"))
        except (TypeError, ValueError):
            raise ValueError("O passo manual tem de ser um número.") from None
        if not math.isfinite(manual_step) or not 0.1 <= manual_step <= 10.0:
            raise ValueError("O passo manual tem de estar entre 0,1° e 10°.")
        config["manual_step_deg"] = manual_step

        raw_limits = config.get("motor_limits")
        if not isinstance(raw_limits, dict):
            raise ValueError("A configuração de limites dos motores é inválida.")
        clean_limits = {}
        for key, entry in raw_limits.items():
            try:
                dxl_id = int(key)
            except (TypeError, ValueError):
                raise ValueError(f"ID de motor inválido nos limites: {key}.") from None
            if dxl_id not in MOTOR_IDS or not isinstance(entry, dict):
                raise ValueError(f"Limites inválidos para o motor {key}.")
            try:
                minimum = float(entry["min_deg"])
                maximum = float(entry["max_deg"])
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"Limites incompletos para o motor {key}.") from None
            if (
                not math.isfinite(minimum)
                or not math.isfinite(maximum)
                or not -MAX_RELATIVE_LIMIT_DEG <= minimum < maximum <= MAX_RELATIVE_LIMIT_DEG
            ):
                raise ValueError(f"Intervalo de limites inválido para o motor {key}.")
            clean_limits[str(dxl_id)] = {
                "min_deg": minimum,
                "max_deg": maximum,
            }
        config["motor_limits"] = serialize_motor_limits(
            normalize_motor_limits(clean_limits)
        )

        raw_settings = config.get("motor_settings")
        if not isinstance(raw_settings, dict):
            raise ValueError("A configuração dos motores é inválida.")
        clean_settings = {}
        for key, entry in raw_settings.items():
            try:
                dxl_id = int(key)
            except (TypeError, ValueError):
                raise ValueError(f"ID de motor inválido nas definições: {key}.") from None
            if dxl_id not in MOTOR_IDS or not isinstance(entry, dict):
                raise ValueError(f"Definições inválidas para o motor {key}.")
            defaults = DEFAULT_MOTOR_SETTINGS[dxl_id]
            try:
                offset = float(entry.get("center_offset_deg", defaults["center_offset_deg"]))
                direction = entry.get("direction", defaults["direction"])
                velocity = float(entry.get(
                    "max_velocity_deg_s", defaults["max_velocity_deg_s"]
                ))
                acceleration = float(entry.get(
                    "max_acceleration_deg_s2",
                    defaults["max_acceleration_deg_s2"],
                ))
            except (TypeError, ValueError):
                raise ValueError(f"Definições inválidas para o motor {key}.") from None
            if (
                isinstance(direction, bool)
                or direction not in (-1, 1)
                or not math.isfinite(offset)
                or abs(offset) > MAX_RELATIVE_LIMIT_DEG
                or not math.isfinite(velocity)
                or not PROFILE_VELOCITY_UNIT_DEG_S <= velocity <= 180.0
                or not math.isfinite(acceleration)
                or not PROFILE_ACCELERATION_UNIT_DEG_S2 <= acceleration <= 1000.0
            ):
                raise ValueError(f"Definições fora dos limites para o motor {key}.")
            clean_settings[str(dxl_id)] = {
                "center_offset_deg": offset,
                "direction": int(direction),
                "max_velocity_deg_s": velocity,
                "max_acceleration_deg_s2": acceleration,
            }
        normalized_settings = normalize_motor_settings(clean_settings)
        config["motor_settings"] = serialize_motor_settings(normalized_settings)
        imported_directions = {
            str(dxl_id): normalized_settings[dxl_id]["direction"]
            for dxl_id in MOTOR_IDS
        }

        manual = config.get("manual_calibration")
        if not isinstance(manual, dict):
            raise ValueError("Os dados de calibração manual são inválidos.")
        raw_columns = manual.get("columns", {})
        if not isinstance(raw_columns, dict):
            raise ValueError("As colunas de calibração têm um formato inválido.")
        columns = {}
        for key, values in raw_columns.items():
            try:
                dxl_id = int(key)
                vector = tuple(float(value) for value in values)
            except (TypeError, ValueError):
                raise ValueError(f"Coluna de calibração inválida para o motor {key}.") from None
            if (
                dxl_id not in MOTOR_IDS
                or len(vector) != 3
                or not all(math.isfinite(value) for value in vector)
            ):
                raise ValueError(f"Coluna de calibração inválida para o motor {key}.")
            columns[str(dxl_id)] = list(vector)

        pose = manual.get("pose_encoder_deg")
        if pose is not None:
            if not isinstance(pose, dict):
                raise ValueError("A pose de calibração tem um formato inválido.")
            try:
                pose = {
                    str(dxl_id): float(pose[str(dxl_id)])
                    for dxl_id in MOTOR_IDS
                }
            except (KeyError, TypeError, ValueError):
                raise ValueError("Faltam posições na pose de calibração.") from None
            if not all(math.isfinite(value) for value in pose.values()):
                raise ValueError("A pose de calibração contém valores inválidos.")

        raw_directions = manual.get(
            "motor_directions", {str(dxl_id): 1 for dxl_id in MOTOR_IDS}
        )
        if not isinstance(raw_directions, dict):
            raise ValueError("As direções associadas à calibração são inválidas.")
        calibration_directions = {}
        for dxl_id in MOTOR_IDS:
            direction = raw_directions.get(
                str(dxl_id), raw_directions.get(dxl_id)
            )
            if isinstance(direction, bool) or direction not in (-1, 1):
                raise ValueError("Falta a direção calibrada de um motor.")
            calibration_directions[str(dxl_id)] = int(direction)

        setup = manual.get("setup")
        if setup is not None:
            if (
                not isinstance(setup, dict)
                or any(not isinstance(setup.get(key), str)
                       for key in ("camera_source", "model_path", "serial_port"))
                or isinstance(setup.get("baud"), bool)
                or setup.get("baud") not in (57600, 115200, 1_000_000)
            ):
                raise ValueError("A configuração associada à calibração é inválida.")

        config["manual_calibration"] = {
            "columns": columns,
            "pose_encoder_deg": pose,
            "setup": setup,
            "motor_directions": calibration_directions,
        }

        calibration = config.get("calibration")
        if calibration is not None:
            try:
                valid_calibration = RobotWindow._calibration_schema_valid(calibration)
            except (KeyError, TypeError, ValueError):
                valid_calibration = False
            if not valid_calibration:
                raise ValueError("Os dados de calibração XYZ são inválidos.")
            raw_directions = calibration.get(
                "motor_directions", {str(dxl_id): 1 for dxl_id in MOTOR_IDS}
            )
            if not isinstance(raw_directions, dict):
                raise ValueError("As direções da calibração XYZ são inválidas.")
            try:
                matches_directions = all(
                    raw_directions.get(
                        str(dxl_id), raw_directions.get(dxl_id)
                    )
                    == imported_directions[str(dxl_id)]
                    for dxl_id in MOTOR_IDS
                )
            except (TypeError, ValueError):
                matches_directions = False
            if not matches_directions:
                config["calibration"] = None

        if calibration_directions != imported_directions:
            config["manual_calibration"] = {
                "columns": {},
                "pose_encoder_deg": None,
                "setup": None,
                "motor_directions": imported_directions,
            }
            config["calibration"] = None
        return config

    @Slot()
    def _export_config(self) -> None:
        self.config_save_timer.stop()
        if not self._save_config():
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Exportar configuração",
            str(APP_DIR / "robot_config.json"),
            "Configuração RobMed (*.json)",
        )
        if not path:
            return
        try:
            exported = ConfigStore(Path(path))
            exported.data = dict(self.config)
            exported.save()
        except Exception as exc:
            QMessageBox.critical(
                self, "Falha na exportação", f"Não foi possível exportar: {exc}"
            )
            return
        QMessageBox.information(
            self, "Exportação concluída", f"Configuração exportada para:\n{path}"
        )

    @Slot()
    def _import_config(self) -> None:
        if (
            self.motor_connected
            or self._camera_is_running()
            or self.follow_active
            or self.manual_calibration_start is not None
        ):
            QMessageBox.warning(
                self,
                "Importação indisponível",
                "Desliga os motores e a câmara e para qualquer captura antes de "
                "importar uma configuração.",
            )
            return
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Importar configuração",
            str(APP_DIR),
            "Configuração RobMed (*.json);;Todos os ficheiros (*)",
        )
        if not path:
            return

        try:
            loaded = json.loads(Path(path).read_text(encoding="utf-8"))
            imported = self._validate_imported_config(loaded)
            local_store = ConfigStore(CONFIG_PATH)
            local_store.data = dict(imported)
            local_store.save()
        except Exception as exc:
            QMessageBox.critical(
                self, "Falha na importação", f"Configuração não importada:\n{exc}"
            )
            return

        self.config.clear()
        self.config.update(imported)
        self.motor_limits = normalize_motor_limits(imported["motor_limits"])
        self.motor_settings = normalize_motor_settings(imported["motor_settings"])
        self.camera_source.setText(imported["camera_source"])
        self.model_path.setText(imported["model_path"])
        self.port_combo.setCurrentText(imported["serial_port"])
        baud_index = self.baud_combo.findData(imported["baud"])
        if baud_index >= 0:
            self.baud_combo.setCurrentIndex(baud_index)
        self.step_control.setValue(imported["manual_step_deg"])
        for dxl_id, panel in self.motor_panels.items():
            panel.set_limits(*self.motor_limits[dxl_id])
            panel.set_settings(self.motor_settings[dxl_id])
        self.motor_limits_changed.emit(serialize_motor_limits(self.motor_limits))
        self.motor_settings_changed.emit(
            serialize_motor_settings(self.motor_settings)
        )

        manual = imported["manual_calibration"]
        self.calibration_columns = {
            int(key): tuple(values)
            for key, values in manual["columns"].items()
        }
        self.manual_calibration_pose_encoder_deg = manual["pose_encoder_deg"]
        self.manual_calibration_setup = manual["setup"]
        self.manual_calibration_motor_directions = manual["motor_directions"]
        self.manual_calibration_start = None
        self.calibration_data = imported["calibration"]
        self.calibration_valid = False
        self._update_calibration_values()
        self.calibration_status.setText(
            "Configuração importada. Ligue os motores para validar a calibração "
            "e a pose de referência."
        )
        self.config_save_timer.stop()
        self.config_label.setText(f"Configuração local: {CONFIG_PATH}")
        self.config_label.setStyleSheet("")
        self._refresh_action_buttons()
        QMessageBox.information(
            self,
            "Importação concluída",
            f"Configuração importada e guardada em:\n{CONFIG_PATH}",
        )

    def _camera_is_running(self) -> bool:
        return self.camera_worker is not None and self.camera_worker.isRunning()

    def _current_setup(self) -> dict:
        return {
            "camera_source": self.camera_source.text().strip(),
            "model_path": self.model_path.text().strip(),
            "serial_port": self.port_combo.currentText().strip(),
            "baud": int(self.baud_combo.currentData()),
        }

    def _current_motor_directions(self) -> dict[str, int]:
        return {
            str(dxl_id): self.motor_settings[dxl_id]["direction"]
            for dxl_id in MOTOR_IDS
        }

    def _calibration_directions_match(self, directions) -> bool:
        if not isinstance(directions, dict):
            return False
        for dxl_id in MOTOR_IDS:
            direction = directions.get(str(dxl_id), directions.get(dxl_id))
            if (
                isinstance(direction, bool)
                or direction not in (-1, 1)
                or direction != self.motor_settings[dxl_id]["direction"]
            ):
                return False
        return True

    def _update_calibration_values(self) -> None:
        degrees_to_radians = math.pi / 180.0
        for dxl_id in MOTOR_IDS:
            configured = dxl_id in self.calibration_columns
            values = self.calibration_columns.get(dxl_id, (0.0, 0.0, 0.0))
            for control, value in zip(
                self.calibration_coefficient_controls[dxl_id], values
            ):
                control.setValue(value * degrees_to_radians * 100.0)
            self.calibration_row_status[dxl_id].setText(
                "Configurado" if configured else "Por configurar"
            )

    def _persist_manual_calibration(self) -> None:
        self.config["manual_calibration"] = {
            "columns": {str(i): list(col) for i, col in self.calibration_columns.items()},
            "pose_encoder_deg": self.manual_calibration_pose_encoder_deg,
            "setup": self.manual_calibration_setup,
            "motor_directions": self.manual_calibration_motor_directions,
        }

    def _update_motor_limits(
        self, dxl_id: int, minimum: float, maximum: float
    ) -> None:
        panel = self.motor_panels[dxl_id]
        if self.follow_active or self.manual_calibration_start is not None:
            panel.set_limits(*self.motor_limits[dxl_id])
            self._show_error("Pare seguimento/captura antes de alterar os limites.")
            return
        if (
            not math.isfinite(minimum)
            or not math.isfinite(maximum)
            or not -MAX_RELATIVE_LIMIT_DEG <= minimum < maximum <= MAX_RELATIVE_LIMIT_DEG
        ):
            panel.set_limits(*self.motor_limits[dxl_id])
            self._show_error(
                f"Limites inválidos para o motor {dxl_id}; usa valores entre "
                f"±{MAX_RELATIVE_LIMIT_DEG:.0f}° e mínimo inferior ao máximo."
            )
            return

        self.motor_limits[dxl_id] = (minimum, maximum)
        self.config["motor_limits"] = serialize_motor_limits(self.motor_limits)
        self.motor_limits_changed.emit(self.config["motor_limits"])
        panel.set_limits(minimum, maximum)
        self._save_config()

    def _update_motor_settings(
        self,
        dxl_id: int,
        center_offset: float,
        direction: int,
        max_velocity: float,
        max_acceleration: float,
    ) -> None:
        panel = self.motor_panels[dxl_id]
        previous = self.motor_settings[dxl_id]
        if self.follow_active or self.manual_calibration_start is not None:
            panel.set_settings(previous)
            self._show_error("Pare seguimento/captura antes de alterar os motores.")
            return
        if (
            not math.isfinite(center_offset)
            or abs(center_offset) > MAX_RELATIVE_LIMIT_DEG
            or isinstance(direction, bool)
            or direction not in (-1, 1)
            or not math.isfinite(max_velocity)
            or not PROFILE_VELOCITY_UNIT_DEG_S <= max_velocity <= 180.0
            or not math.isfinite(max_acceleration)
            or not PROFILE_ACCELERATION_UNIT_DEG_S2 <= max_acceleration <= 1000.0
        ):
            panel.set_settings(previous)
            self._show_error(f"Definições inválidas para o motor {dxl_id}.")
            return

        updated = {
            "center_offset_deg": center_offset,
            "direction": direction,
            "max_velocity_deg_s": max_velocity,
            "max_acceleration_deg_s2": max_acceleration,
        }
        direction_changed = previous["direction"] != direction
        self.motor_settings[dxl_id] = updated
        panel.set_settings(updated)
        self.config["motor_settings"] = serialize_motor_settings(
            self.motor_settings
        )
        self.motor_settings_changed.emit(self.config["motor_settings"])

        if direction_changed:
            if dxl_id in self.calibration_columns:
                self.calibration_columns[dxl_id] = tuple(
                    -value for value in self.calibration_columns[dxl_id]
                )
            self.manual_calibration_motor_directions = (
                self._current_motor_directions()
            )
            self._persist_manual_calibration()
            self._update_calibration_values()
            self._rebuild_calibration()

        self._save_config()
        self._refresh_action_buttons()

    def _refresh_action_buttons(self) -> None:
        camera_ready = self._camera_is_running()
        face_stable = self.face_samples.is_stable()
        sample_pending = self.manual_calibration_start is not None
        self.calibration_button.setText(
            "Cancelar amostra" if sample_pending else "Registar antes"
        )
        self.calibration_button.setEnabled(
            sample_pending
            or (
                self.motor_connected and camera_ready and face_stable
                and not self.follow_active
            )
        )
        self.calibration_result_button.setEnabled(
            self.motor_connected and camera_ready and face_stable
            and not self.follow_active and sample_pending
        )
        self.calibration_motor_combo.setEnabled(not sample_pending and not self.follow_active)
        for panel in self.motor_panels.values():
            panel.set_limits_enabled(not sample_pending and not self.follow_active)
        self.follow_button.setText(
            "Parar seguimento" if self.follow_active else "Iniciar seguimento"
        )
        self.follow_button.setEnabled(
            self.follow_active
            or (
                self.motor_connected and camera_ready and self.calibration_valid
                and face_stable and not sample_pending
            )
        )

    @Slot(str)
    def _on_face_metrics(self, message: str) -> None:
        self.face_status.setText(message)
        self._refresh_action_buttons()

    @Slot(int, float)
    def _manual_move(self, dxl_id: int, relative_degrees: float) -> None:
        if self.follow_active:
            self._show_error("Pare o seguimento antes do controlo manual.")
            return
        self.move_requested.emit(dxl_id, relative_degrees)

    @staticmethod
    def _angle_difference(a: float, b: float) -> float:
        return (a - b + 180.0) % 360.0 - 180.0

    def _encoder_pose_matches(self, pose, tolerance=CALIBRATION_POSE_TOLERANCE_DEG) -> bool:
        if not isinstance(pose, dict) or not all(i in self.motor_states for i in MOTOR_IDS):
            return False
        try:
            return all(
                abs(self._angle_difference(
                    float(self.motor_states[i]["encoder_deg"]), float(pose[str(i)])
                )) <= tolerance
                for i in MOTOR_IDS
            )
        except (KeyError, TypeError, ValueError):
            return False

    def _check_saved_calibration_pose(self) -> None:
        if self.follow_active or self.manual_calibration_start is not None or not self.motor_connected:
            return
        calibration = self.config.get("calibration")
        if not self._calibration_schema_valid(calibration):
            self.calibration_data = None
            self.calibration_valid = False
            measured = len(self.calibration_columns)
            if measured:
                self.calibration_status.setText(
                    f"Calibração manual parcial: {measured}/4 motores configurados; "
                    "falta um conjunto independente de X/Y/Z."
                )
            else:
                self.calibration_status.setText("Calibração manual necessária.")
            self._refresh_action_buttons()
            return

        self.calibration_data = calibration
        setup_matches = all(
            calibration.get(key) == value
            for key, value in self._current_setup().items()
        )
        setup_matches = setup_matches and self._calibration_directions_match(
            calibration.get(
                "motor_directions", {str(i): 1 for i in MOTOR_IDS}
            )
        )
        pose_matches = self._encoder_pose_matches(calibration.get("pose_encoder_deg"))
        self.calibration_valid = setup_matches and pose_matches
        if self.calibration_valid:
            ids = calibration["motors"]
            held = next(i for i in MOTOR_IDS if i not in ids)
            self.calibration_status.setText(
                f"Calibração XYZ válida: IDs {ids[0]}, {ids[1]}, {ids[2]}; "
                f"ID {held} fica fixo."
            )
        else:
            self.calibration_status.setText(
                "Regressa à pose de referência e verifica câmara/modelo/porta "
                "para ativar a calibração guardada."
            )
        self._refresh_action_buttons()

    @staticmethod
    def _determinant_3x3(matrix) -> float:
        return (
            matrix[0][0] * (matrix[1][1] * matrix[2][2] - matrix[1][2] * matrix[2][1])
            - matrix[0][1] * (matrix[1][0] * matrix[2][2] - matrix[1][2] * matrix[2][0])
            + matrix[0][2] * (matrix[1][0] * matrix[2][1] - matrix[1][1] * matrix[2][0])
        )

    @staticmethod
    def _calibration_schema_valid(calibration) -> bool:
        if not isinstance(calibration, dict):
            return False
        motors = calibration.get("motors")
        jacobian = calibration.get("jacobian")
        pose = calibration.get("pose_encoder_deg")
        directions = calibration.get("motor_directions")
        if (
            not isinstance(motors, list) or len(motors) != 3
            or len(set(motors)) != 3 or any(motor not in MOTOR_IDS for motor in motors)
            or not isinstance(jacobian, list) or len(jacobian) != 3
            or any(not isinstance(row, list) or len(row) != 3 for row in jacobian)
            or not isinstance(pose, dict)
            or (
                directions is not None
                and (
                    not isinstance(directions, dict)
                    or any(
                        isinstance(directions.get(str(i)), bool)
                        or directions.get(str(i)) not in (-1, 1)
                        for i in MOTOR_IDS
                    )
                )
            )
            or any(not isinstance(calibration.get(k), str)
                   for k in ("camera_source", "model_path", "serial_port"))
            or not isinstance(calibration.get("baud"), int)
        ):
            return False
        try:
            matrix = [[float(value) for value in row] for row in jacobian]
            values = [value for row in matrix for value in row]
            values.extend(float(pose[str(i)]) for i in MOTOR_IDS)
        except (TypeError, ValueError, KeyError):
            return False
        if not all(math.isfinite(value) for value in values):
            return False
        return abs(RobotWindow._determinant_3x3(matrix)) >= 1e-8

    @Slot()
    def _capture_calibration_before(self) -> None:
        if self.manual_calibration_start is not None:
            self.manual_calibration_start = None
            self.calibration_status.setText(
                "Amostra cancelada; as medições já registadas foram mantidas."
            )
            self._refresh_action_buttons()
            return
        if not self.motor_connected or not self._camera_is_running():
            self._show_error("Ligue os motores e a câmara antes de registar.")
            return
        if not self.face_samples.is_stable():
            self._show_error("Mantenha o rosto visível e imóvel durante a captura.")
            return
        if not all(i in self.motor_states for i in MOTOR_IDS):
            self._show_error("Ainda não há estado atualizado dos quatro motores.")
            return
        features = self.face_samples.average(window_s=0.5, min_count=4)
        if features is None:
            self._show_error("Aguarde algumas imagens estáveis do rosto.")
            return

        setup = self._current_setup()
        current_pose = {
            str(i): float(self.motor_states[i]["encoder_deg"]) for i in MOTOR_IDS
        }
        old_columns = bool(self.calibration_columns)
        if (
            self.manual_calibration_pose_encoder_deg is None
            or self.manual_calibration_setup != setup
            or not self._encoder_pose_matches(self.manual_calibration_pose_encoder_deg)
        ):
            if old_columns or self.config.get("calibration"):
                answer = QMessageBox.question(
                    self,
                    "Nova pose de calibração",
                    "A pose atual difere da referência anterior. Usá-la como nova "
                    "referência e apagar as medições anteriores?",
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return
            self.manual_calibration_pose_encoder_deg = current_pose
            self.manual_calibration_setup = setup
            self.manual_calibration_motor_directions = (
                self._current_motor_directions()
            )
            self.calibration_columns = {}
            self._update_calibration_values()
            self.calibration_data = None
            self.calibration_valid = False
            self.config["calibration"] = None

        dxl_id = int(self.calibration_motor_combo.currentData())
        # A new sample changes the local image Jacobian, so require a fresh
        # three-axis solution before enabling follow again.
        self.config["calibration"] = None
        self.calibration_data = None
        self.calibration_valid = False
        self.manual_calibration_start = {
            "motor_id": dxl_id,
            "position_deg": float(self.motor_states[dxl_id]["position_deg"]),
            "features": features,
            "setup": setup,
        }
        self._persist_manual_calibration()
        self._save_config()
        self.calibration_status.setText(
            f"ID {dxl_id}: pose inicial {self.manual_calibration_start['position_deg']:+.1f}° "
            "registada. Move-o manualmente entre "
            f"{CALIBRATION_MIN_DELTA_DEG:g}° e {CALIBRATION_MAX_DELTA_DEG:g}°; "
            "mantém os outros motores na pose de referência. Depois regressa a "
            "esta posição antes de calibrar outro motor."
        )
        self._refresh_action_buttons()

    @Slot()
    def _capture_calibration_after(self) -> None:
        start = self.manual_calibration_start
        if start is None:
            self._show_error("Regista primeiro a pose inicial.")
            return
        if not self.motor_connected or not self._camera_is_running():
            self._show_error("Ligue os motores e a câmara antes de registar o efeito.")
            return
        if not self.face_samples.is_stable():
            self._show_error("Espera que o rosto e o robô estabilizem antes da captura.")
            return

        dxl_id = start["motor_id"]
        if start["setup"] != self._current_setup():
            self.manual_calibration_start = None
            self._show_error(
                "A câmara/modelo/porta mudou durante a medição; regista uma nova pose inicial."
            )
            self._refresh_action_buttons()
            return
        if int(self.calibration_motor_combo.currentData()) != dxl_id:
            self._show_error("Seleciona o mesmo motor usado no registo inicial.")
            return
        state = self.motor_states.get(dxl_id)
        features_after = self.face_samples.average(window_s=0.5, min_count=4)
        if state is None or features_after is None:
            self._show_error("Faltam leituras atuais do motor ou da câmara.")
            return

        delta_deg = float(state["position_deg"]) - start["position_deg"]
        if not CALIBRATION_MIN_DELTA_DEG <= abs(delta_deg) <= CALIBRATION_MAX_DELTA_DEG:
            self._show_error(
                f"O ID {dxl_id} mudou {delta_deg:+.1f}°. Move-o pelo menos "
                f"{CALIBRATION_MIN_DELTA_DEG:g}° e no máximo {CALIBRATION_MAX_DELTA_DEG:g}°."
            )
            return

        reference = self.manual_calibration_pose_encoder_deg
        for other_id in MOTOR_IDS:
            if other_id == dxl_id:
                continue
            actual = float(self.motor_states[other_id]["encoder_deg"])
            expected = float(reference[str(other_id)])
            if abs(self._angle_difference(actual, expected)) > CALIBRATION_POSE_TOLERANCE_DEG:
                self._show_error(
                    f"ID {other_id} saiu da pose de referência; calibre um motor de cada vez."
                )
                return

        delta_features = tuple(
            after - before for after, before in zip(features_after, start["features"])
        )
        if math.sqrt(sum(value * value for value in delta_features)) < CALIBRATION_MIN_FEATURE_DELTA:
            self._show_error(
                "A alteração X/Y/Z é pequena face ao ruído. Move mais o motor e regista novamente."
            )
            return

        delta_rad = math.radians(delta_deg)
        self.calibration_columns[dxl_id] = tuple(
            value / delta_rad for value in delta_features
        )
        self._update_calibration_values()
        self.manual_calibration_start = None
        self._persist_manual_calibration()
        self._rebuild_calibration()
        self._save_config()
        self._refresh_action_buttons()

    @staticmethod
    def _choose_motor_triplet(columns):
        best = None
        best_score = 0.0
        for ids in combinations(sorted(columns), 3):
            vectors = [columns[i] for i in ids]
            norms = [math.sqrt(sum(value * value for value in vector)) for vector in vectors]
            if min(norms) < 0.05:
                continue
            matrix = [[vectors[col][row] for col in range(3)] for row in range(3)]
            determinant = abs(RobotWindow._determinant_3x3(matrix))
            independence = determinant / (norms[0] * norms[1] * norms[2])
            if independence < 0.12:
                continue
            score = min(norms) * independence
            if score > best_score:
                best, best_score = ids, score
        return best

    def _rebuild_calibration(self) -> None:
        triplet = self._choose_motor_triplet(self.calibration_columns)
        self.calibration_data = None
        self.config["calibration"] = None
        self.calibration_valid = False
        count = len(self.calibration_columns)
        if triplet is None:
            self.calibration_status.setText(
                f"Vetores configurados: {count}/4. Ainda não há três efeitos "
                "independentes para X/Y/Z."
            )
            return

        jacobian = [
            [self.calibration_columns[i][row] for i in triplet]
            for row in range(3)
        ]
        self.calibration_data = {
            "motors": list(triplet),
            "jacobian": jacobian,
            "motor_directions": self._current_motor_directions(),
            "columns": {
                str(i): list(column) for i, column in self.calibration_columns.items()
            },
            "pose_encoder_deg": self.manual_calibration_pose_encoder_deg,
            **(
                self.manual_calibration_setup
                if isinstance(self.manual_calibration_setup, dict)
                else self._current_setup()
            ),
            "target_eye_separation_frac": TARGET_EYE_SEPARATION_FRAC,
        }
        self.config["calibration"] = self.calibration_data
        if self._calibration_pose_matches():
            self.calibration_valid = True
            held = next(i for i in MOTOR_IDS if i not in triplet)
            self.calibration_status.setText(
                f"Calibração XYZ pronta: IDs {triplet[0]}, {triplet[1]}, "
                f"{triplet[2]}; ID {held} fica fixo."
            )
        else:
            self.calibration_status.setText(
                f"Vetores XYZ configurados ({count}/4). Regressa à pose de "
                "referência para ativar o seguimento."
            )

    def _calibration_pose_matches(self) -> bool:
        calibration = self.config.get("calibration")
        if not self._calibration_schema_valid(calibration):
            return False
        if not self._calibration_directions_match(
            calibration.get(
                "motor_directions", {str(i): 1 for i in MOTOR_IDS}
            )
        ):
            return False
        if any(calibration.get(key) != value for key, value in self._current_setup().items()):
            return False
        return self._encoder_pose_matches(calibration.get("pose_encoder_deg"))

    def _solve_3x3(self, matrix, vector):
        augmented = [
            [float(value) for value in row] + [float(vector[index])]
            for index, row in enumerate(matrix)
        ]
        for col in range(3):
            pivot = max(range(col, 3), key=lambda row: abs(augmented[row][col]))
            if abs(augmented[pivot][col]) < 1e-8:
                return None
            augmented[col], augmented[pivot] = augmented[pivot], augmented[col]
            scale = augmented[col][col]
            augmented[col] = [value / scale for value in augmented[col]]
            for row in range(3):
                if row == col:
                    continue
                factor = augmented[row][col]
                augmented[row] = [
                    value - factor * pivot_value
                    for value, pivot_value in zip(augmented[row], augmented[col])
                ]
        return [augmented[row][3] for row in range(3)]

    @Slot()
    def _toggle_follow(self) -> None:
        if self.follow_active:
            self._stop_follow()
            return
        if not self.motor_connected or not self._camera_is_running():
            self._show_error("Ligue os motores e a câmara antes do seguimento.")
            return
        if not self.calibration_valid or not self._calibration_pose_matches():
            self._show_error("Medições XYZ inválidas para a pose atual; calibre novamente.")
            self.calibration_valid = False
            self._refresh_action_buttons()
            return
        if self.face_samples.latest() is None:
            self._show_error("O rosto não está visível; o seguimento não foi iniciado.")
            return
        outside_limits = [
            dxl_id
            for dxl_id in MOTOR_IDS
            if not self.motor_limits[dxl_id][0]
            <= float(self.motor_states[dxl_id]["position_deg"])
            <= self.motor_limits[dxl_id][1]
        ]
        if outside_limits:
            ids = ", ".join(map(str, outside_limits))
            self._show_error(
                f"Move manualmente os motores ID {ids} para dentro dos respetivos "
                "limites antes de iniciar o seguimento."
            )
            return
        answer = QMessageBox.warning(
            self,
            "Seguimento automático XYZ",
            "O robô irá mover três motores para centrar o rosto e manter o seu "
            "tamanho na imagem. O quarto eixo fica fixo. Mantenha a pessoa afastada. Continuar?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        self.follow_targets = {
            i: float(self.motor_states[i]["position_deg"]) for i in MOTOR_IDS
        }
        for dxl_id in MOTOR_IDS:
            self.move_requested.emit(dxl_id, self.follow_targets[dxl_id])
        self.follow_active = True
        self.follow_timer.start()
        held = next(i for i in MOTOR_IDS if i not in self.calibration_data["motors"])
        self.calibration_status.setText(
            f"Seguimento XYZ ativo nos IDs {self.calibration_data['motors']}; "
            f"ID {held} mantém a pose."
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
        controlled_error = [
            0.0 if abs(value) < FOLLOW_DEADBAND else value for value in error
        ]
        if all(value == 0.0 for value in controlled_error):
            return

        jacobian = self.calibration_data["jacobian"]
        command = self._solve_3x3(
            jacobian, [-FOLLOW_GAIN * value for value in controlled_error]
        )
        if command is None:
            self._stop_follow()
            self._show_error("Matriz XYZ inválida; seguimento parado.")
            return

        for index, dxl_id in enumerate(self.calibration_data["motors"]):
            max_step = min(
                FOLLOW_MAX_STEP_DEG,
                self.motor_settings[dxl_id]["max_velocity_deg_s"]
                * FOLLOW_PERIOD_MS / 1000.0,
            )
            delta = max(
                -max_step,
                min(max_step, math.degrees(command[index])),
            )
            target = self.follow_targets[dxl_id] + delta
            minimum, maximum = self.motor_limits[dxl_id]
            target = max(minimum, min(maximum, target))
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
        if self.follow_active:
            self._show_error("Pare o seguimento antes de desligar os motores.")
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
            self.manual_calibration_start = None
            self._stop_follow()
        else:
            self._check_saved_calibration_pose()
        self._refresh_action_buttons()

    @Slot(object)
    def _update_motor_states(self, states) -> None:
        self.motor_states = states
        for dxl_id, state in states.items():
            self.motor_panels[dxl_id].update_state(state)
            if self.follow_active and dxl_id in self.follow_targets:
                self.motor_panels[dxl_id].target.setValue(self.follow_targets[dxl_id])
        self._check_saved_calibration_pose()

    @Slot()
    def _zero_all(self) -> None:
        if not self.motor_connected or self.follow_active or self.manual_calibration_start:
            self._show_error(
                "Ligue os motores e pare seguimento/captura antes de definir os zeros."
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
            self.config["manual_calibration"] = {
                "columns": {},
                "pose_encoder_deg": None,
                "setup": None,
                "motor_directions": self._current_motor_directions(),
            }
            self.calibration_data = None
            self.calibration_columns = {}
            self._update_calibration_values()
            self.manual_calibration_pose_encoder_deg = None
            self.manual_calibration_setup = None
            self.manual_calibration_motor_directions = (
                self._current_motor_directions()
            )
            self.calibration_valid = False
            self._schedule_config_save()
            self.calibration_status.setText("Calibração manual necessária após alterar o zero.")
            self.follow_button.setEnabled(False)
            for panel in self.motor_panels.values():
                panel.target.setValue(0.0)

    @Slot(int)
    def _confirm_torque_off(self, dxl_id: int) -> None:
        if self.follow_active or self.manual_calibration_start:
            self._show_error("Pare seguimento/captura antes de desligar torque.")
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
            if self.follow_active:
                self._stop_follow()
            self.manual_calibration_start = None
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
        self.manual_calibration_start = None
        self._refresh_action_buttons()

    @Slot(str)
    def _set_status(self, message: str) -> None:
        self.status_label.setText(message)

    @Slot(str)
    def _show_error(self, message: str) -> None:
        self.status_label.setText(message)
        self.status_label.setStyleSheet("color:#b00020;")

    def closeEvent(self, event: QCloseEvent) -> None:
        self.manual_calibration_start = None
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
