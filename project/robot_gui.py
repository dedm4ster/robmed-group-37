"""Qt interface for two-axis face centering with four Dynamixel motors.

Run from this directory after installing requirements-gui.txt:
    python robot_gui.py

Pan/Tilt are assigned manually: jog each motor with the − / + buttons, then
choose its axis and observed direction. Centering uses fixed steps; unused
motors are left in place.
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
FOLLOW_PERIOD_MS = 100
FOLLOW_DEADBAND = 0.012
FOLLOW_MAX_STEP_DEG = 0.4
FACE_TARGET_X_FRAC = 0.50
FACE_TARGET_Y_FRAC = 0.42
MANUAL_STEP_DEFAULT_DEG = 2.0
FOLLOW_STEP_DEFAULT_DEG = 0.25
MANUAL_STEP_RANGE = (0.1, 10.0)
FOLLOW_STEP_RANGE = (0.05, FOLLOW_MAX_STEP_DEG)

DEFAULT_MOTOR_LIMITS = {
    dxl_id: (-SOFT_LIMIT_DEG, SOFT_LIMIT_DEG) for dxl_id in MOTOR_IDS
}
DEFAULT_FACE_TRACKING = {
    "pan_motor_id": None,
    "pan_direction": 1,
    "tilt_motor_id": None,
    "tilt_direction": 1,
    "camera_source": None,
    "model_path": None,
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


def normalize_step(value, default: float, limits: tuple[float, float]) -> float:
    """Clamp a manual/follow step to a safe, finite value."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(numeric):
        return default
    return max(limits[0], min(limits[1], numeric))


def _legacy_direction(response) -> int | None:
    """Convert an old response-per-degree value to a fixed-step direction."""
    try:
        numeric = float(response)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(numeric) or abs(numeric) < 1e-8:
        return None
    return -1 if numeric > 0 else 1


def normalize_face_tracking(configured) -> dict:
    tracking = dict(DEFAULT_FACE_TRACKING)
    if not isinstance(configured, dict):
        return tracking
    for axis in ("pan", "tilt"):
        motor_id = configured.get(f"{axis}_motor_id")
        if motor_id not in MOTOR_IDS or isinstance(motor_id, bool):
            continue
        direction = configured.get(f"{axis}_direction")
        if direction is None:
            direction = _legacy_direction(
                configured.get(f"{axis}_response_per_degree")
            )
        try:
            direction = int(direction)
        except (TypeError, ValueError):
            direction = 1
        if direction not in (-1, 1):
            direction = 1
        tracking[f"{axis}_motor_id"] = int(motor_id)
        tracking[f"{axis}_direction"] = direction
    tracking["camera_source"] = (
        configured.get("camera_source")
        if isinstance(configured.get("camera_source"), str)
        else None
    )
    tracking["model_path"] = (
        configured.get("model_path")
        if isinstance(configured.get("model_path"), str)
        else None
    )
    if (
        tracking["pan_motor_id"] is not None
        or tracking["tilt_motor_id"] is not None
    ) and (
        tracking["camera_source"] is None or tracking["model_path"] is None
    ):
        return dict(DEFAULT_FACE_TRACKING)
    if (
        tracking["pan_motor_id"] is not None
        and tracking["pan_motor_id"] == tracking["tilt_motor_id"]
    ):
        return dict(DEFAULT_FACE_TRACKING)
    return tracking


DEFAULT_CONFIG = {
    "version": 1,
    "camera_source": "http://10.251.0.193:81/stream",
    "model_path": str(APP_DIR / "face_landmarker.task"),
    "serial_port": "COM4" if os.name == "nt" else "/dev/ttyUSB0",
    "baud": 1_000_000,
    "motor_limits": serialize_motor_limits(DEFAULT_MOTOR_LIMITS),
    "manual_step_deg": MANUAL_STEP_DEFAULT_DEG,
    "follow_step_deg": FOLLOW_STEP_DEFAULT_DEG,
    "face_tracking_2d": dict(DEFAULT_FACE_TRACKING),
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
    """Thread-safe recent eye-midpoint errors, normalized to image dimensions."""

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

    def is_stable(self, window_s: float = 0.5, max_range: float = 0.025) -> bool:
        now = time.monotonic()
        with self._lock:
            recent = [s for s in self._samples if now - s[0] <= window_s]
        if len(recent) < 4:
            return False
        range_x = max(s[1] for s in recent) - min(s[1] for s in recent)
        range_y = max(s[2] for s in recent) - min(s[2] for s in recent)
        return range_x <= max_range and range_y <= max_range


class CameraWorker(QThread):
    """Track the eye midpoint using the MediaPipe landmarks from notebook V3.1."""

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
        detector = None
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
                target_eye_mid = (
                    int(width * FACE_TARGET_X_FRAC),
                    int(height * FACE_TARGET_Y_FRAC),
                )
                target_left_eye = (int(width * 0.40), target_eye_mid[1])
                target_right_eye = (int(width * 0.60), target_eye_mid[1])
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
                    left_eye = points["left_eye"]
                    right_eye = points["right_eye"]
                    eye_mid = (
                        int((left_eye[0] + right_eye[0]) / 2),
                        int((left_eye[1] + right_eye[1]) / 2),
                    )
                    cv2.circle(frame, left_eye, 6, (0, 255, 0), -1)
                    cv2.circle(frame, right_eye, 6, (0, 255, 0), -1)
                    cv2.circle(frame, eye_mid, 7, (0, 255, 0), -1)
                    cv2.circle(frame, target_left_eye, 7, (0, 0, 255), 2)
                    cv2.circle(frame, target_right_eye, 7, (0, 0, 255), 2)
                    cv2.circle(frame, target_eye_mid, 7, (255, 0, 0), 2)
                    cv2.line(frame, eye_mid, target_eye_mid, (0, 255, 255), 2)

                    error_x = eye_mid[0] / width - FACE_TARGET_X_FRAC
                    error_y = eye_mid[1] / height - FACE_TARGET_Y_FRAC
                    self.face_samples.add(error_x, error_y)
                    cv2.putText(
                        frame,
                        f"Olhos: X {error_x:+.3f}, Y {error_y:+.3f}",
                        (15, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )
                    self.face_metrics.emit(
                        f"Ponto médio dos olhos: X {error_x:+.3f}, "
                        f"Y {error_y:+.3f} (alvo 0,500 / 0,420)"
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

    def __init__(self, motor_limits=None):
        super().__init__()
        self.bus = None
        self.ids = MOTOR_IDS
        self.motor_limits = normalize_motor_limits(
            serialize_motor_limits(motor_limits or DEFAULT_MOTOR_LIMITS)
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

    @Slot(str, int)
    def connect_bus(self, port_name: str, baud: int) -> None:
        if self.bus is not None:
            self._close_bus()
        try:
            from dxl_bus import ADDR, DynamixelBus

            self.bus = DynamixelBus(port_name, baud=baud)
            self.bus.open()
            self.ids = MOTOR_IDS
            self.models = {}
            detected_ids = []
            missing_ids = []
            for dxl_id in MOTOR_IDS:
                try:
                    self.bus.ping(dxl_id)
                    self.models[dxl_id] = self.bus.models[dxl_id]
                    detected_ids.append(dxl_id)
                except Exception:
                    missing_ids.append(dxl_id)
            if not detected_ids:
                raise IOError("Não foi detetado nenhum motor nos IDs 1–4.")
            self.ids = tuple(detected_ids)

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
            message = (
                f"Ligado a {port_name} @ {baud} baud; "
                f"IDs detetados: {', '.join(map(str, self.ids))}."
            )
            if missing_ids:
                message += f" Sem resposta: {', '.join(map(str, missing_ids))}."
            self.status_changed.emit(message)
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
                "position_deg": math.degrees(
                    q - self.zero_positions.get(dxl_id, q)
                ),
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
                self.bus.write(
                    dxl_id, ADDR["PROFILE_VEL"], 4, PROFILE_VELOCITY
                )
                self.bus.write(
                    dxl_id, ADDR["PROFILE_ACC"], 4, PROFILE_ACCELERATION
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
                f"ID {dxl_id}: alvo {relative_degrees:+.1f}° relativo ao zero"
            )
        except Exception as exc:
            self.error_occurred.emit(f"Falha ao comandar ID {dxl_id}: {exc}")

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


class RobotWindow(QMainWindow):
    connect_requested = Signal(str, int)
    disconnect_requested = Signal()
    move_requested = Signal(int, float)
    motor_limits_changed = Signal(object)
    shutdown_requested = Signal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("RobMed — Seguimento facial")
        self.resize(1400, 900)
        self.config_store = ConfigStore()
        self.config = self.config_store.data
        legacy_settings = self.config.get("motor_settings")
        limits = self.config.get("motor_limits")
        if isinstance(legacy_settings, dict):
            for dxl_id in MOTOR_IDS:
                entry = legacy_settings.get(str(dxl_id), {})
                if not isinstance(entry, dict):
                    continue
                try:
                    old_offset = float(entry.get("center_offset_deg", 0.0))
                    old_direction = int(entry.get("direction", 1))
                except (TypeError, ValueError):
                    old_offset, old_direction = 1.0, 0
                if old_offset != 0.0 or old_direction != 1:
                    limits = serialize_motor_limits(DEFAULT_MOTOR_LIMITS)
                    break
        self.motor_limits = normalize_motor_limits(limits)
        self.config["motor_limits"] = serialize_motor_limits(self.motor_limits)
        self.face_tracking = normalize_face_tracking(
            self.config.get("face_tracking_2d")
        )
        self.config["face_tracking_2d"] = dict(self.face_tracking)
        self.manual_step_deg = normalize_step(
            self.config.get("manual_step_deg"),
            MANUAL_STEP_DEFAULT_DEG,
            MANUAL_STEP_RANGE,
        )
        self.follow_step_deg = normalize_step(
            self.config.get("follow_step_deg"),
            FOLLOW_STEP_DEFAULT_DEG,
            FOLLOW_STEP_RANGE,
        )
        self.config["manual_step_deg"] = self.manual_step_deg
        self.config["follow_step_deg"] = self.follow_step_deg
        self.config.pop("calibration", None)
        self.config.pop("manual_calibration", None)
        self.config.pop("motor_settings", None)
        self.camera_worker = None
        self.motor_connected = False
        self.motor_states = {}
        self.face_samples = FaceSamples()
        self.follow_active = False
        self.follow_targets: dict[int, float] = {}
        self.manual_targets: dict[int, float] = {}

        self.config_save_timer = QTimer(self)
        self.config_save_timer.setSingleShot(True)
        self.config_save_timer.setInterval(500)
        self.config_save_timer.timeout.connect(self._save_config)
        self.follow_timer = QTimer(self)
        self.follow_timer.setInterval(FOLLOW_PERIOD_MS)
        self.follow_timer.timeout.connect(self._follow_tick)

        self.motor_thread = QThread(self)
        self.motor_worker = MotorWorker(self.motor_limits)
        self.motor_worker.moveToThread(self.motor_thread)
        self.connect_requested.connect(self.motor_worker.connect_bus)
        self.disconnect_requested.connect(self.motor_worker.disconnect_bus)
        self.move_requested.connect(self.motor_worker.move_motor)
        self.motor_limits_changed.connect(self.motor_worker.set_motor_limits)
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
            "Os testes Pan/Tilt e a centragem movem dois motores. Apoia mecanicamente "
            "o braço e mantém as mãos e a pessoa fora da zona de movimento."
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
        self.motor_connection_label = QLabel("Motores desligados")
        connection_layout.addWidget(QLabel("Porta:"))
        connection_layout.addWidget(self.port_combo)
        connection_layout.addWidget(self.refresh_button)
        connection_layout.addWidget(QLabel("Baud:"))
        connection_layout.addWidget(self.baud_combo)
        connection_layout.addWidget(self.connect_button)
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
        tracking_box = QGroupBox("Centrar rosto — Pan/Tilt manual")
        tracking_layout = QVBoxLayout(tracking_box)
        instructions = QLabel(
            "Usa os botões − / + de cada motor para ver qual move a imagem na "
            "horizontal e qual move na vertical. Depois escolhe o motor, o eixo e "
            "o sentido observado ao clicar em +. O seguimento usa passos fixos e "
            "não precisa de calibração automática. O alvo é o centro horizontal e "
            "42% da altura."
        )
        instructions.setWordWrap(True)
        tracking_layout.addWidget(instructions)

        step_row = QHBoxLayout()
        step_row.addWidget(QLabel("Passo manual:"))
        self.manual_step_spin = QDoubleSpinBox()
        self.manual_step_spin.setRange(*MANUAL_STEP_RANGE)
        self.manual_step_spin.setDecimals(1)
        self.manual_step_spin.setSingleStep(0.5)
        self.manual_step_spin.setSuffix("°")
        self.manual_step_spin.setValue(self.manual_step_deg)
        step_row.addWidget(self.manual_step_spin)
        step_row.addWidget(QLabel("Passo seguimento:"))
        self.follow_step_spin = QDoubleSpinBox()
        self.follow_step_spin.setRange(*FOLLOW_STEP_RANGE)
        self.follow_step_spin.setDecimals(2)
        self.follow_step_spin.setSingleStep(0.05)
        self.follow_step_spin.setSuffix("°")
        self.follow_step_spin.setValue(self.follow_step_deg)
        step_row.addWidget(self.follow_step_spin)
        tracking_layout.addLayout(step_row)

        assign_row = QHBoxLayout()
        self.assign_motor_combo = QComboBox()
        for dxl_id in MOTOR_IDS:
            self.assign_motor_combo.addItem(f"Motor ID {dxl_id}", dxl_id)
        self.assign_axis_combo = QComboBox()
        self.assign_axis_combo.addItem("Pan (horizontal)", "pan")
        self.assign_axis_combo.addItem("Tilt (vertical)", "tilt")
        self.assign_direction_combo = QComboBox()
        self.assign_direction_combo.setToolTip(
            "Escolhe o sentido observado ao clicar em +: para onde o rosto se move "
            "na imagem."
        )
        self.assign_axis_button = QPushButton("Guardar atribuição")
        self.assign_axis_button.setEnabled(False)
        self.assign_axis_button.clicked.connect(self._assign_manual_axis)
        assign_row.addWidget(self.assign_motor_combo)
        assign_row.addWidget(QLabel("como"))
        assign_row.addWidget(self.assign_axis_combo)
        assign_row.addWidget(QLabel("sentido:"))
        assign_row.addWidget(self.assign_direction_combo)
        assign_row.addWidget(self.assign_axis_button)
        tracking_layout.addLayout(assign_row)

        self.pan_assignment_label = QLabel("Pan: por atribuir")
        self.tilt_assignment_label = QLabel("Tilt: por atribuir")
        self.pan_assignment_label.setWordWrap(True)
        self.tilt_assignment_label.setWordWrap(True)
        tracking_layout.addWidget(self.pan_assignment_label)
        tracking_layout.addWidget(self.tilt_assignment_label)

        self.tracking_status = QLabel(
            "Liga motores e câmara; usa − / + para testar os motores."
        )
        self.tracking_status.setWordWrap(True)
        tracking_layout.addWidget(self.tracking_status)

        self.follow_button = QPushButton("Iniciar centragem")
        self.follow_button.setEnabled(False)
        self.follow_button.clicked.connect(self._toggle_follow)
        tracking_layout.addWidget(self.follow_button)
        right_layout.addWidget(tracking_box)

        motor_control_box = QGroupBox("Controlo manual dos motores")
        motor_control_layout = QVBoxLayout(motor_control_box)
        self.motor_status_labels = {}
        self.motor_jog_buttons = {}
        for dxl_id in MOTOR_IDS:
            motor_row = QHBoxLayout()
            label = QLabel(f"ID {dxl_id}: sem leitura")
            label.setWordWrap(True)
            self.motor_status_labels[dxl_id] = label
            minus_button = QPushButton("−")
            plus_button = QPushButton("+")
            minus_button.setFixedWidth(38)
            plus_button.setFixedWidth(38)
            minus_button.setToolTip("Diminuir o ângulo relativo ao zero.")
            plus_button.setToolTip("Aumentar o ângulo relativo ao zero.")
            minus_button.clicked.connect(
                lambda _checked=False, motor=dxl_id: self._jog_motor(motor, -1)
            )
            plus_button.clicked.connect(
                lambda _checked=False, motor=dxl_id: self._jog_motor(motor, 1)
            )
            self.motor_jog_buttons[dxl_id] = (minus_button, plus_button)
            motor_row.addWidget(label, 1)
            motor_row.addWidget(minus_button)
            motor_row.addWidget(plus_button)
            motor_control_layout.addLayout(motor_row)
        right_layout.addWidget(motor_control_box)
        right_layout.addStretch(1)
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
        self.camera_source.textChanged.connect(self._on_camera_config_edited)
        self.model_path.textChanged.connect(self._on_camera_config_edited)
        self.manual_step_spin.valueChanged.connect(self._schedule_config_save)
        self.follow_step_spin.valueChanged.connect(self._schedule_config_save)
        self.assign_motor_combo.currentIndexChanged.connect(
            self._on_assignment_selection_changed
        )
        self.assign_axis_combo.currentIndexChanged.connect(
            self._on_assignment_selection_changed
        )
        self._refresh_tracking_assignments()
        self._on_assignment_selection_changed(0)
        self._refresh_action_buttons()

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

    def _on_camera_config_edited(self, *_args) -> None:
        self._schedule_config_save()
        self._refresh_tracking_assignments()
        self._refresh_action_buttons()

    @Slot()
    def _save_config(self) -> bool:
        self.config.update(
            camera_source=self.camera_source.text().strip(),
            model_path=self.model_path.text().strip(),
            serial_port=self.port_combo.currentText().strip(),
            baud=int(self.baud_combo.currentData()),
            motor_limits=serialize_motor_limits(self.motor_limits),
            manual_step_deg=float(self.manual_step_spin.value()),
            follow_step_deg=float(self.follow_step_spin.value()),
            face_tracking_2d=dict(self.face_tracking),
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

        raw_limits = config.get("motor_limits", {})
        legacy_settings = config.get("motor_settings")
        if isinstance(legacy_settings, dict):
            reset_limits = False
            for dxl_id in MOTOR_IDS:
                entry = legacy_settings.get(str(dxl_id), {})
                if not isinstance(entry, dict):
                    continue
                try:
                    old_offset = float(entry.get("center_offset_deg", 0.0))
                    old_direction = int(entry.get("direction", 1))
                except (TypeError, ValueError):
                    reset_limits = True
                    break
                if old_offset != 0.0 or old_direction != 1:
                    reset_limits = True
                    break
            if reset_limits:
                raw_limits = serialize_motor_limits(DEFAULT_MOTOR_LIMITS)
        if not isinstance(raw_limits, dict):
            raise ValueError("A configuração dos limites é inválida.")
        clean_limits = {}
        for key, entry in raw_limits.items():
            try:
                dxl_id = int(key)
                minimum = float(entry["min_deg"])
                maximum = float(entry["max_deg"])
            except (TypeError, ValueError, KeyError):
                raise ValueError(f"Limites inválidos para o motor {key}.") from None
            if (
                dxl_id not in MOTOR_IDS
                or not math.isfinite(minimum)
                or not math.isfinite(maximum)
                or not -MAX_RELATIVE_LIMIT_DEG <= minimum < maximum <= MAX_RELATIVE_LIMIT_DEG
            ):
                raise ValueError(f"Intervalo inválido para o motor {key}.")
            clean_limits[str(dxl_id)] = {"min_deg": minimum, "max_deg": maximum}
        config["motor_limits"] = serialize_motor_limits(
            normalize_motor_limits(clean_limits)
        )

        tracking = config.get("face_tracking_2d", DEFAULT_FACE_TRACKING)
        if not isinstance(tracking, dict):
            raise ValueError("A configuração Pan/Tilt é inválida.")
        tracking = dict(tracking)
        for axis in ("pan", "tilt"):
            motor_id = tracking.get(f"{axis}_motor_id")
            if motor_id is None:
                tracking.pop(f"{axis}_response_per_degree", None)
                continue
            if isinstance(motor_id, bool) or motor_id not in MOTOR_IDS:
                raise ValueError(f"ID inválido para {axis.upper()}.")
            direction = tracking.get(f"{axis}_direction")
            if direction is None:
                direction = _legacy_direction(
                    tracking.get(f"{axis}_response_per_degree")
                )
            try:
                direction = int(direction)
            except (TypeError, ValueError):
                raise ValueError(f"Sentido inválido para {axis.upper()}.") from None
            if direction not in (-1, 1):
                raise ValueError(f"Sentido inválido para {axis.upper()}.")
            tracking[f"{axis}_direction"] = direction
            tracking.pop(f"{axis}_response_per_degree", None)
        if (
            tracking.get("pan_motor_id") is not None
            and tracking.get("pan_motor_id") == tracking.get("tilt_motor_id")
        ):
            raise ValueError("Pan e Tilt têm de usar motores diferentes.")
        if (
            tracking.get("pan_motor_id") is not None
            or tracking.get("tilt_motor_id") is not None
        ) and any(
            not isinstance(tracking.get(key), str)
            for key in ("camera_source", "model_path")
        ):
            raise ValueError(
                "A atribuição Pan/Tilt não está associada à configuração da câmara."
            )
        config["face_tracking_2d"] = normalize_face_tracking(tracking)

        for key, limits, label in (
            ("manual_step_deg", MANUAL_STEP_RANGE, "passo manual"),
            ("follow_step_deg", FOLLOW_STEP_RANGE, "passo de seguimento"),
        ):
            try:
                value = float(config.get(key))
            except (TypeError, ValueError):
                raise ValueError(f"O {label} é inválido.") from None
            if not math.isfinite(value) or not limits[0] <= value <= limits[1]:
                raise ValueError(f"O {label} está fora do intervalo permitido.")
            config[key] = value

        config.pop("calibration", None)
        config.pop("manual_calibration", None)
        config.pop("motor_settings", None)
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
        ):
            QMessageBox.warning(
                self,
                "Importação indisponível",
                "Desliga os motores e a câmara e para a centragem antes de "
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
        self.face_tracking = normalize_face_tracking(imported["face_tracking_2d"])
        self.camera_source.setText(imported["camera_source"])
        self.model_path.setText(imported["model_path"])
        self.port_combo.setCurrentText(imported["serial_port"])
        baud_index = self.baud_combo.findData(imported["baud"])
        if baud_index >= 0:
            self.baud_combo.setCurrentIndex(baud_index)
        self.motor_limits_changed.emit(serialize_motor_limits(self.motor_limits))
        self.config["face_tracking_2d"] = dict(self.face_tracking)
        self.manual_step_spin.setValue(
            normalize_step(
                imported.get("manual_step_deg"),
                MANUAL_STEP_DEFAULT_DEG,
                MANUAL_STEP_RANGE,
            )
        )
        self.follow_step_spin.setValue(
            normalize_step(
                imported.get("follow_step_deg"),
                FOLLOW_STEP_DEFAULT_DEG,
                FOLLOW_STEP_RANGE,
            )
        )
        self._refresh_tracking_assignments()
        self.tracking_status.setText(
            "Configuração importada. Confirma os motores Pan/Tilt antes de seguir."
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

    def _refresh_tracking_assignments(self) -> None:
        pan_id = self.face_tracking["pan_motor_id"]
        pan_direction = self.face_tracking["pan_direction"]
        tilt_id = self.face_tracking["tilt_motor_id"]
        tilt_direction = self.face_tracking["tilt_direction"]
        setup_matches = (
            self.face_tracking.get("camera_source")
            == self.camera_source.text().strip()
            and self.face_tracking.get("model_path")
            == self.model_path.text().strip()
        )

        def describe(label, motor_id, direction):
            if motor_id is None:
                return f"{label}: por atribuir"
            if label == "Pan":
                sense = (
                    "aumentar move o rosto para a esquerda"
                    if direction == 1
                    else "aumentar move o rosto para a direita"
                )
            else:
                sense = (
                    "aumentar move o rosto para cima"
                    if direction == 1
                    else "aumentar move o rosto para baixo"
                )
            suffix = "" if setup_matches else " (reconfirmar câmara)"
            return f"{label}: Motor ID {motor_id} — {sense}{suffix}"

        self.pan_assignment_label.setText(
            describe("Pan", pan_id, pan_direction)
        )
        self.tilt_assignment_label.setText(
            describe("Tilt", tilt_id, tilt_direction)
        )
        self.config["face_tracking_2d"] = dict(self.face_tracking)

    @Slot(int)
    def _on_assignment_selection_changed(self, _index: int) -> None:
        axis = str(self.assign_axis_combo.currentData())
        direction = int(self.face_tracking.get(f"{axis}_direction", 1))
        if axis == "pan":
            labels = {
                1: "Aumentar ângulo move o rosto para a esquerda",
                -1: "Aumentar ângulo move o rosto para a direita",
            }
        else:
            labels = {
                1: "Aumentar ângulo move o rosto para cima",
                -1: "Aumentar ângulo move o rosto para baixo",
            }
        self.assign_direction_combo.blockSignals(True)
        self.assign_direction_combo.clear()
        for value in (1, -1):
            self.assign_direction_combo.addItem(labels[value], value)
        combo_index = self.assign_direction_combo.findData(direction)
        if combo_index >= 0:
            self.assign_direction_combo.setCurrentIndex(combo_index)
        self.assign_direction_combo.blockSignals(False)

    @Slot(int, int)
    def _jog_motor(self, dxl_id: int, direction: int) -> None:
        if not self.motor_connected:
            self._show_error("Liga os motores antes de os mover.")
            return
        if self.follow_active:
            self._show_error("Para a centragem antes de mover manualmente.")
            return
        state = self.motor_states.get(dxl_id)
        if state is None:
            self._show_error(
                f"Motor ID {dxl_id} não foi detetado. Verifica ligação e ID."
            )
            return

        minimum, maximum = self.motor_limits[dxl_id]
        step = float(self.manual_step_spin.value())
        base = self.manual_targets.get(dxl_id)
        if base is None or state.get("torque") is not True:
            base = float(state["position_deg"])
        base = max(minimum, min(maximum, base))
        target = base + direction * step
        target = max(minimum, min(maximum, target))
        if abs(target - base) < 1e-6:
            self.tracking_status.setText(
                f"ID {dxl_id}: limite atingido "
                f"({minimum:+.1f}° a {maximum:+.1f}°)."
            )
            return
        raw_target = state["encoder_deg"] + (target - state["position_deg"])
        raw_max = 180.0 - 360.0 / 4096.0
        if not -180.0 <= raw_target <= raw_max:
            self._show_error(
                f"ID {dxl_id}: o alvo excede o intervalo de uma volta do motor."
            )
            return

        self.manual_targets[dxl_id] = target
        self.move_requested.emit(dxl_id, target)
        self.tracking_status.setText(
            f"ID {dxl_id}: alvo {target:+.1f}° relativo ao zero "
            f"(passo {step:.1f}°)."
        )

    @Slot()
    def _assign_manual_axis(self) -> None:
        if self.follow_active:
            self._show_error("Para a centragem antes de alterar a atribuição.")
            return
        if not self.motor_connected:
            self._show_error("Liga os motores antes de atribuir Pan/Tilt.")
            return
        motor_id = int(self.assign_motor_combo.currentData())
        axis = str(self.assign_axis_combo.currentData())
        direction = int(self.assign_direction_combo.currentData())
        if motor_id not in self.motor_states:
            self._show_error(
                f"Motor ID {motor_id} não foi detetado. Verifica ligação e ID."
            )
            return
        other_axis = "tilt" if axis == "pan" else "pan"
        if self.face_tracking[f"{other_axis}_motor_id"] == motor_id:
            self._show_error(
                f"O motor ID {motor_id} já está atribuído a {other_axis.upper()}. "
                "Escolhe outro motor para este eixo."
            )
            return
        camera_source = self.camera_source.text().strip()
        model_path = self.model_path.text().strip()
        if not camera_source or not model_path:
            self._show_error(
                "Define a origem da câmara e o modelo antes de guardar a atribuição."
            )
            return

        self.face_tracking[f"{axis}_motor_id"] = motor_id
        self.face_tracking[f"{axis}_direction"] = direction
        self.face_tracking["camera_source"] = camera_source
        self.face_tracking["model_path"] = model_path
        self.config["face_tracking_2d"] = dict(self.face_tracking)
        self._save_config()
        self._refresh_tracking_assignments()
        self._refresh_action_buttons()
        self.tracking_status.setText(
            f"Motor ID {motor_id} guardado como {axis.upper()}. "
            f"Sentido: {self.assign_direction_combo.currentText().lower()}."
        )

    def _refresh_action_buttons(self) -> None:
        camera_ready = self._camera_is_running()
        can_configure = not self.follow_active
        for dxl_id, (minus_button, plus_button) in self.motor_jog_buttons.items():
            enabled = (
                can_configure
                and self.motor_connected
                and dxl_id in self.motor_states
            )
            minus_button.setEnabled(enabled)
            plus_button.setEnabled(enabled)

        selected_motor = (
            int(self.assign_motor_combo.currentData())
            if self.assign_motor_combo.count()
            else None
        )
        self.assign_motor_combo.setEnabled(can_configure)
        self.assign_axis_combo.setEnabled(can_configure)
        self.assign_direction_combo.setEnabled(can_configure)
        self.assign_axis_button.setEnabled(
            can_configure
            and self.motor_connected
            and selected_motor in self.motor_states
        )
        self.follow_button.setText(
            "Parar centragem" if self.follow_active else "Iniciar centragem"
        )
        tracking_ready = (
            self.face_tracking["pan_motor_id"] is not None
            and self.face_tracking["tilt_motor_id"] is not None
            and self.face_tracking["pan_motor_id"]
            != self.face_tracking["tilt_motor_id"]
            and self.face_tracking["pan_motor_id"] in self.motor_states
            and self.face_tracking["tilt_motor_id"] in self.motor_states
            and self.face_tracking.get("camera_source")
            == self.camera_source.text().strip()
            and self.face_tracking.get("model_path")
            == self.model_path.text().strip()
        )
        self.follow_button.setEnabled(
            self.follow_active
            or (
                self.motor_connected
                and camera_ready
                and tracking_ready
                and self.face_samples.average(window_s=0.25, min_count=3)
                is not None
            )
        )

    @Slot(str)
    def _on_face_metrics(self, message: str) -> None:
        self.face_status.setText(message)
        self._refresh_action_buttons()

    @Slot()
    def _toggle_follow(self) -> None:
        if self.follow_active:
            self._stop_follow()
            return
        if not self.motor_connected or not self._camera_is_running():
            self._show_error("Liga os motores e a câmara antes da centragem.")
            return
        pan_id = self.face_tracking["pan_motor_id"]
        tilt_id = self.face_tracking["tilt_motor_id"]
        if pan_id is None or tilt_id is None or pan_id == tilt_id:
            self._show_error("Atribui motores distintos a Pan e Tilt.")
            return
        if (
            self.face_tracking.get("camera_source")
            != self.camera_source.text().strip()
            or self.face_tracking.get("model_path")
            != self.model_path.text().strip()
        ):
            self._show_error("A câmara mudou; volta a atribuir Pan/Tilt.")
            return
        if pan_id not in self.motor_states or tilt_id not in self.motor_states:
            self._show_error(
                "Um motor Pan/Tilt configurado não foi detetado ao ligar. "
                "Volta a atribuir os eixos."
            )
            return
        if self.face_samples.average(window_s=0.25, min_count=3) is None:
            self._show_error("O rosto não está visível; a centragem não foi iniciada.")
            return
        outside_limits = []
        for dxl_id in self.motor_states:
            position = float(self.motor_states[dxl_id]["position_deg"])
            minimum, maximum = self.motor_limits[dxl_id]
            if not minimum <= position <= maximum:
                outside_limits.append(dxl_id)
        if outside_limits:
            ids = ", ".join(map(str, outside_limits))
            self._show_error(
                f"ID {ids} está fora dos limites configurados; não é possível "
                "manter os motores imóveis com segurança."
            )
            return
        answer = QMessageBox.warning(
            self,
            "Centragem Pan/Tilt",
            "A centragem vai mover apenas os motores Pan e Tilt. "
            "Os restantes motores mantêm a posição. Apoia o braço e mantém "
            "a pessoa afastada. Continuar?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        self.follow_targets = {
            i: float(self.motor_states[i]["position_deg"])
            for i in self.motor_states
        }
        for dxl_id, position in self.follow_targets.items():
            self.move_requested.emit(dxl_id, position)
        self.follow_active = True
        self.follow_timer.start()
        self.tracking_status.setText(
            f"Centragem ativa: Pan ID {pan_id}, Tilt ID {tilt_id}; "
            "os outros motores mantêm a posição."
        )
        self._refresh_action_buttons()

    def _follow_tick(self) -> None:
        if not self.follow_active:
            self.follow_timer.stop()
            return
        if not self.motor_connected or not self._camera_is_running():
            self._stop_follow()
            return
        error = self.face_samples.average(window_s=0.25, min_count=3)
        if error is None:
            self.tracking_status.setText(
                "Rosto perdido: motores Pan/Tilt mantêm a última posição."
            )
            return
        step = float(self.follow_step_spin.value())
        axes = (
            ("pan", error[0]),
            ("tilt", error[1]),
        )
        for axis, axis_error in axes:
            if abs(axis_error) < FOLLOW_DEADBAND:
                continue
            dxl_id = self.face_tracking[f"{axis}_motor_id"]
            direction = int(self.face_tracking[f"{axis}_direction"])
            if dxl_id is None or direction not in (-1, 1):
                self._stop_follow()
                self._show_error(f"Atribuição do eixo {axis.upper()} inválida.")
                return
            delta = direction * math.copysign(step, axis_error)
            target = self.follow_targets[dxl_id] + delta
            minimum, maximum = self.motor_limits[dxl_id]
            target = max(minimum, min(maximum, target))
            if abs(target - self.follow_targets[dxl_id]) < 0.01:
                continue
            self.follow_targets[dxl_id] = target
            self.move_requested.emit(dxl_id, target)

    def _stop_follow(self) -> None:
        was_active = self.follow_active
        self.follow_timer.stop()
        self.follow_active = False
        if was_active and self.follow_targets:
            self.manual_targets = {
                dxl_id: float(state["position_deg"])
                for dxl_id, state in self.motor_states.items()
            }
            self.manual_targets.update(self.follow_targets)
        if was_active:
            self.tracking_status.setText(
                "Centragem parada; motores mantêm a última posição."
            )
        self._refresh_action_buttons()

    @Slot()
    def _toggle_motor_connection(self) -> None:
        if self.follow_active:
            self._show_error("Para a centragem antes de desligar os motores.")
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
            "Barramento ligado" if connected else "Motores desligados"
        )
        if not connected:
            self._stop_follow()
            self.manual_targets.clear()
        self._refresh_action_buttons()

    @Slot(object)
    def _update_motor_states(self, states) -> None:
        self.motor_states = states
        if states:
            ids = ", ".join(map(str, sorted(states)))
            self.motor_connection_label.setText(f"Motores detetados: {ids}")
        self.manual_targets = {
            dxl_id: self.manual_targets.get(
                dxl_id, float(state["position_deg"])
            )
            for dxl_id, state in states.items()
        }
        for dxl_id, state in states.items():
            torque = (
                "torque ligado" if state["torque"] is True else
                "torque desligado" if state["torque"] is False else "torque sem leitura"
            )
            self.motor_status_labels[dxl_id].setText(
                f"ID {dxl_id}: {state['model']} — "
                f"{state['position_deg']:+.1f}° — {torque}"
            )
        self._refresh_action_buttons()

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
        self._refresh_action_buttons()

    @Slot(str)
    def _set_status(self, message: str) -> None:
        self.status_label.setText(message)

    @Slot(str)
    def _show_error(self, message: str) -> None:
        self.status_label.setText(message)
        self.status_label.setStyleSheet("color:#b00020;")

    def closeEvent(self, event: QCloseEvent) -> None:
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
