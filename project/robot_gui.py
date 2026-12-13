"""Qt interface for two-axis face centering with four Dynamixel motors.

Run from this directory after installing requirements-gui.txt:
    python robot_gui.py

The application identifies Pan/Tilt motors from image motion and centers the
midpoint between the eyes; unused motors are left in place.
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
FOLLOW_GAIN = 0.20
FOLLOW_DEADBAND = 0.012
FOLLOW_MAX_STEP_DEG = 0.4
FACE_TARGET_X_FRAC = 0.50
FACE_TARGET_Y_FRAC = 0.42
AXIS_TEST_STEP_DEG = 4.0
AXIS_TEST_MIN_SHIFT = 0.005
AXIS_TEST_AXIS_RATIO = 1.5

DEFAULT_MOTOR_LIMITS = {
    dxl_id: (-SOFT_LIMIT_DEG, SOFT_LIMIT_DEG) for dxl_id in MOTOR_IDS
}
DEFAULT_FACE_TRACKING = {
    "pan_motor_id": None,
    "pan_response_per_degree": None,
    "tilt_motor_id": None,
    "tilt_response_per_degree": None,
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


def normalize_face_tracking(configured) -> dict:
    tracking = dict(DEFAULT_FACE_TRACKING)
    if not isinstance(configured, dict):
        return tracking
    for axis in ("pan", "tilt"):
        motor_id = configured.get(f"{axis}_motor_id")
        response = configured.get(f"{axis}_response_per_degree")
        if motor_id in MOTOR_IDS and not isinstance(motor_id, bool):
            try:
                response = float(response)
            except (TypeError, ValueError):
                continue
            if math.isfinite(response) and abs(response) >= 1e-8:
                tracking[f"{axis}_motor_id"] = int(motor_id)
                tracking[f"{axis}_response_per_degree"] = response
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


def classify_axis_response(response_x: float, response_y: float) -> str | None:
    minimum_response = AXIS_TEST_MIN_SHIFT / AXIS_TEST_STEP_DEG
    if (
        abs(response_x) >= AXIS_TEST_AXIS_RATIO * abs(response_y)
        and abs(response_x) >= minimum_response
    ):
        return "pan"
    if (
        abs(response_y) >= AXIS_TEST_AXIS_RATIO * abs(response_x)
        and abs(response_y) >= minimum_response
    ):
        return "tilt"
    return None


DEFAULT_CONFIG = {
    "version": 1,
    "camera_source": "http://10.251.0.193:81/stream",
    "model_path": str(APP_DIR / "face_landmarker.task"),
    "serial_port": "COM4" if os.name == "nt" else "/dev/ttyUSB0",
    "baud": 1_000_000,
    "motor_limits": serialize_motor_limits(DEFAULT_MOTOR_LIMITS),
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
        self.config.pop("calibration", None)
        self.config.pop("manual_calibration", None)
        self.config.pop("motor_settings", None)
        self.config.pop("manual_step_deg", None)
        self.camera_worker = None
        self.motor_connected = False
        self.motor_states = {}
        self.face_samples = FaceSamples()
        self.follow_active = False
        self.follow_targets: dict[int, float] = {}
        self.axis_test_state = None
        self.axis_test_result = None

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
        tracking_box = QGroupBox("Centrar rosto — identificar Pan/Tilt")
        tracking_layout = QVBoxLayout(tracking_box)
        instructions = QLabel(
            "O seguimento usa apenas o ponto médio dos olhos (alvo: centro horizontal, "
            "42% da altura). Testa um motor de cada vez; a câmara identifica o eixo "
            "e o sentido. Os restantes motores ficam parados."
        )
        instructions.setWordWrap(True)
        tracking_layout.addWidget(instructions)

        test_row = QHBoxLayout()
        self.axis_test_motor_combo = QComboBox()
        for dxl_id in MOTOR_IDS:
            self.axis_test_motor_combo.addItem(f"Motor ID {dxl_id}", dxl_id)
        self.axis_test_button = QPushButton("Testar motor")
        self.axis_test_button.clicked.connect(self._start_axis_test)
        self.axis_test_result_button = QPushButton("Registar resposta")
        self.axis_test_result_button.setEnabled(False)
        self.axis_test_result_button.clicked.connect(self._complete_axis_test)
        self.axis_test_cancel_button = QPushButton("Cancelar teste")
        self.axis_test_cancel_button.setEnabled(False)
        self.axis_test_cancel_button.clicked.connect(self._cancel_axis_test)
        test_row.addWidget(self.axis_test_motor_combo)
        test_row.addWidget(self.axis_test_button)
        test_row.addWidget(self.axis_test_result_button)
        test_row.addWidget(self.axis_test_cancel_button)
        tracking_layout.addLayout(test_row)

        self.axis_test_status = QLabel("Liga motores e câmara para começar.")
        self.axis_test_status.setWordWrap(True)
        tracking_layout.addWidget(self.axis_test_status)

        assign_row = QHBoxLayout()
        self.detected_axis_combo = QComboBox()
        self.detected_axis_combo.addItem("Pan (horizontal)", "pan")
        self.detected_axis_combo.addItem("Tilt (vertical)", "tilt")
        self.detected_axis_combo.setEnabled(False)
        self.assign_axis_button = QPushButton("Guardar atribuição")
        self.assign_axis_button.setEnabled(False)
        self.assign_axis_button.clicked.connect(self._assign_tested_axis)
        assign_row.addWidget(QLabel("Atribuir resultado a:"))
        assign_row.addWidget(self.detected_axis_combo)
        assign_row.addWidget(self.assign_axis_button)
        tracking_layout.addLayout(assign_row)

        self.pan_assignment_label = QLabel("Pan: não identificado")
        self.tilt_assignment_label = QLabel("Tilt: não identificado")
        tracking_layout.addWidget(self.pan_assignment_label)
        tracking_layout.addWidget(self.tilt_assignment_label)

        self.follow_button = QPushButton("Iniciar centragem")
        self.follow_button.setEnabled(False)
        self.follow_button.clicked.connect(self._toggle_follow)
        tracking_layout.addWidget(self.follow_button)
        right_layout.addWidget(tracking_box)

        motor_status_box = QGroupBox("Estado dos motores")
        motor_status_layout = QVBoxLayout(motor_status_box)
        self.motor_status_labels = {}
        for dxl_id in MOTOR_IDS:
            label = QLabel(f"ID {dxl_id}: sem leitura")
            self.motor_status_labels[dxl_id] = label
            motor_status_layout.addWidget(label)
        right_layout.addWidget(motor_status_box)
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
        self._refresh_tracking_assignments()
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
            response = tracking.get(f"{axis}_response_per_degree")
            if motor_id is None:
                continue
            if isinstance(motor_id, bool) or motor_id not in MOTOR_IDS:
                raise ValueError(f"ID inválido para {axis.upper()}.")
            try:
                response = float(response)
            except (TypeError, ValueError):
                raise ValueError(f"Resposta de calibração inválida para {axis.upper()}.") from None
            if not math.isfinite(response) or abs(response) < 1e-8:
                raise ValueError(f"Resposta de calibração inválida para {axis.upper()}.")
            tracking[f"{axis}_response_per_degree"] = response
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
        config.pop("calibration", None)
        config.pop("manual_calibration", None)
        config.pop("motor_settings", None)
        config.pop("manual_step_deg", None)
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
            or self.axis_test_state is not None
        ):
            QMessageBox.warning(
                self,
                "Importação indisponível",
                "Desliga os motores e a câmara e cancela qualquer teste antes de "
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
        self.axis_test_state = None
        self.axis_test_result = None
        self._refresh_tracking_assignments()
        self.axis_test_status.setText(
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
        tilt_id = self.face_tracking["tilt_motor_id"]
        setup_matches = (
            self.face_tracking.get("camera_source")
            == self.camera_source.text().strip()
            and self.face_tracking.get("model_path")
            == self.model_path.text().strip()
        )
        self.pan_assignment_label.setText(
            (
                f"Pan: Motor ID {pan_id}"
                if setup_matches else f"Pan: ID {pan_id} (retestar câmara)"
            ) if pan_id is not None
            else "Pan: por identificar"
        )
        self.tilt_assignment_label.setText(
            (
                f"Tilt: Motor ID {tilt_id}"
                if setup_matches else f"Tilt: ID {tilt_id} (retestar câmara)"
            ) if tilt_id is not None
            else "Tilt: por identificar"
        )
        self.config["face_tracking_2d"] = dict(self.face_tracking)

    def _axis_test_ready(self) -> bool:
        test = self.axis_test_state
        if test is None or not self.face_samples.is_stable():
            return False
        return self._axis_test_motor_at_target()

    def _axis_test_motor_at_target(self) -> bool:
        test = self.axis_test_state
        if test is None:
            return False
        state = self.motor_states.get(test["motor_id"])
        if state is None:
            return False
        return (
            abs(state["position_deg"] - test["target_position_deg"]) <= 0.8
            and abs(state["velocity_deg_s"]) <= 1.0
        )

    @Slot()
    def _start_axis_test(self) -> None:
        if self.follow_active or self.axis_test_state is not None:
            return
        if not self.motor_connected or not self._camera_is_running():
            self._show_error("Liga os motores e a câmara antes de identificar Pan/Tilt.")
            return
        if not self.face_samples.is_stable():
            self._show_error("Mantém o rosto imóvel até os pontos ficarem estáveis.")
            return

        dxl_id = int(self.axis_test_motor_combo.currentData())
        state = self.motor_states.get(dxl_id)
        before = self.face_samples.average(window_s=0.5, min_count=4)
        if state is None:
            self._show_error(
                f"Motor ID {dxl_id} não foi detetado. Verifica ligação e ID."
            )
            return
        if before is None:
            self._show_error("Faltam leituras estáveis da câmara.")
            return
        if abs(state["velocity_deg_s"]) > 1.0:
            self._show_error("Espera que o motor pare antes do teste.")
            return

        current = float(state["position_deg"])
        minimum, maximum = self.motor_limits[dxl_id]
        test_delta = AXIS_TEST_STEP_DEG
        target = current + test_delta
        raw_target = state["encoder_deg"] + test_delta
        raw_max = 180.0 - 360.0 / 4096.0
        if target > maximum or not -180.0 <= raw_target <= raw_max:
            test_delta = -AXIS_TEST_STEP_DEG
            target = current + test_delta
            raw_target = state["encoder_deg"] - AXIS_TEST_STEP_DEG
        if target < minimum or not -180.0 <= raw_target <= raw_max:
            self._show_error(
                f"ID {dxl_id}: não há margem segura para o movimento de teste."
            )
            return

        answer = QMessageBox.warning(
            self,
            "Teste de eixo",
            f"O motor ID {dxl_id} vai mover-se cerca de {test_delta:+.0f}°. "
            "Os outros motores mantêm a posição; a câmara mede o deslocamento e "
            "o programa regressa à posição inicial. "
            "Apoia o braço e mantém as mãos afastadas. Continuar?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        state = self.motor_states.get(dxl_id)
        before = self.face_samples.average(window_s=0.5, min_count=4)
        if (
            state is None
            or before is None
            or not self.face_samples.is_stable()
            or abs(state["velocity_deg_s"]) > 1.0
        ):
            self._show_error(
                "O rosto ou o motor deixou de estar estável; inicia o teste novamente."
            )
            return
        current = float(state["position_deg"])
        target = current + test_delta
        raw_target = state["encoder_deg"] + test_delta
        if (
            not minimum <= target <= maximum
            or not -180.0 <= raw_target <= raw_max
        ):
            self._show_error(
                "A posição mudou durante a confirmação; o movimento de teste foi cancelado."
            )
            return
        hold_targets = {}
        for other_id, other_state in self.motor_states.items():
            if other_id == dxl_id:
                continue
            other_position = float(other_state["position_deg"])
            other_minimum, other_maximum = self.motor_limits[other_id]
            if not other_minimum <= other_position <= other_maximum:
                self._show_error(
                    f"ID {other_id} está fora dos limites; não é seguro testar "
                    "outro eixo."
                )
                return
            hold_targets[other_id] = other_position

        self.axis_test_result = None
        self.axis_test_state = {
            "phase": "out",
            "motor_id": dxl_id,
            "start_position_deg": current,
            "target_position_deg": target,
            "delta_deg": test_delta,
            "features_before": before,
            "camera_source": self.camera_source.text().strip(),
            "model_path": self.model_path.text().strip(),
        }
        self.axis_test_status.setText(
            f"ID {dxl_id} em teste. Espera que o motor e o rosto estabilizem."
        )
        for other_id, position in hold_targets.items():
            self.move_requested.emit(other_id, position)
        self.move_requested.emit(dxl_id, target)
        self._refresh_action_buttons()

    @Slot()
    def _complete_axis_test(self) -> None:
        test = self.axis_test_state
        if test is None or test.get("phase") != "out":
            return
        if not self._axis_test_ready():
            self._show_error("Espera que o motor pare e a deteção estabilize.")
            return
        after = self.face_samples.average(window_s=0.5, min_count=4)
        if after is None:
            self._show_error("Ainda não há amostras estáveis do rosto.")
            return

        response_x = (
            after[0] - test["features_before"][0]
        ) / test["delta_deg"]
        response_y = (
            after[1] - test["features_before"][1]
        ) / test["delta_deg"]
        suggested_axis = classify_axis_response(response_x, response_y)
        if suggested_axis == "pan":
            explanation = "resposta predominantemente horizontal"
        elif suggested_axis == "tilt":
            explanation = "resposta predominantemente vertical"
        else:
            explanation = "resposta fraca ou mista; escolhe o eixo manualmente"

        motor_id = test["motor_id"]
        self.axis_test_result = {
            "motor_id": motor_id,
            "response_x_per_degree": response_x,
            "response_y_per_degree": response_y,
            "suggested_axis": suggested_axis,
            "camera_source": test["camera_source"],
            "model_path": test["model_path"],
        }
        self.axis_test_state = {
            "phase": "return",
            "motor_id": motor_id,
            "target_position_deg": test["start_position_deg"],
            "start_position_deg": test["start_position_deg"],
        }
        self.move_requested.emit(motor_id, test["start_position_deg"])
        if suggested_axis is not None:
            self.detected_axis_combo.setCurrentIndex(
                self.detected_axis_combo.findData(suggested_axis)
            )
        self.axis_test_status.setText(
            f"ID {motor_id}: {explanation} "
            f"(ΔX {response_x:+.4f}/°; ΔY {response_y:+.4f}/°). "
            "Confirma ou escolhe o eixo."
        )
        self._refresh_action_buttons()

    @Slot()
    def _cancel_axis_test(self) -> None:
        test = self.axis_test_state
        if test is None:
            return
        if self.motor_connected:
            self.axis_test_result = None
            test["phase"] = "return"
            test["target_position_deg"] = test["start_position_deg"]
            self.move_requested.emit(
                test["motor_id"], test["start_position_deg"]
            )
            self.axis_test_status.setText("Teste cancelado; a regressar à posição inicial.")
        else:
            self.axis_test_state = None
            self.axis_test_result = None
            self.axis_test_status.setText("Teste cancelado.")
        self._refresh_action_buttons()

    @Slot()
    def _assign_tested_axis(self) -> None:
        result = self.axis_test_result
        if result is None:
            return
        if (
            result["camera_source"] != self.camera_source.text().strip()
            or result["model_path"] != self.model_path.text().strip()
        ):
            self.axis_test_result = None
            self.axis_test_status.setText(
                "A câmara mudou durante o teste; repete a identificação."
            )
            self._refresh_action_buttons()
            return
        axis = str(self.detected_axis_combo.currentData())
        motor_id = result["motor_id"]
        other_axis = "tilt" if axis == "pan" else "pan"
        if self.face_tracking[f"{other_axis}_motor_id"] == motor_id:
            self._show_error("Pan e Tilt têm de usar motores diferentes.")
            return
        response = result[f"response_{'x' if axis == 'pan' else 'y'}_per_degree"]
        if abs(response) < AXIS_TEST_MIN_SHIFT / AXIS_TEST_STEP_DEG:
            self._show_error(
                f"ID {motor_id} não move a imagem suficientemente no eixo "
                f"{axis.upper()}; escolhe outro motor ou repete o teste."
            )
            return
        camera_setup = {
            "camera_source": self.camera_source.text().strip(),
            "model_path": self.model_path.text().strip(),
        }
        if (
            self.face_tracking.get("camera_source") is not None
            and (
                self.face_tracking.get("camera_source")
                != camera_setup["camera_source"]
                or self.face_tracking.get("model_path")
                != camera_setup["model_path"]
            )
        ):
            self.face_tracking = dict(DEFAULT_FACE_TRACKING)
        self.face_tracking[f"{axis}_motor_id"] = motor_id
        self.face_tracking[f"{axis}_response_per_degree"] = response
        self.face_tracking.update(camera_setup)
        self.config["face_tracking_2d"] = dict(self.face_tracking)
        self._save_config()
        self.axis_test_result = None
        self.axis_test_status.setText(
            f"Motor ID {motor_id} guardado como {axis.upper()}."
        )
        self._refresh_tracking_assignments()
        self._refresh_action_buttons()

    def _refresh_action_buttons(self) -> None:
        camera_ready = self._camera_is_running()
        face_stable = self.face_samples.is_stable()
        if (
            self.axis_test_state is not None
            and self.axis_test_state.get("phase") == "return"
            and self._axis_test_motor_at_target()
        ):
            self.axis_test_state = None
            if self.axis_test_result is None:
                self.axis_test_status.setText(
                    "Teste cancelado; motor regressou à posição inicial."
                )
            else:
                self.axis_test_status.setText(
                    "Motor regressou à posição inicial. Confirma a atribuição do eixo."
                )
        test_pending = self.axis_test_state is not None
        can_configure = not self.follow_active and not test_pending
        test_result_matches_setup = (
            self.axis_test_result is not None
            and self.axis_test_result["camera_source"]
            == self.camera_source.text().strip()
            and self.axis_test_result["model_path"]
            == self.model_path.text().strip()
        )
        self.axis_test_motor_combo.setEnabled(
            can_configure and self.axis_test_result is None
        )
        self.axis_test_button.setEnabled(
            can_configure and self.axis_test_result is None
            and self.motor_connected and camera_ready and face_stable
        )
        self.axis_test_result_button.setEnabled(
            test_pending
            and self.axis_test_state.get("phase") == "out"
            and self._axis_test_ready()
        )
        self.axis_test_cancel_button.setEnabled(
            test_pending and self.axis_test_state.get("phase") == "out"
        )
        self.detected_axis_combo.setEnabled(
            can_configure and test_result_matches_setup
        )
        self.assign_axis_button.setEnabled(
            can_configure and test_result_matches_setup
        )
        if self.axis_test_result is not None and not test_result_matches_setup:
            self.axis_test_status.setText(
                "A câmara mudou; repete o teste antes de atribuir este motor."
            )
        if test_pending:
            if self.axis_test_state.get("phase") == "return":
                self.axis_test_status.setText(
                    "A regressar à posição inicial; aguarda antes de continuar."
                )
            else:
                self.axis_test_status.setText(
                    "Movimento concluído e rosto estável. Clica em «Registar resposta»."
                    if self._axis_test_ready()
                    else "Teste em curso: espera que o motor e o rosto estabilizem."
                )
        self.follow_button.setText(
            "Parar centragem" if self.follow_active else "Iniciar centragem"
        )
        tracking_ready = (
            self.face_tracking["pan_motor_id"] is not None
            and self.face_tracking["tilt_motor_id"] is not None
            and self.face_tracking["pan_motor_id"]
            != self.face_tracking["tilt_motor_id"]
            and self.face_tracking.get("camera_source")
            == self.camera_source.text().strip()
            and self.face_tracking.get("model_path")
            == self.model_path.text().strip()
        )
        self.follow_button.setEnabled(
            self.follow_active
            or (
                self.motor_connected and camera_ready and face_stable
                and tracking_ready and not test_pending
                and self.axis_test_result is None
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
            self._show_error("Identifica motores distintos para Pan e Tilt.")
            return
        if (
            self.face_tracking.get("camera_source")
            != self.camera_source.text().strip()
            or self.face_tracking.get("model_path")
            != self.model_path.text().strip()
        ):
            self._show_error("A câmara mudou; volta a identificar Pan/Tilt.")
            return
        if pan_id not in self.motor_states or tilt_id not in self.motor_states:
            self._show_error(
                "Um motor Pan/Tilt configurado não foi detetado ao ligar. "
                "Volta a identificar os eixos."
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
        self.axis_test_status.setText(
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
            self.axis_test_status.setText(
                "Rosto perdido: motores Pan/Tilt mantêm a última posição."
            )
            return
        axes = (
            ("pan", error[0]),
            ("tilt", error[1]),
        )
        for axis, axis_error in axes:
            if abs(axis_error) < FOLLOW_DEADBAND:
                continue
            dxl_id = self.face_tracking[f"{axis}_motor_id"]
            response = self.face_tracking[f"{axis}_response_per_degree"]
            if dxl_id is None or response is None or abs(response) < 1e-8:
                self._stop_follow()
                self._show_error(f"Calibração do eixo {axis.upper()} inválida.")
                return
            max_step = FOLLOW_MAX_STEP_DEG
            requested_delta = -FOLLOW_GAIN * axis_error / response
            delta = max(-max_step, min(max_step, requested_delta))
            target = self.follow_targets[dxl_id] + delta
            minimum, maximum = self.motor_limits[dxl_id]
            target = max(minimum, min(maximum, target))
            if abs(target - self.follow_targets[dxl_id]) < 0.03:
                continue
            self.follow_targets[dxl_id] = target
            self.move_requested.emit(dxl_id, target)

    def _stop_follow(self) -> None:
        was_active = self.follow_active
        self.follow_timer.stop()
        self.follow_active = False
        if was_active:
            self.axis_test_status.setText(
                "Centragem parada; motores mantêm a última posição."
            )
        self._refresh_action_buttons()

    @Slot()
    def _toggle_motor_connection(self) -> None:
        if self.follow_active or self.axis_test_state is not None:
            self._show_error("Para seguimento/teste antes de desligar os motores.")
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
            self.axis_test_state = None
            self.axis_test_result = None
        self._refresh_action_buttons()

    @Slot(object)
    def _update_motor_states(self, states) -> None:
        self.motor_states = states
        if states:
            ids = ", ".join(map(str, sorted(states)))
            self.motor_connection_label.setText(f"Motores detetados: {ids}")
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
            if self.axis_test_state is not None:
                self._cancel_axis_test()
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
        if self.axis_test_state is not None:
            self._cancel_axis_test()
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
