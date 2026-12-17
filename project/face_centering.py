"""Centragem facial com 4 motores Dynamixel + webcam local (PySide6 simplificado).

Lê a webcam, deteta os olhos com MediaPipe (landmarks 33 e 263) e move os motores
X/Y selecionados para centrar o rosto. Opcionalmente, usa um modelo cinemático
de dois elos para ajustar o alcance Z mantendo a altura da cabeça.

Reutiliza dxl_bus.py para toda a comunicação Dynamixel.
"""

import math
import os
import sys
import time
import urllib.request
from pathlib import Path

from app_config import Config
import robot_kinematics as kin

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

# Mapeamento fixo dos eixos de apontamento (já validado na montagem).
X_MOTOR_ID = 4
X_DIR = -1
Y_MOTOR_ID = 1
Y_DIR = 1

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
    pair_command_result = Signal(object)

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
            z_motor_ids = {
                self.config.get("z_motor_a_id"),
                self.config.get("z_motor_b_id"),
            }
            for dxl_id in self.ids:
                bus.set_mode(dxl_id, MODE["POSITION"])
                is_z = dxl_id in z_motor_ids
                bus.set_position_gains(
                    dxl_id,
                    kp=self.config.get("z_pos_kp" if is_z else "xy_pos_kp"),
                    kd=self.config.get("z_pos_kd" if is_z else "xy_pos_kd"),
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
                f"Ligado a {port} @ {baud} baud; motores: {', '.join(map(str, ids))}; "
                f"Kp/Kd XY={self.config.get('xy_pos_kp')}/"
                f"{self.config.get('xy_pos_kd')}, "
                f"Z={self.config.get('z_pos_kp')}/"
                f"{self.config.get('z_pos_kd')}."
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

            states = self.bus.read_states_with_pwm(self.ids)
            snapshot = {}
            for dxl_id in self.ids:
                position_rad, velocity_rad_s, effort_raw, pwm_raw = states[dxl_id]
                rel = math.degrees(position_rad - self.zero[dxl_id])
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
                    "encoder_rad": position_rad,
                    "velocity_rad_s": velocity_rad_s,
                    "effort_raw": effort_raw,
                    "present_pwm": pwm_raw,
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
        target = self.zero[dxl_id] + math.radians(relative_deg)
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
            message = "Liga os motores primeiro."
            self.error.emit(message)
            self.pair_command_result.emit({"ok": False, "error": message})
            return
        if id_a == id_b or id_a not in self.ids or id_b not in self.ids:
            message = "O par Z tem de conter dois motores distintos e ligados."
            self.error.emit(message)
            self.pair_command_result.emit({"ok": False, "error": message})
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
        watchdog_errors = []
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
            message = f"Falha ao mover par Z: {exc}"
            self.error.emit(message)
            self.pair_command_result.emit({"ok": False, "error": message})
            return
        finally:
            for dxl_id in cleared:
                try:
                    self.bus.set_bus_watchdog(
                        dxl_id,
                        self.config.get("watchdog_ms"),
                    )
                except Exception as exc:
                    message = f"Falha ao rearmar watchdog do ID {dxl_id}: {exc}"
                    watchdog_errors.append(message)
                    self.error.emit(message)

        for dxl_id, was_torque_on in torques.items():
            if not was_torque_on:
                try:
                    self.bus.torque(dxl_id, True)
                except Exception as exc:
                    self.error.emit(f"Falha ao reativar torque do ID {dxl_id}: {exc}")

        readback = {}
        readback_errors = []
        for dxl_id in relatives:
            try:
                goal_tick = self.bus.read(
                    dxl_id,
                    ADDR["GOAL_POSITION"],
                    4,
                    signed=False,
                )
                present_tick = self.bus._rad_to_tick(self.bus.read_position(dxl_id))
                torque_enabled = bool(
                    self.bus.read(
                        dxl_id,
                        ADDR["TORQUE_ENABLE"],
                        1,
                        signed=False,
                    )
                )
                present_pwm = self.bus.read(
                    dxl_id,
                    ADDR["PRESENT_PWM"],
                    2,
                    signed=True,
                )
                effort_raw = self.bus.read(
                    dxl_id,
                    ADDR["PRESENT_EFFORT"],
                    2,
                    signed=True,
                )
                readback[dxl_id] = {
                    "goal_tick": goal_tick,
                    "present_tick": present_tick,
                    "torque": torque_enabled,
                    "present_pwm": present_pwm,
                    "effort_raw": effort_raw,
                }
            except Exception as exc:
                message = f"Falha na leitura de confirmação do ID {dxl_id}: {exc}"
                readback_errors.append(message)
                self.error.emit(message)

        self.pair_command_result.emit(
            {
                "ok": True,
                "goals_deg": relatives,
                "transmitted_goal_ticks": {
                    dxl_id: self.bus._rad_to_tick(goal)
                    for dxl_id, goal in goals.items()
                },
                "watchdog_errors": watchdog_errors,
                "readback": readback,
                "readback_errors": readback_errors,
            }
        )

    @Slot()
    def apply_gains(self) -> None:
        """Rewrite the position P/D gains without changing mode or torque."""
        if self.bus is None:
            self.error.emit("Liga os motores primeiro.")
            return
        z_motor_ids = {
            self.config.get("z_motor_a_id"),
            self.config.get("z_motor_b_id"),
        }
        try:
            for dxl_id in self.ids:
                is_z = dxl_id in z_motor_ids
                self.bus.set_position_gains(
                    dxl_id,
                    kp=self.config.get("z_pos_kp" if is_z else "xy_pos_kp"),
                    kd=self.config.get("z_pos_kd" if is_z else "xy_pos_kd"),
                )
        except Exception as exc:
            self.error.emit(f"Falha ao aplicar os ganhos: {exc}")
            return
        self.status.emit(
            f"Ganhos aplicados: Kp/Kd X/Y={self.config.get('xy_pos_kp')}/"
            f"{self.config.get('xy_pos_kd')}, "
            f"Z={self.config.get('z_pos_kp')}/{self.config.get('z_pos_kd')}."
        )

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
    apply_gains_requested = Signal()

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.setWindowTitle("RobMed — Centragem facial")
        self.resize(1180, 720)

        self.camera_worker = None
        self.motor_connected = False
        self.positions = {}          # id -> posição relativa real (graus)
        self.encoder_positions = {}  # id -> posição atual do encoder (rad)
        self.manual_targets = {}     # id -> alvo manual acumulado (graus)
        self.torque_states = {}      # id -> bool|None
        self.present_pwm = {}        # id -> PWM real (valor raw com sinal)
        self.present_effort = {}     # id -> esforço real (valor raw com sinal)
        self.hw_errors = {}          # id -> int|None
        self.follow_active = False
        self.follow_targets = {}     # id -> alvo relativo (graus)
        self.latest_error = None     # (error_x, error_y) ou None
        self.latest_eye_spacing_ratio = None
        self.last_z_command_at = 0.0
        self.last_z_command_info = "Ainda não foi enviado nenhum objetivo Z."
        self.z_height_ref = None     # altura (m) mantida durante comandos Z
        self._suspend_config_save = False

        self.motor_thread = QThread(self)
        self.motor_worker = MotorWorker(self.config)
        self.motor_worker.moveToThread(self.motor_thread)
        self.connect_requested.connect(self.motor_worker.connect_bus)
        self.disconnect_requested.connect(self.motor_worker.disconnect_bus)
        self.move_requested.connect(self.motor_worker.move_motor)
        self.move_pair_requested.connect(self.motor_worker.move_pair)
        self.apply_gains_requested.connect(self.motor_worker.apply_gains)
        self.motor_worker.connection_changed.connect(self._on_connection)
        self.motor_worker.status.connect(self._set_status)
        self.motor_worker.error.connect(self._show_error)
        self.motor_worker.states_ready.connect(self._on_states)
        self.motor_worker.pair_command_result.connect(self._on_pair_command_result)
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

        assign_box = QGroupBox("Eixos X/Y (mapeamento fixo)")
        assign_layout = QVBoxLayout(assign_box)
        assign_help = QLabel(
            "O pan (X) e o tilt (Y) usam motores e sentidos fixos. Usa os botões "
            "-/+ do controlo manual para confirmar que cada eixo move o rosto no "
            "sentido esperado."
        )
        assign_help.setWordWrap(True)
        assign_layout.addWidget(assign_help)
        assign_layout.addWidget(
            QLabel(f"X (pan): motor ID {X_MOTOR_ID}, sentido {X_DIR:+d}")
        )
        assign_layout.addWidget(
            QLabel(f"Y (tilt): motor ID {Y_MOTOR_ID}, sentido {Y_DIR:+d}")
        )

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

        gains_box = QGroupBox("Ganhos de posição do servo (Dynamixel)")
        gains_layout = QVBoxLayout(gains_box)
        gains_help = QLabel(
            "Kp/Kd do loop de posição dentro de cada motor (valores raw). "
            "São aplicados ao ligar; o botão reenvia-os sem mudar de modo nem "
            "desligar o torque. O Kd amortece o overshoot do movimento, mas "
            "pode agravar o atrito em deslocamentos muito lentos."
        )
        gains_help.setWordWrap(True)
        gains_layout.addWidget(gains_help)

        xy_gains_row = QHBoxLayout()
        xy_gains_row.addWidget(QLabel("Kp X/Y:"))
        self.xy_pos_kp_spin = QSpinBox()
        self.xy_pos_kp_spin.setRange(0, 2000)
        self.xy_pos_kp_spin.setSingleStep(40)
        xy_gains_row.addWidget(self.xy_pos_kp_spin)
        xy_gains_row.addWidget(QLabel("Kd X/Y:"))
        self.xy_pos_kd_spin = QSpinBox()
        self.xy_pos_kd_spin.setRange(0, 10000)
        self.xy_pos_kd_spin.setSingleStep(100)
        xy_gains_row.addWidget(self.xy_pos_kd_spin)
        xy_gains_row.addStretch(1)
        gains_layout.addLayout(xy_gains_row)

        z_gains_row = QHBoxLayout()
        z_gains_row.addWidget(QLabel("Kp Z:"))
        self.z_pos_kp_spin = QSpinBox()
        self.z_pos_kp_spin.setRange(0, 2000)
        self.z_pos_kp_spin.setSingleStep(40)
        z_gains_row.addWidget(self.z_pos_kp_spin)
        z_gains_row.addWidget(QLabel("Kd Z:"))
        self.z_pos_kd_spin = QSpinBox()
        self.z_pos_kd_spin.setRange(0, 10000)
        self.z_pos_kd_spin.setSingleStep(100)
        z_gains_row.addWidget(self.z_pos_kd_spin)
        z_gains_row.addStretch(1)
        gains_layout.addLayout(z_gains_row)

        self.apply_gains_btn = QPushButton("Aplicar ganhos aos motores")
        self.apply_gains_btn.setEnabled(False)
        self.apply_gains_btn.setToolTip(
            "Escreve POS_P/POS_D nos motores ligados sem alterar o modo nem o torque."
        )
        self.apply_gains_btn.clicked.connect(
            lambda _checked=False: self.apply_gains_requested.emit()
        )
        gains_layout.addWidget(self.apply_gains_btn)
        right_layout.addWidget(gains_box)

        distance_box = QGroupBox("Alcance / eixo Z (cinemática de 2 elos)")
        distance_layout = QVBoxLayout(distance_box)
        self.eye_spacing_label = QLabel("Separação dos olhos: —")
        self.eye_spacing_label.setWordWrap(True)
        distance_layout.addWidget(self.eye_spacing_label)
        self.z_control_label = QLabel("Controlo Z: —")
        self.z_control_label.setWordWrap(True)
        distance_layout.addWidget(self.z_control_label)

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
        z_mapping_row.addWidget(QLabel("Cotovelo (11 cm):"))
        self.z_motor_a_combo = self._make_motor_combo()
        self.z_motor_a_dir_combo = self._make_z_dir_combo()
        z_mapping_row.addWidget(self.z_motor_a_combo)
        z_mapping_row.addWidget(self.z_motor_a_dir_combo)
        self.z_motor_a_dir_combo.setToolTip(
            "Escolhe o sinal para que θ do cotovelo seja positivo quando o elo curto "
            "roda para cima relativamente ao elo maior."
        )
        distance_layout.addLayout(z_mapping_row)

        z_mapping_row_b = QHBoxLayout()
        z_mapping_row_b.addWidget(QLabel("Ombro (13 cm):"))
        self.z_motor_b_combo = self._make_motor_combo()
        self.z_motor_b_dir_combo = self._make_z_dir_combo()
        z_mapping_row_b.addWidget(self.z_motor_b_combo)
        z_mapping_row_b.addWidget(self.z_motor_b_dir_combo)
        self.z_motor_b_dir_combo.setToolTip(
            "Escolhe o sinal para que θ do ombro seja positivo quando o elo maior "
            "roda do +Z em direção à vertical."
        )
        distance_layout.addLayout(z_mapping_row_b)

        z_controls_row = QHBoxLayout()
        z_controls_row.addWidget(QLabel("Passo máx. Z:"))
        self.z_reach_step_spin = QDoubleSpinBox()
        self.z_reach_step_spin.setRange(0.1, 10.0)
        self.z_reach_step_spin.setSingleStep(0.5)
        self.z_reach_step_spin.setDecimals(1)
        self.z_reach_step_spin.setSuffix(" mm")
        z_controls_row.addWidget(self.z_reach_step_spin)
        z_controls_row.addStretch(1)
        distance_layout.addLayout(z_controls_row)

        z_joint_step_row = QHBoxLayout()
        z_joint_step_row.addWidget(QLabel("Passo máx. por junta:"))
        self.z_joint_step_spin = QDoubleSpinBox()
        self.z_joint_step_spin.setRange(0.05, 2.0)
        self.z_joint_step_spin.setSingleStep(0.05)
        self.z_joint_step_spin.setDecimals(2)
        self.z_joint_step_spin.setSuffix("°")
        z_joint_step_row.addWidget(self.z_joint_step_spin)
        z_joint_step_row.addStretch(1)
        distance_layout.addLayout(z_joint_step_row)

        z_kp_row = QHBoxLayout()
        z_kp_row.addWidget(QLabel("Ganho P alcance:"))
        self.z_reach_kp_spin = QDoubleSpinBox()
        self.z_reach_kp_spin.setRange(0.0, 250.0)
        self.z_reach_kp_spin.setSingleStep(5.0)
        self.z_reach_kp_spin.setDecimals(1)
        self.z_reach_kp_spin.setSuffix(" mm/erro")
        z_kp_row.addWidget(self.z_reach_kp_spin)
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

        self.z_calibrate_btn = QPushButton("Calibrar zero cinemático")
        self.z_calibrate_btn.setToolTip(
            "Com torque desligado, estenda os dois elos na horizontal ao longo de +Z; "
            "depois ligue os motores e capture esta pose. É a extensão máxima: "
            "para operar, ligue de novo numa pose ligeiramente dobrada."
        )
        self.z_calibrate_btn.clicked.connect(self._calibrate_z_zero)
        distance_layout.addWidget(self.z_calibrate_btn)
        self.z_kinematics_label = QLabel("Cinemática Z: não calibrada")
        self.z_kinematics_label.setWordWrap(True)
        distance_layout.addWidget(self.z_kinematics_label)

        self.z_follow_check = QCheckBox(
            "Controlar alcance Z automaticamente pela separação dos olhos"
        )
        self.z_follow_check.setToolTip(
            "Só ativa depois de calibrar a pose estendida e verificar os sentidos angulares."
        )
        distance_layout.addWidget(self.z_follow_check)
        z_help = QLabel(
            "ID3 é o ombro (13 cm) e ID2 o cotovelo (11 cm). Calibra com o braço "
            "esticado e alinhado com +Z. O controlo converte o erro de separação "
            "dos olhos num pequeno deslocamento de alcance e resolve os ângulos "
            "mantendo a altura atual. Os sentidos definem o sinal angular de cada "
            "junta; usa o jog individual para identificar cada sinal, com passos "
            "pequenos e braço apoiado. O limite "
            "angular é relativo à posição ao ligar. A separação é apenas uma "
            "referência visual, não uma distância métrica."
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
        bottom_row = QHBoxLayout()
        bottom_row.addWidget(self.status_label, 1)
        self.reset_btn = QPushButton("Repor predefinições")
        self.reset_btn.setToolTip(
            "Restaura os valores de fábrica da configuração. No diálogo de "
            "confirmação podes manter a calibração Z."
        )
        self.reset_btn.clicked.connect(self._reset_config)
        bottom_row.addWidget(self.reset_btn)
        root.addLayout(bottom_row)
        self.setCentralWidget(central)

    @staticmethod
    def _make_motor_combo() -> QComboBox:
        combo = QComboBox()
        for dxl_id in MOTOR_IDS:
            combo.addItem(f"Motor ID {dxl_id}", dxl_id)
        return combo

    @staticmethod
    def _make_z_dir_combo() -> QComboBox:
        combo = QComboBox()
        combo.addItem("não configurado", 0)
        combo.addItem("sentido +1", 1)
        combo.addItem("sentido -1", -1)
        combo.setToolTip(
            "Sinal do ângulo geométrico: +1 acompanha θ positivo "
            "(do eixo +Z para cima no ombro)."
        )
        return combo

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
        self.follow_step_spin.setValue(self.config.get("follow_step_deg"))
        self.follow_kp_spin.setValue(self.config.get("follow_kp_deg"))
        self.eye_spacing_target_spin.setValue(
            self.config.get("eye_spacing_target_ratio") * 100.0
        )
        self._set_combo_by_data(self.z_motor_a_combo, self.config.get("z_motor_a_id"))
        self._set_combo_by_data(self.z_motor_a_dir_combo, self.config.get("z_elbow_dir"))
        self._set_combo_by_data(self.z_motor_b_combo, self.config.get("z_motor_b_id"))
        self._set_combo_by_data(self.z_motor_b_dir_combo, self.config.get("z_shoulder_dir"))
        self.z_reach_step_spin.setValue(self.config.get("z_reach_max_step_m") * 1000.0)
        self.z_joint_step_spin.setValue(self.config.get("z_joint_max_step_deg"))
        self.xy_pos_kp_spin.setValue(self.config.get("xy_pos_kp"))
        self.xy_pos_kd_spin.setValue(self.config.get("xy_pos_kd"))
        self.z_pos_kp_spin.setValue(self.config.get("z_pos_kp"))
        self.z_pos_kd_spin.setValue(self.config.get("z_pos_kd"))
        self.z_reach_kp_spin.setValue(self.config.get("z_reach_kp_m") * 1000.0)
        self.z_limit_spin.setValue(self.config.get("z_soft_limit_deg"))
        self.z_follow_check.setChecked(self.config.get("z_enabled"))

    def _connect_config_signals(self) -> None:
        """Guarda automaticamente cada alteração através da abstração Config."""
        self.port_combo.currentIndexChanged.connect(self._save_port)
        self.port_combo.lineEdit().editingFinished.connect(self._save_port)
        self.baud_combo.currentIndexChanged.connect(self._save_baud)
        self.camera_spin.valueChanged.connect(self._save_camera_index)
        self.follow_step_spin.valueChanged.connect(self._save_follow_step)
        self.follow_kp_spin.valueChanged.connect(self._save_follow_kp)
        self.eye_spacing_target_spin.valueChanged.connect(self._save_eye_spacing_target)
        self.xy_pos_kp_spin.valueChanged.connect(self._save_xy_gains)
        self.xy_pos_kd_spin.valueChanged.connect(self._save_xy_gains)
        self.z_motor_a_combo.currentIndexChanged.connect(self._save_z_config)
        self.z_motor_a_dir_combo.currentIndexChanged.connect(self._save_z_config)
        self.z_motor_b_combo.currentIndexChanged.connect(self._save_z_config)
        self.z_motor_b_dir_combo.currentIndexChanged.connect(self._save_z_config)
        self.z_reach_step_spin.valueChanged.connect(self._save_z_config)
        self.z_joint_step_spin.valueChanged.connect(self._save_z_config)
        self.z_pos_kp_spin.valueChanged.connect(self._save_z_config)
        self.z_pos_kd_spin.valueChanged.connect(self._save_z_config)
        self.z_reach_kp_spin.valueChanged.connect(self._save_z_config)
        self.z_limit_spin.valueChanged.connect(self._save_z_config)
        self.z_follow_check.toggled.connect(self._save_z_config)

    def _save_port(self) -> None:
        if self._suspend_config_save:
            return
        text = self.port_combo.currentText().strip()
        if text:
            self.config.set("port", text)

    def _save_baud(self) -> None:
        if self._suspend_config_save:
            return
        data = self.baud_combo.currentData()
        if data is not None:
            self.config.set("baud", int(data))

    def _save_camera_index(self, value: int) -> None:
        if self._suspend_config_save:
            return
        self.config.set("camera_index", int(value))

    def _save_follow_step(self, value: float) -> None:
        if self._suspend_config_save:
            return
        self.config.set("follow_step_deg", float(value))

    def _save_follow_kp(self, value: float) -> None:
        if self._suspend_config_save:
            return
        self.config.set("follow_kp_deg", float(value))

    def _save_xy_gains(self, *_args) -> None:
        if self._suspend_config_save:
            return
        self.config.set("xy_pos_kp", int(self.xy_pos_kp_spin.value()))
        self.config.set("xy_pos_kd", int(self.xy_pos_kd_spin.value()))

    def _save_eye_spacing_target(self, value: float) -> None:
        if self._suspend_config_save:
            return
        self.config.set("eye_spacing_target_ratio", float(value) / 100.0)
        self._update_eye_spacing_label()

    def _reset_keys(self, keep_z: bool) -> tuple[str, ...]:
        """Chaves a repor; ao manter Z, preserva a calibração e o seu mapeamento."""
        keys = self.config.keys()
        if keep_z:
            # Os offsets só fazem sentido com o mapeamento em que foram medidos.
            calibration_keys = {
                "z_motor_a_id",
                "z_elbow_dir",
                "z_motor_b_id",
                "z_shoulder_dir",
                "z_kin_calibrated",
                "z_theta1_offset_rad",
                "z_theta2_offset_rad",
            }
            keys = tuple(key for key in keys if key not in calibration_keys)
        return keys

    @Slot()
    def _reset_config(self) -> None:
        """Repõe as definições por omissão, com confirmação do utilizador."""
        if self.follow_active:
            self._show_error("Para a centragem antes de repor as predefinições.")
            return

        keep_z_check = QCheckBox("Manter a calibração e o mapeamento Z")
        keep_z_check.setToolTip(
            "Marcado: preserva o zero cinemático e os IDs/sentidos das juntas Z "
            "de que ele depende. Desmarcado: o Z volta a ficar por calibrar, "
            "como numa instalação nova."
        )
        connected_note = (
            "\n\nOs motores estão ligados: porto, baud, mapeamento e ganhos só "
            "produzem efeito na próxima ligação. Nenhum movimento é enviado agora."
            if self.motor_connected
            else ""
        )
        dialog = QMessageBox(self)
        dialog.setWindowTitle("Repor predefinições")
        dialog.setIcon(QMessageBox.Icon.Warning)
        dialog.setText(
            "Restaurar os valores de fábrica da configuração?\n\n"
            "São repostos: porto, baud, câmara, IDs e sentidos das juntas Z "
            "(salvo se manteres a calibração), ganhos, passos, banda morta, "
            "limites, alvo dos olhos, watchdog e limite PWM."
            + connected_note
        )
        dialog.setCheckBox(keep_z_check)
        dialog.setStandardButtons(
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        dialog.setDefaultButton(QMessageBox.StandardButton.No)
        if dialog.exec() != QMessageBox.StandardButton.Yes:
            self._set_status("Reposição cancelada; configuração mantida.")
            return

        keys = self._reset_keys(keep_z_check.isChecked())

        # O índice da câmara só é lido ao arrancar a thread; parar evita que a
        # interface fique a mostrar uma câmara diferente da configurada.
        camera_was_running = (
            self.camera_worker is not None and self.camera_worker.isRunning()
        )
        if camera_was_running:
            self._toggle_camera()

        self._suspend_config_save = True
        try:
            self.config.reset(keys)
            self._apply_config()
        finally:
            self._suspend_config_save = False

        self.manual_targets.clear()
        self.follow_targets.clear()
        self.last_z_command_at = 0.0
        self.last_z_command_info = "Ainda não foi enviado nenhum objetivo Z."
        self.z_height_ref = None
        self._update_z_kinematics_label()
        self._update_eye_spacing_label()
        self._update_z_control_label()
        self._refresh_buttons()

        suffix = ""
        if camera_was_running:
            suffix += " A câmara foi parada; inicia-a novamente para usar o novo índice."
        if self.motor_connected:
            suffix += " Desliga e volta a ligar os motores para aplicar porto/ganhos."
        self._set_status("Predefinições repostas." + suffix)

    @Slot()
    def _calibrate_z_zero(self) -> None:
        if self.follow_active:
            self._show_error("Para a centragem antes de calibrar o zero Z.")
            return
        if not self.motor_connected:
            self._show_error("Liga os motores antes de calibrar o zero Z.")
            return

        shoulder_id, elbow_id = self._z_joint_ids()
        missing = [i for i in (shoulder_id, elbow_id) if i not in self.encoder_positions]
        if missing:
            self._show_error(f"Motor(es) Z sem leitura: {', '.join(map(str, missing))}.")
            return
        if any(self.torque_states.get(i) is not True for i in (shoulder_id, elbow_id)):
            self._show_error("Confirma torque ON nos dois motores Z antes de guardar o zero.")
            return
        shoulder_dir, elbow_dir = self._z_joint_directions()
        if shoulder_dir not in (-1, 1) or elbow_dir not in (-1, 1):
            self._show_error("Escolhe o sentido angular de cada junta antes de calibrar.")
            return

        was_calibrated = self.config.get("z_kin_calibrated")
        title = "Regravar zero cinemático" if was_calibrated else "Calibrar zero cinemático"
        regravar_text = (
            "Isto vai substituir o zero guardado anteriormente. "
            if was_calibrated
            else ""
        )
        answer = QMessageBox.warning(
            self,
            title,
            regravar_text
            + "Esta calibração assume os dois elos estendidos e alinhados com +Z "
            "(horizontal, na direção da pessoa), definindo θ ombro = θ cotovelo = 0. "
            "Coloca o braço nessa pose com o torque desligado, volta a ligar os "
            "motores e confirma apenas se a pose está correta. A calibração não "
            "move os motores. Esta pose está na extensão máxima; depois de calibrar, "
            "desliga e coloca o braço numa pose ligeiramente dobrada antes de o "
            "voltar a ligar, para haver margem de movimento em +Z e -Z.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            self._set_status("Calibração cancelada; o zero anterior foi mantido.")
            return

        self._save_z_config()
        self.config.set(
            "z_theta1_offset_rad",
            shoulder_dir * self.encoder_positions[shoulder_id],
        )
        self.config.set(
            "z_theta2_offset_rad",
            elbow_dir * self.encoder_positions[elbow_id],
        )
        self.config.set("z_kin_calibrated", True)
        self.z_height_ref = None
        self._update_z_kinematics_label()
        self._refresh_buttons()
        action = "regravado" if was_calibrated else "calibrado"
        message = (
            f"Zero cinemático {action}.\n\n"
            f"Offset ombro: {math.degrees(self.config.get('z_theta1_offset_rad')):+.2f}°\n"
            f"Offset cotovelo: {math.degrees(self.config.get('z_theta2_offset_rad')):+.2f}°\n\n"
            "A calibração não move os motores. Confirma os sentidos com movimentos "
            "individuais pequenos antes do seguimento Z."
        )
        self._set_status(f"Zero cinemático Z {action}.")
        QMessageBox.information(self, "Zero cinemático guardado", message)

    def _save_z_config(self, *_args) -> None:
        if self._suspend_config_save:
            return
        old_kinematic_mapping = (
            self.config.get("z_motor_a_id"),
            self.config.get("z_elbow_dir"),
            self.config.get("z_motor_b_id"),
            self.config.get("z_shoulder_dir"),
        )
        values = (
            ("z_motor_a_id", int(self.z_motor_a_combo.currentData())),
            ("z_elbow_dir", int(self.z_motor_a_dir_combo.currentData())),
            ("z_motor_b_id", int(self.z_motor_b_combo.currentData())),
            ("z_shoulder_dir", int(self.z_motor_b_dir_combo.currentData())),
            ("z_reach_max_step_m", float(self.z_reach_step_spin.value()) / 1000.0),
            ("z_joint_max_step_deg", float(self.z_joint_step_spin.value())),
            ("z_pos_kp", int(self.z_pos_kp_spin.value())),
            ("z_pos_kd", int(self.z_pos_kd_spin.value())),
            ("z_reach_kp_m", float(self.z_reach_kp_spin.value()) / 1000.0),
            ("z_soft_limit_deg", float(self.z_limit_spin.value())),
            ("z_enabled", self.z_follow_check.isChecked()),
        )
        for key, value in values:
            self.config.set(key, value)
        new_kinematic_mapping = (
            int(self.z_motor_a_combo.currentData()),
            int(self.z_motor_a_dir_combo.currentData()),
            int(self.z_motor_b_combo.currentData()),
            int(self.z_motor_b_dir_combo.currentData()),
        )
        if (
            old_kinematic_mapping != new_kinematic_mapping
            and self.config.get("z_kin_calibrated")
        ):
            self.config.set("z_kin_calibrated", False)
        self._update_z_kinematics_label()
        self._refresh_buttons()

    @Slot()
    def _capture_eye_spacing_target(self) -> None:
        if self.latest_eye_spacing_ratio is None:
            self._show_error("Não há rosto visível para definir a referência visual Z.")
            return
        self.eye_spacing_target_spin.setValue(self.latest_eye_spacing_ratio * 100.0)
        self._set_status("Referência de separação dos olhos guardada.")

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
        self._update_z_control_label()

    def _update_z_control_label(self) -> None:
        if not hasattr(self, "z_control_label"):
            return
        if self.latest_eye_spacing_ratio is None:
            self.z_control_label.setText(
                f"Controlo Z: sem rosto detetado. Último: {self.last_z_command_info}"
            )
            return

        error = (
            self.config.get("eye_spacing_target_ratio")
            - self.latest_eye_spacing_ratio
        )
        deadband = self.config.get("eye_spacing_deadband_ratio")
        if abs(error) <= deadband:
            requested_m = 0.0
        else:
            error_outside_deadband = error - math.copysign(deadband, error)
            max_step = self.config.get("z_reach_max_step_m")
            requested_m = max(
                -max_step,
                min(max_step, self.config.get("z_reach_kp_m") * error_outside_deadband),
            )
        if not self.z_follow_check.isChecked():
            state = "automático Z desligado"
        elif not self.follow_active:
            state = "centragem inativa"
        elif abs(error) <= deadband:
            state = "dentro da banda morta"
        else:
            update_period = self.config.get("z_update_period_ms") / 1000.0
            remaining = update_period - (time.monotonic() - self.last_z_command_at)
            state = (
                f"aguarda {remaining:.2f} s"
                if remaining > 0
                else "pronto para atualizar"
            )
        self.z_control_label.setText(
            f"Erro Z (alvo−atual): {error * 100:+.2f}% | "
            f"pedido P: {requested_m * 1000:+.2f} mm/atualização | "
            f"{state} | último: {self.last_z_command_info}"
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
        self.z_height_ref = None
        self.connect_btn.setEnabled(True)
        self.connect_btn.setText("Desligar motores" if connected else "Ligar motores")
        self.bus_label.setText("Barramento ligado" if connected else "Motores desligados")
        if not connected:
            self._stop_follow()
            self.positions = {}
            self.encoder_positions = {}
            self.manual_targets = {}
            self.follow_targets = {}
            self.torque_states = {}
            self.present_pwm = {}
            self.present_effort = {}
            self.hw_errors = {}
        self._update_z_kinematics_label()
        self._refresh_buttons()

    @Slot(object)
    def _on_states(self, states: dict) -> None:
        self.positions = {dxl_id: d["position_deg"] for dxl_id, d in states.items()}
        self.encoder_positions = {dxl_id: d["encoder_rad"] for dxl_id, d in states.items()}
        self.torque_states = {dxl_id: d["torque"] for dxl_id, d in states.items()}
        self.present_pwm = {dxl_id: d["present_pwm"] for dxl_id, d in states.items()}
        self.present_effort = {
            dxl_id: d["effort_raw"] for dxl_id, d in states.items()
        }
        self.hw_errors = {dxl_id: d["hw_error"] for dxl_id, d in states.items()}
        self._update_motor_labels()
        self._update_z_kinematics_label()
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
            if dxl_id in (
                int(self.z_motor_a_combo.currentData()),
                int(self.z_motor_b_combo.currentData()),
            ):
                pwm = self.present_pwm.get(dxl_id)
                effort = self.present_effort.get(dxl_id)
                if pwm is not None:
                    parts.append(f"PWM {pwm:+d}/885")
                if effort is not None:
                    parts.append(f"esforço raw {effort:+d}")
            label.setText("  ".join(parts))

    def _z_joint_ids(self) -> tuple[int, int]:
        """Return (shoulder ID3-side, elbow ID2-side) from the Z mapping."""
        return (
            int(self.z_motor_b_combo.currentData()),
            int(self.z_motor_a_combo.currentData()),
        )

    def _z_joint_directions(self) -> tuple[int, int]:
        """Return geometric signs (shoulder, elbow)."""
        return (
            int(self.z_motor_b_dir_combo.currentData()),
            int(self.z_motor_a_dir_combo.currentData()),
        )

    def _z_kinematic_angles(self) -> tuple[float, float] | None:
        shoulder_id, elbow_id = self._z_joint_ids()
        if (
            not self.config.get("z_kin_calibrated")
            or shoulder_id not in self.encoder_positions
            or elbow_id not in self.encoder_positions
        ):
            return None
        shoulder_dir, elbow_dir = self._z_joint_directions()
        theta1 = (
            shoulder_dir * self.encoder_positions[shoulder_id]
            - self.config.get("z_theta1_offset_rad")
        )
        theta2 = (
            elbow_dir * self.encoder_positions[elbow_id]
            - self.config.get("z_theta2_offset_rad")
        )
        return kin.wrap_angle(theta1), kin.wrap_angle(theta2)

    def _z_angles_for_targets(
        self,
        angles: tuple[float, float],
        shoulder_id: int,
        elbow_id: int,
        shoulder_target_deg: float,
        elbow_target_deg: float,
    ) -> tuple[float, float]:
        """Estimate the Z pose represented by relative motor targets."""
        shoulder_delta = shoulder_target_deg - self.positions[shoulder_id]
        elbow_delta = elbow_target_deg - self.positions[elbow_id]
        shoulder_dir, elbow_dir = self._z_joint_directions()
        return (
            kin.wrap_angle(
                angles[0] + shoulder_dir * math.radians(shoulder_delta)
            ),
            kin.wrap_angle(
                angles[1] + elbow_dir * math.radians(elbow_delta)
            ),
        )

    def _update_z_kinematics_label(self) -> None:
        if not hasattr(self, "z_kinematics_label"):
            return
        angles = self._z_kinematic_angles()
        if angles is None:
            self.z_kinematics_label.setText("Cinemática Z: não calibrada / motores indisponíveis")
            return
        reach, height = kin.forward(*angles)
        authority = kin.authority_mm_per_deg(*angles)
        self.z_kinematics_label.setText(
            f"Ângulos: ombro {math.degrees(angles[0]):+.1f}° | "
            f"cotovelo {math.degrees(angles[1]):+.1f}°; "
            f"alcance Z {reach * 1000:.1f} mm, altura {height * 1000:.1f} mm; "
            f"autoridade {authority:.2f} mm/°"
        )

    def _relative_limits_deg(self, dxl_id: int) -> tuple[float, float] | None:
        """Full single-turn travel in degrees relative to the connection zero."""
        enc = self.encoder_positions.get(dxl_id)
        rel = self.positions.get(dxl_id)
        if enc is None or rel is None:
            return None
        eps = 2 * math.pi / 4096
        lo = rel + math.degrees(-math.pi + eps - enc)
        hi = rel + math.degrees(math.pi - eps - enc)
        return lo, hi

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
        step = self.config.get("manual_step_deg")
        limits = self._relative_limits_deg(dxl_id)
        if limits is None:
            self._show_error(f"Sem leitura do encoder do ID {dxl_id}.")
            return
        lo, hi = limits
        target = max(lo, min(hi, base + direction * step))
        if abs(target - base) < 1e-6:
            self._set_status(
                f"ID {dxl_id}: limite single-turn atingido ({lo:+.1f}° a {hi:+.1f}°)."
            )
            return
        self.manual_targets[dxl_id] = target
        if dxl_id in self._z_joint_ids():
            self.z_height_ref = None
        self.move_requested.emit(dxl_id, target)
        self._set_status(f"ID {dxl_id}: alvo {target:+.1f}° relativo ao zero.")
        self._update_motor_labels()

    def _z_config_error(self, require_target: bool = False) -> str | None:
        motor_a = int(self.z_motor_a_combo.currentData())
        motor_b = int(self.z_motor_b_combo.currentData())
        dir_a = int(self.z_motor_a_dir_combo.currentData())
        dir_b = int(self.z_motor_b_dir_combo.currentData())

        if motor_a == motor_b:
            return "Os dois motores configurados para Z têm de ser diferentes."
        if motor_a in (X_MOTOR_ID, Y_MOTOR_ID) or motor_b in (X_MOTOR_ID, Y_MOTOR_ID):
            return "Os motores Z têm de ser distintos dos motores X e Y."
        if dir_a == 0 or dir_b == 0:
            return "Configure o sentido angular das duas juntas."
        if self.motor_connected and (
            motor_a not in self.positions or motor_b not in self.positions
        ):
            return "Um dos motores Z não foi detetado no barramento."
        if not self.config.get("z_kin_calibrated"):
            return "Calibre o zero cinemático com o braço estendido e alinhado com +Z."
        if require_target and self.config.get("eye_spacing_target_ratio") <= 0:
            return "Defina primeiro a separação-alvo dos olhos."
        return None

    def _move_z_reach_delta(self, delta_z_m: float, during_follow: bool) -> bool:
        """Command a differential-IK step for a small +Z reach change.

        Solves J(theta) * dtheta = [delta_z, height_error] at the commanded pose,
        then scales the step analytically to satisfy joint, soft and lag limits.
        """
        error = self._z_config_error()
        if error:
            self.last_z_command_info = f"bloqueado: {error}"
            self._update_z_control_label()
            self._show_error(error)
            return False

        shoulder_id, elbow_id = self._z_joint_ids()
        shoulder_dir, elbow_dir = self._z_joint_directions()
        angles = self._z_kinematic_angles()
        if angles is None:
            self.last_z_command_info = "bloqueado: leituras dos encoders indisponíveis"
            self._update_z_control_label()
            self._show_error("Sem leituras dos encoders para resolver a cinemática Z.")
            return False
        if shoulder_id not in self.positions or elbow_id not in self.positions:
            self.last_z_command_info = "bloqueado: posição atual das juntas indisponível"
            self._update_z_control_label()
            self._show_error("Posição atual de uma das juntas Z indisponível.")
            return False

        targets = self.follow_targets if during_follow else self.manual_targets
        limit = float(self.z_limit_spin.value())
        current_shoulder_deg = self.positions[shoulder_id]
        current_elbow_deg = self.positions[elbow_id]
        base_shoulder_deg = targets.get(shoulder_id, current_shoulder_deg)
        base_elbow_deg = targets.get(elbow_id, current_elbow_deg)
        max_command_lag_deg = min(3.0, limit)

        # Continue from the last commanded pose, not the latest encoder pose.
        # This lets small commands build enough to overcome stiction. Bound the
        # command/encoder gap so a jammed motor cannot accumulate an unsafe jump.
        commanded_angles = self._z_angles_for_targets(
            angles,
            shoulder_id,
            elbow_id,
            base_shoulder_deg,
            base_elbow_deg,
        )
        current_reach, current_height = kin.forward(*commanded_angles)
        if self.z_height_ref is None:
            self.z_height_ref = current_height
        height_error = self.z_height_ref - current_height
        if (
            delta_z_m > 0
            and current_reach >= kin.L1 + kin.L2 - 1e-5
        ):
            self.last_z_command_info = (
                f"sem movimento: extensão máxima do modelo "
                f"({(kin.L1 + kin.L2) * 1000:.0f} mm)"
            )
            self._set_status(
                "Z: alcance máximo do modelo atingido; só é possível recuar desta pose."
            )
            self._update_z_control_label()
            return False

        step = kin.differential_step(
            commanded_angles[0],
            commanded_angles[1],
            delta_z_m,
            height_error,
        )
        if step is None:
            self.last_z_command_info = (
                "sem movimento: braço quase estendido (autoridade Z insuficiente)"
            )
            self._set_status(
                "Z sem autoridade: dobra ligeiramente o braço para recuperar alcance."
            )
            self._update_z_control_label()
            return False
        dtheta1, dtheta2 = step

        joint_step_limit = self.config.get("z_joint_max_step_deg")
        changes = {
            shoulder_id: shoulder_dir * math.degrees(dtheta1),
            elbow_id: elbow_dir * math.degrees(dtheta2),
        }
        bases = {shoulder_id: base_shoulder_deg, elbow_id: base_elbow_deg}
        currents = {shoulder_id: current_shoulder_deg, elbow_id: current_elbow_deg}

        alpha = 1.0
        binding = None

        # Joint step limit.
        for sid, change in changes.items():
            if abs(change) > 1e-12:
                fraction = joint_step_limit / abs(change)
                if fraction < alpha:
                    alpha = fraction
                    binding = "junta"

        # Soft limit and single-turn seam margins.
        for sid, change in changes.items():
            lo, hi = -limit, limit
            seam_limits = self._relative_limits_deg(sid)
            if seam_limits is not None:
                lo = max(lo, seam_limits[0])
                hi = min(hi, seam_limits[1])
            base = bases[sid]
            if change > 0:
                fraction = (hi - base) / change
            elif change < 0:
                fraction = (lo - base) / change
            else:
                fraction = 1.0
            if fraction < alpha:
                alpha = fraction
                binding = "limite"

        # Command/encoder lag limit.
        for sid, change in changes.items():
            lag = bases[sid] - currents[sid]
            if change > 0:
                fraction = (max_command_lag_deg - lag) / change
            elif change < 0:
                fraction = (max_command_lag_deg + lag) / (-change)
            else:
                fraction = 1.0
            if fraction < alpha:
                alpha = fraction
                binding = "lag"

        alpha = max(0.0, min(1.0, alpha))
        if alpha <= 1e-4:
            lags = {
                sid: bases[sid] - currents[sid]
                for sid in (shoulder_id, elbow_id)
            }
            if binding == "lag" or any(
                abs(lag) >= max_command_lag_deg - 1e-6 for lag in lags.values()
            ):
                self.last_z_command_info = (
                    "à espera dos encoders: atraso máximo de "
                    f"{max_command_lag_deg:.1f}° atingido "
                    f"(ID{shoulder_id} {lags[shoulder_id]:+.2f}° / "
                    f"ID{elbow_id} {lags[elbow_id]:+.2f}°)"
                )
                self._set_status(
                    "Z aguarda resposta dos motores; não está a acumular mais objetivo."
                )
            else:
                authority = kin.authority_mm_per_deg(*commanded_angles)
                self.last_z_command_info = (
                    f"sem movimento: limite angular/workspace "
                    f"(pedido {delta_z_m * 1000:+.2f} mm, "
                    f"autoridade {authority:.2f} mm/°)"
                )
                self._set_status(
                    "Z sem movimento possível: limite angular ou alvo fora do alcance."
                )
            self._update_z_control_label()
            return False

        shoulder_target = base_shoulder_deg + alpha * changes[shoulder_id]
        elbow_target = base_elbow_deg + alpha * changes[elbow_id]
        targets[shoulder_id] = shoulder_target
        targets[elbow_id] = elbow_target
        self.move_pair_requested.emit(
            shoulder_id,
            shoulder_target,
            elbow_id,
            elbow_target,
        )
        new_angles = (
            kin.wrap_angle(commanded_angles[0] + alpha * dtheta1),
            kin.wrap_angle(commanded_angles[1] + alpha * dtheta2),
        )
        new_reach, _ = kin.forward(*new_angles)
        actual_delta_z_m = new_reach - current_reach
        authority = kin.authority_mm_per_deg(*commanded_angles)
        if alpha < 0.999:
            suffix = f" (limitado por {binding})" if binding else ""
            self.last_z_command_info = (
                f"pedido limitado a {actual_delta_z_m * 1000:+.2f} mm{suffix}; "
                f"objetivos ID{shoulder_id} {shoulder_target:+.2f}° / "
                f"ID{elbow_id} {elbow_target:+.2f}°; à espera do barramento"
            )
        else:
            self.last_z_command_info = (
                f"pedido {actual_delta_z_m * 1000:+.2f} mm "
                f"({authority:.2f} mm/°); "
                f"objetivos ID{shoulder_id} {shoulder_target:+.2f}° / "
                f"ID{elbow_id} {elbow_target:+.2f}°; à espera do barramento"
            )
        self.last_z_command_at = time.monotonic()
        self._update_motor_labels()
        self._update_z_control_label()
        return True

    @Slot(object)
    def _on_pair_command_result(self, result: dict) -> None:
        if not result.get("ok"):
            self.last_z_command_info = f"ESCRITA FALHOU: {result.get('error', 'erro desconhecido')}"
            self._show_error(self.last_z_command_info)
            self._update_z_control_label()
            return
        goals = result["goals_deg"]
        transmitted_ticks = result["transmitted_goal_ticks"]
        readback = result.get("readback", {})
        reports = []
        for dxl_id, goal in sorted(goals.items()):
            state = readback.get(dxl_id)
            if state is None:
                reports.append(
                    f"ID{dxl_id} alvo {goal:+.2f}° ({transmitted_ticks[dxl_id]} ticks), "
                    "sem leitura de confirmação"
                )
                continue
            goal_match = state["goal_tick"] == transmitted_ticks[dxl_id]
            reports.append(
                f"ID{dxl_id} alvo {goal:+.2f}°; "
                f"GOAL {state['goal_tick']} "
                f"({'igual à transmissão' if goal_match else 'DIFERE da transmissão'}); "
                f"PRESENT {state['present_tick']} ticks; "
                f"torque {'ON' if state['torque'] else 'OFF'}; "
                f"PWM {state['present_pwm']:+d}/885; "
                f"esforço raw {state['effort_raw']:+d}"
            )
        self.last_z_command_info = "Sync Write transmitido; " + " | ".join(reports)
        watchdog_errors = result.get("watchdog_errors", ())
        if watchdog_errors:
            self.last_z_command_info += "; " + "; ".join(watchdog_errors)
        readback_errors = result.get("readback_errors", ())
        if readback_errors:
            self.last_z_command_info += "; " + "; ".join(readback_errors)
        self._update_z_control_label()

    def _jog_z(self, direction: int) -> None:
        if not self.motor_connected:
            self._show_error("Liga os motores primeiro.")
            return
        if self.follow_active:
            self._show_error("Para a centragem antes de testar Z manualmente.")
            return
        delta_z = direction * self.config.get("z_reach_max_step_m")
        if self._move_z_reach_delta(delta_z, during_follow=False):
            direction_text = "aproxima" if direction > 0 else "afasta"
            self._set_status(
                f"Comando Z para {direction_text}, com a altura mantida pela cinemática."
            )

    # ---------------------------------------------------------------- follow
    def _toggle_follow(self) -> None:
        if self.follow_active:
            self._stop_follow()
            return
        if not self.motor_connected or not (self.camera_worker and self.camera_worker.isRunning()):
            self._show_error("Liga os motores e a câmara primeiro.")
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
            X_MOTOR_ID: self.manual_targets.get(
                X_MOTOR_ID, self.positions.get(X_MOTOR_ID, 0.0)
            ),
            Y_MOTOR_ID: self.manual_targets.get(
                Y_MOTOR_ID, self.positions.get(Y_MOTOR_ID, 0.0)
            ),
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
        self.z_height_ref = None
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

        for dxl_id, axis_error, direction in (
            (X_MOTOR_ID, error_x, X_DIR),
            (Y_MOTOR_ID, error_y, Y_DIR),
        ):
            if abs(axis_error) <= deadband:
                continue
            error_outside_deadband = axis_error - math.copysign(deadband, axis_error)
            delta = max(-max_step, min(max_step, direction * kp * error_outside_deadband))
            previous = self.follow_targets[dxl_id]
            target = previous + delta
            limits = self._relative_limits_deg(dxl_id)
            if limits is not None:
                target = max(limits[0], min(limits[1], target))
            if abs(target - previous) < 1e-6:
                continue
            self.follow_targets[dxl_id] = target
            self.move_requested.emit(dxl_id, target)

        if self.z_follow_check.isChecked() and self.latest_eye_spacing_ratio is not None:
            target_spacing = self.config.get("eye_spacing_target_ratio")
            spacing_error = target_spacing - self.latest_eye_spacing_ratio
            z_deadband = self.config.get("eye_spacing_deadband_ratio")
            update_period = self.config.get("z_update_period_ms") / 1000.0
            elapsed = time.monotonic() - self.last_z_command_at
            if abs(spacing_error) > z_deadband and elapsed >= update_period:
                # Eye spacing abaixo do alvo: rosto demasiado longe -> aproximar.
                error_outside_deadband = spacing_error - math.copysign(
                    z_deadband,
                    spacing_error,
                )
                max_step_m = self.config.get("z_reach_max_step_m")
                delta_z_m = max(
                    -max_step_m,
                    min(max_step_m, self.config.get("z_reach_kp_m") * error_outside_deadband),
                )
                self._move_z_reach_delta(delta_z_m, during_follow=True)
        self._update_z_control_label()

    def _stop_follow(self) -> None:
        self.follow_timer.stop()
        self.follow_active = False
        self.manual_targets.update(self.follow_targets)
        self.z_height_ref = None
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
            and self._z_config_error() is None
        )
        self.z_retract_btn.setEnabled(z_manual_enabled)
        self.z_approach_btn.setEnabled(z_manual_enabled)

        shoulder_id, elbow_id = self._z_joint_ids()
        self.z_calibrate_btn.setEnabled(
            self.motor_connected
            and not self.follow_active
            and all(sign in (-1, 1) for sign in self._z_joint_directions())
            and shoulder_id in self.positions
            and elbow_id in self.positions
            and all(self.torque_states.get(i) is True for i in (shoulder_id, elbow_id))
        )
        self.z_calibrate_btn.setText(
            "Regravar zero cinemático"
            if self.config.get("z_kin_calibrated")
            else "Calibrar zero cinemático"
        )

        z_follow_valid = (
            not self.z_follow_check.isChecked()
            or self._z_config_error(require_target=True) is None
        )
        can_follow = (
            self.motor_connected
            and camera_running
            and has_face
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
            self.z_motor_b_combo,
            self.z_motor_b_dir_combo,
            self.z_reach_step_spin,
            self.z_joint_step_spin,
            self.z_reach_kp_spin,
            self.z_limit_spin,
        )
        for widget in z_config_widgets:
            widget.setEnabled(not self.follow_active)
        self.z_follow_check.setEnabled(not self.follow_active)

        self.apply_gains_btn.setEnabled(
            self.motor_connected and not self.follow_active
        )
        self.reset_btn.setEnabled(not self.follow_active)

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
