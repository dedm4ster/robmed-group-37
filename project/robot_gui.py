"""Qt interface for the four-motor face-tracking robot prototype.

Run from this directory after installing requirements-gui.txt:
    python robot_gui.py

The camera/MediaPipe pipeline follows camera_only_codeV3.1.ipynb. This first
version displays tracking landmarks and provides manual motor positioning;
it deliberately does not move the robot automatically from face coordinates.
"""

from __future__ import annotations

import math
import os
import sys
import urllib.request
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
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)
MOTOR_IDS = (1, 2, 3, 4)
SOFT_LIMIT_DEG = 30.0
PROFILE_VELOCITY = 10
PROFILE_ACCELERATION = 5


class CameraWorker(QThread):
    """Capture frames and run the same three-landmark MediaPipe pipeline as V3.1."""

    frame_ready = Signal(QImage)
    status_changed = Signal(str)
    face_metrics = Signal(str)

    def __init__(self, source: str, model_path: str):
        super().__init__()
        self.source = source.strip()
        self.model_path = Path(model_path).expanduser()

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
                    self.face_metrics.emit(
                        "Rosto não detetado — apenas visualização nesta versão"
                    )
                else:
                    for name in ("left_eye", "right_eye", "mouth"):
                        current = points[name]
                        target = desired[name]
                        cv2.circle(frame, current, 6, (0, 255, 0), -1)
                        cv2.circle(frame, target, 7, (0, 0, 255), 2)
                        cv2.line(frame, current, target, (0, 255, 255), 1)

                    eye_mid_x = (points["left_eye"][0] + points["right_eye"][0]) / 2
                    eye_mid_y = (points["left_eye"][1] + points["right_eye"][1]) / 2
                    target_eye_mid_x = (desired["left_eye"][0] + desired["right_eye"][0]) / 2
                    target_eye_mid_y = (desired["left_eye"][1] + desired["right_eye"][1]) / 2
                    error_x = eye_mid_x - target_eye_mid_x
                    error_y = eye_mid_y - target_eye_mid_y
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
            mode = self.bus.read(dxl_id, ADDR["OPERATING_MODE"], 1, signed=False)
            torque = bool(
                self.bus.read(dxl_id, ADDR["TORQUE_ENABLE"], 1, signed=False)
            )
            if mode != MODE["POSITION"]:
                self.bus.set_mode(dxl_id, MODE["POSITION"])
                torque = False

            if not torque:
                self.bus.set_position_gains(dxl_id, kp=180, kd=0)

            self.bus.clear_bus_watchdog(dxl_id)
            self.bus.set_bus_watchdog(dxl_id, 1000)
            self.bus.write(dxl_id, ADDR["PROFILE_VEL"], 4, PROFILE_VELOCITY)
            self.bus.write(dxl_id, ADDR["PROFILE_ACC"], 4, PROFILE_ACCELERATION)
            # Write the goal before enabling torque to reduce unexpected jumps.
            self.bus.command_position(dxl_id, target)
            if not torque:
                self.bus.torque(dxl_id, True)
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
        self.setWindowTitle("RobMed — Câmara e controlo manual")
        self.resize(1400, 900)
        self.camera_worker = None
        self.motor_connected = False
        self.motor_states = {}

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

    def _build_ui(self) -> None:
        central = QWidget()
        root = QVBoxLayout(central)

        warning = QLabel(
            "Protótipo: torque é ativado ao mover um motor. "
            "Apoie mecanicamente o braço; desligar torque pode fazê-lo cair. "
            "O seguimento automático ainda não comanda os motores."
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
        self.refresh_button = QPushButton("Atualizar portas")
        self.refresh_button.clicked.connect(self.refresh_ports)
        self.baud_combo = QComboBox()
        for baud in (57600, 115200, 1_000_000):
            self.baud_combo.addItem(f"{baud:,} baud".replace(",", " "), baud)
        self.baud_combo.setCurrentIndex(2)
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
        self.camera_source = QLineEdit("http://10.251.0.193:81/stream")
        self.camera_source.setPlaceholderText("URL do stream ou índice, p. ex. 0")
        self.model_path = QLineEdit(str(APP_DIR / "face_landmarker.task"))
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
        self.face_status = QLabel("Deteção facial parada")
        self.face_status.setWordWrap(True)
        right_layout.addWidget(self.face_status)

        step_row = QHBoxLayout()
        step_row.addWidget(QLabel("Passo manual:"))
        self.step_control = QDoubleSpinBox()
        self.step_control.setRange(0.1, 10.0)
        self.step_control.setValue(2.0)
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
            panel.move_requested.connect(self.move_requested)
            panel.torque_off_requested.connect(self._confirm_torque_off)
            motor_layout.addWidget(panel)
            self.motor_panels[dxl_id] = panel
        motor_layout.addStretch(1)
        motor_scroll.setWidget(motor_container)
        right_layout.addWidget(motor_scroll, 1)
        content.addWidget(right, 2)
        root.addLayout(content, 1)

        self.status_label = QLabel("Pronto")
        root.addWidget(self.status_label)
        self.setCentralWidget(central)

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

    @Slot()
    def _toggle_motor_connection(self) -> None:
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

    @Slot(object)
    def _update_motor_states(self, states) -> None:
        self.motor_states = states
        for dxl_id, state in states.items():
            self.motor_panels[dxl_id].update_state(state)

    @Slot()
    def _zero_all(self) -> None:
        if not self.motor_connected:
            self._show_error("Ligue aos motores antes de definir os zeros.")
            return
        answer = QMessageBox.question(
            self,
            "Definir zeros",
            "Usar as posições atuais como zero dos quatro motores? "
            "Esta ação não move o robô.",
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.zero_requested.emit()
            for panel in self.motor_panels.values():
                panel.target.setValue(0.0)

    @Slot(int)
    def _confirm_torque_off(self, dxl_id: int) -> None:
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
            self.camera_worker.requestInterruption()
            if not self.camera_worker.wait(5000):
                self._show_error("A câmara ainda não terminou de fechar.")
                return
            self.camera_worker = None
            self.camera_button.setText("Iniciar câmara")
            self.video_label.setText("Pré-visualização parada")
            return

        self.camera_worker = CameraWorker(
            self.camera_source.text(), self.model_path.text()
        )
        self.camera_worker.frame_ready.connect(self._show_frame)
        self.camera_worker.status_changed.connect(self._set_status)
        self.camera_worker.face_metrics.connect(self.face_status.setText)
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

    @Slot(str)
    def _set_status(self, message: str) -> None:
        self.status_label.setText(message)

    @Slot(str)
    def _show_error(self, message: str) -> None:
        self.status_label.setText(message)
        self.status_label.setStyleSheet("color:#b00020;")

    def closeEvent(self, event: QCloseEvent) -> None:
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
