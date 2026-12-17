"""Configuração persistente da aplicação (RobMed centragem facial).

Centraliza TODAS as definições num único sítio, carregando-as de um ficheiro
JSON legível e gravando automaticamente cada alteração de forma atómica.

Localização (dados do utilizador, não a pasta do projeto):
  - Linux:   $XDG_DATA_HOME/robotgui/config.json  (fallback ~/.local/share/robotgui)
  - Windows: %LOCALAPPDATA%/robotgui/config.json
  - macOS:   ~/Library/Application Support/robotgui/config.json

Cada campo tem um valor por omissão, um tipo e limites. Valores ausentes ou
inválidos são substituídos por um valor seguro, por isso a aplicação nunca
falha por causa de um ficheiro de configuração corrompido ou editado à mão.
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Callable, Iterable

APP_NAME = "robotgui"


# ---------------------------------------------------------------------- paths
def _data_dir() -> Path:
    if os.name == "nt":
        base = os.environ.get("LOCALAPPDATA")
        if not base:
            base = str(Path.home() / "AppData" / "Local")
        return Path(base) / APP_NAME
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP_NAME
    base = os.environ.get("XDG_DATA_HOME")
    if not base:
        base = str(Path.home() / ".local" / "share")
    return Path(base) / APP_NAME


def config_path() -> Path:
    return _data_dir() / "config.json"


# ------------------------------------------------------------- coercions
# Cada coerção devolve `default` quando o valor bruto é inválido, em vez de
# lançar exceções. Assim a aplicação nunca crasha por causa da configuração.

def _int(value: Any, default: int, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(value, bool):
        return default
    try:
        v = int(value)
    except (TypeError, ValueError):
        return default
    if lo is not None and v < lo:
        return default
    if hi is not None and v > hi:
        return default
    return v


def _float(value: Any, default: float, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(value, bool):
        return default
    try:
        v = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    if lo is not None and v < lo:
        return default
    if hi is not None and v > hi:
        return default
    return v


def _str(value: Any, default: str) -> str:
    if not isinstance(value, str):
        return default
    v = value.strip()
    return v if v else default


def _choice(value: Any, default: int, allowed: tuple[int, ...]) -> int:
    v = _int(value, default)
    return v if v in allowed else default


def _bool(value: Any, default: bool) -> bool:
    return value if isinstance(value, bool) else default


def _default_port() -> str:
    return "COM4" if os.name == "nt" else "/dev/ttyACM0"


# ------------------------------------------------------------------- schema
class Field:
    """Definição de um campo: chave, valor por omissão e coerção segura."""

    __slots__ = ("key", "default", "coerce")

    def __init__(self, key: str, default: Any, coerce: Callable[[Any, Any], Any]):
        self.key = key
        self.default = default
        self.coerce = coerce


def _fields() -> tuple[Field, ...]:
    return (
        # --- definições editáveis na interface ---------------------------
        Field("port", _default_port(), _str),
        Field("baud", 1_000_000, lambda v, d: _choice(v, d, (57600, 115200, 1_000_000))),
        Field("camera_index", 0, lambda v, d: _int(v, d, 0, 9)),
        Field("follow_step_deg", 0.25, lambda v, d: _float(v, d, 0.05, 2.0)),
        Field("follow_kp_deg", 3.0, lambda v, d: _float(v, d, 0.0, 30.0)),
        Field(
            "eye_spacing_target_ratio",
            0.0,
            lambda v, d: _float(v, d, 0.0, 0.8),
        ),
        Field(
            "eye_spacing_deadband_ratio",
            0.005,
            lambda v, d: _float(v, d, 0.001, 0.1),
        ),
        Field("z_enabled", False, _bool),
        Field("z_motor_a_id", 2, lambda v, d: _choice(v, d, (1, 2, 3, 4))),
        Field("z_elbow_dir", 0, lambda v, d: _choice(v, d, (-1, 0, 1))),
        Field("z_motor_b_id", 3, lambda v, d: _choice(v, d, (1, 2, 3, 4))),
        Field("z_shoulder_dir", 0, lambda v, d: _choice(v, d, (-1, 0, 1))),
        Field("z_theta1_offset_rad", 0.0, lambda v, d: _float(v, d, -math.pi, math.pi)),
        Field("z_theta2_offset_rad", 0.0, lambda v, d: _float(v, d, -math.pi, math.pi)),
        Field("z_kin_calibrated", False, _bool),
        Field("z_reach_kp_m", 0.05, lambda v, d: _float(v, d, 0.0, 0.25)),
        Field("z_reach_max_step_m", 0.002, lambda v, d: _float(v, d, 0.0001, 0.01)),
        Field("z_joint_max_step_deg", 0.3, lambda v, d: _float(v, d, 0.05, 2.0)),
        Field("z_soft_limit_deg", 2.0, lambda v, d: _float(v, d, 0.1, 10.0)),
        Field("z_update_period_ms", 500, lambda v, d: _int(v, d, 200, 3000)),
        Field("z_pos_kp", 640, lambda v, d: _int(v, d, 0, 2000)),
        # --- afinação (guardada, editável à mão no JSON) -----------------
        Field("follow_period_ms", 100, lambda v, d: _int(v, d, 20, 2000)),
        Field("follow_deadband", 0.015, lambda v, d: _float(v, d, 0.0, 0.5)),
        Field("manual_step_deg", 2.0, lambda v, d: _float(v, d, 0.05, 30.0)),
        Field("target_x", 0.50, lambda v, d: _float(v, d, 0.0, 1.0)),
        Field("target_y", 0.42, lambda v, d: _float(v, d, 0.0, 1.0)),
        Field("xy_pos_kp", 180, lambda v, d: _int(v, d, 0, 2000)),
        Field("xy_pos_kd", 800, lambda v, d: _int(v, d, 0, 10000)),
        Field("z_pos_kd", 0, lambda v, d: _int(v, d, 0, 10000)),
        Field("watchdog_ms", 1000, lambda v, d: _int(v, d, 0, 65535)),
        Field("pwm_limit_duty", 1.0, lambda v, d: _float(v, d, 0.0, 1.0)),
    )


# ------------------------------------------------------------------- config
class Config:
    """Lê, valida e guarda a configuração. Único ponto de acesso às definições."""

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path is not None else config_path()
        self._fields: dict[str, Field] = {f.key: f for f in _fields()}
        self._values: dict[str, Any] = {f.key: f.default for f in self._fields.values()}
        self.load()

    def load(self) -> None:
        raw: Any = {}
        try:
            if self.path.is_file():
                raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw = {}
        if not isinstance(raw, dict):
            raw = {}
        for key, field in self._fields.items():
            self._values[key] = field.coerce(raw.get(key), field.default)

    def get(self, key: str) -> Any:
        return self._values[key]

    def keys(self) -> tuple[str, ...]:
        """Nomes de todas as definições conhecidas, por ordem do esquema."""
        return tuple(self._fields)

    def reset(self, keys: Iterable[str] | None = None) -> None:
        """Repõe valores por omissão e grava uma única vez.

        Sem ``keys`` repõe todas as definições. Com ``keys`` repõe apenas as
        indicadas, o que permite preservar, por exemplo, a calibração do braço.
        """
        selected = self.keys() if keys is None else tuple(keys)
        for key in selected:
            if key not in self._fields:
                raise KeyError(f"Configuração desconhecida: {key!r}")
        for key in selected:
            self._values[key] = self._fields[key].default
        self.save()

    def __getitem__(self, key: str) -> Any:
        return self._values[key]

    def set(self, key: str, value: Any) -> None:
        """Valida e grava imediatamente. Chaves desconhecidas são rejeitadas."""
        field = self._fields.get(key)
        if field is None:
            raise KeyError(f"Configuração desconhecida: {key!r}")
        self._values[key] = field.coerce(value, self._values[key])
        self.save()

    def save(self) -> None:
        """Escrita atómica: nunca deixa o ficheiro pela metade."""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(
                json.dumps(self._values, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            os.replace(tmp, self.path)
        except OSError:
            # Falha ao gravar não deve impedir a aplicação de funcionar.
            pass

    def as_dict(self) -> dict[str, Any]:
        return dict(self._values)
