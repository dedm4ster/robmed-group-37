#!/usr/bin/env bash
#
# Cria o ambiente Linux testado para a GUI RobMed.
#
# Uso:
#   ./setup_venv_linux.sh
#   PYTHON_BIN=/caminho/para/python3.11 ./setup_venv_linux.sh
#   VENV_DIR=.venv ./setup_venv_linux.sh
#

set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3.11}"
VENV_DIR="${VENV_DIR:-${PROJECT_DIR}/.venv311}"

if ! command -v "${PYTHON_BIN}" >/dev/null 2>&1; then
    cat >&2 <<EOF
Erro: não encontrei '${PYTHON_BIN}'.
Instala Python 3.11 e volta a executar este script.
No Arch Linux, por exemplo: paru -S python311
EOF
    exit 1
fi

if ! "${PYTHON_BIN}" -c \
    'import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 1)'; then
    echo "Erro: '${PYTHON_BIN}' não é Python 3.11." >&2
    "${PYTHON_BIN}" --version >&2
    exit 1
fi

if [[ -x "${VENV_DIR}/bin/python" ]]; then
    if ! "${VENV_DIR}/bin/python" -c \
        'import sys; sys.exit(0 if sys.version_info[:2] == (3, 11) else 1)'; then
        echo "Erro: ${VENV_DIR} já existe, mas não usa Python 3.11." >&2
        echo "Não foi alterado. Define VENV_DIR para escolher outro destino." >&2
        exit 1
    fi
elif [[ -e "${VENV_DIR}" ]]; then
    echo "Erro: ${VENV_DIR} já existe e não parece ser uma virtualenv." >&2
    echo "Não foi alterado. Define VENV_DIR para escolher outro destino." >&2
    exit 1
else
    "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi

VENV_PYTHON="${VENV_DIR}/bin/python"

"${VENV_PYTHON}" -m pip install --upgrade pip
"${VENV_PYTHON}" -m pip install \
    "PySide6>=6.8" \
    "mediapipe==0.10.21" \
    "opencv-contrib-python==4.11.0.86" \
    "numpy==1.26.4" \
    "dynamixel-sdk>=3.7"
"${VENV_PYTHON}" -m pip check

cat <<EOF

Ambiente pronto: ${VENV_DIR}
Python: $("${VENV_PYTHON}" --version)

Executar a aplicação:
  "${VENV_PYTHON}" "${PROJECT_DIR}/face_centering.py"

Testar apenas a webcam:
  "${VENV_PYTHON}" "${PROJECT_DIR}/camera_preview.py"

EOF
