#!/usr/bin/env bash
# Install the Python packages of exl3 mode (PyTorch and ROCm, several GB) into
# golem's data folder. RDNA3 Navi 31 (gfx1100) and Python 3.14 only.
set -euo pipefail
cd "$(dirname "$0")/.."

# golem opens this library itself; some systems package it apart from python3.14.
python3.14 -c 'import ctypes; ctypes.CDLL("libpython3.14.so.1.0")'
env="${GOLEM_DATA_DIR:-$HOME/.local/share/golem}/exl3-env"
python3.14 -m venv "$env"
"$env/bin/python" -m pip install --no-deps -r engine/exl3-requirements.txt
HIP_VISIBLE_DEVICES=-1 PYTHONPATH="$PWD/vendor/exllamav3" "$env/bin/python" -c '
import exllamav3, torch
from exllamav3.ext import exllamav3_ext
print("exl3 environment ready: torch", torch.__version__, "with", exllamav3.__file__)'
