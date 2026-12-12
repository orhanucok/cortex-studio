#!/usr/bin/env bash
# Cortex Studio - macOS / Linux launcher. Uses .venv next to this file, else python3 on PATH.
set -euo pipefail
cd "$(dirname "$0")"
PY=python3
[ -x .venv/bin/python ] && PY=.venv/bin/python
if ! "$PY" -c "import universal_brain, streamlit" 2>/dev/null; then
  echo "[!] Packages missing for $PY. Install first:"
  echo "    python3 -m venv .venv && .venv/bin/python -m pip install -e ."
  echo "    .venv/bin/python -m cortex setup"
  exit 1
fi
echo "Cortex Studio: http://localhost:8501  (Ctrl+C to stop)"
exec "$PY" -m cortex studio --port 8501 "$@"
