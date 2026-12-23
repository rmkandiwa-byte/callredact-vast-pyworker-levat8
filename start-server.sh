#!/usr/bin/env bash
set -euo pipefail

# Vast PyWorker listens on WORKER_PORT. The Serverless template exposes 3000/TCP.
# Keep the model backend private on 127.0.0.1:18000; worker.py proxies /transcribe to it.
export WORKER_PORT="${WORKER_PORT:-3000}"

ROOT="$(cd "$(dirname "$0")" && pwd)"
LOG=/var/log/fpbx-stt-model.log
PYDEPS="$ROOT/.pyworker-deps"
mkdir -p /var/log
: > "$LOG"

find_python() {
  local c
  for c in \
    /venv/main/bin/python \
    /app/.venv/bin/python \
    /venv/bin/python \
    /usr/local/bin/python \
    /usr/bin/python3 \
    python3 \
    python
  do
    if [ -x "$c" ] || command -v "$c" >/dev/null 2>&1; then
      if "$c" - <<'PY' >/dev/null 2>&1
import torch, whisper
PY
      then
        if [ -x "$c" ]; then
          echo "$c"
        else
          command -v "$c"
        fi
        return 0
      fi
    fi
  done
  return 1
}

PYTHON="$(find_python || true)"
if [ -z "$PYTHON" ]; then
  echo "FPBX_STT_BOOT_ERROR Unable to find Python with torch + whisper in the template image" >&2
  exit 2
fi

echo "FPBX_STT_BOOT using model Python: $PYTHON"
echo "FPBX_STT_BOOT worker port: $WORKER_PORT"

# Vast Serverless publishes the externally reachable port as
# VAST_TCP_PORT_<WORKER_PORT>. Fail early with a useful diagnostic instead of
# letting the SDK die later with KeyError: WORKER_PORT / VAST_TCP_PORT_*.
VAST_PORT_VAR="VAST_TCP_PORT_${WORKER_PORT}"
if [ -z "${!VAST_PORT_VAR:-}" ]; then
  echo "FPBX_STT_BOOT_ERROR Missing ${VAST_PORT_VAR}. Ensure the Vast template exposes ${WORKER_PORT}/TCP (normally -p 3000:3000)." >&2
  env | grep '^VAST_TCP_PORT_' >&2 || true
  exit 3
fi
echo "FPBX_STT_BOOT Vast mapped port: ${VAST_PORT_VAR}=${!VAST_PORT_VAR}"

# Keep PyWorker dependencies isolated from the vendor Whisper environment.
# In particular, do not let pip upgrade/downgrade packages used by the stock
# Whisper WebUI/API image (Gradio/Pillow/etc.).
rm -rf "$PYDEPS"
mkdir -p "$PYDEPS"
"$PYTHON" -m pip install \
  --disable-pip-version-check \
  --no-cache-dir \
  -q \
  --target "$PYDEPS" \
  -r "$ROOT/requirements.txt"

# Apply the Whisper/Triton compatibility fix to the exact Whisper installation
# used by the model Python. Fail before advertising the Serverless worker if the
# compatibility step cannot be completed safely.
if [ ! -f "$ROOT/patch_whisper_triton.py" ]; then
  echo "FPBX_STT_BOOT_ERROR Missing $ROOT/patch_whisper_triton.py" >&2
  exit 4
fi

"$PYTHON" "$ROOT/patch_whisper_triton.py"

# Log the model runtime versions. The known-good environment confirmed during
# live testing was Python 3.12.13 / torch 2.7.1+cu128 / Triton 3.3.1 / CUDA 12.8.
"$PYTHON" - <<'PY'
import sys
import torch
import whisper

try:
    import triton
    triton_version = triton.__version__
except Exception as exc:
    triton_version = f"unavailable ({type(exc).__name__}: {exc})"

print(
    "FPBX_STT_BOOT runtime "
    f"python={sys.version.split()[0]} "
    f"torch={torch.__version__} "
    f"triton={triton_version} "
    f"cuda={torch.version.cuda} "
    f"whisper={whisper.__file__}",
    flush=True,
)
PY

# faster-whisper for the model server, isolated in .model-deps (does not touch the image's packages).
# Same engine and settings as the analyzer server, so Vast and server transcripts match.
MODELDEPS="$ROOT/.model-deps"
rm -rf "$MODELDEPS"
mkdir -p "$MODELDEPS"
"$PYTHON" -m pip install \
  --disable-pip-version-check \
  --no-cache-dir \
  -q \
  --target "$MODELDEPS" \
  -r "$ROOT/requirements-model.txt"

# Start the private model backend (faster-whisper; .model-deps first on its path).
PYTHONPATH="$MODELDEPS${PYTHONPATH:+:$PYTHONPATH}" nohup "$PYTHON" -u -m uvicorn model_server:app \
  --app-dir "$ROOT" --host 127.0.0.1 --port 18000 \
  >>"$LOG" 2>&1 &
MODEL_PID=$!

cleanup() {
  kill "$MODEL_PID" >/dev/null 2>&1 || true
}
trap cleanup EXIT INT TERM

# PyWorker itself uses the isolated dependency directory. Vast injects the
# Serverless worker environment (CONTAINER_ID, REPORT_ADDR, worker port, etc.)
# when this script is launched as part of a managed Serverless worker startup.
export PYTHONPATH="$PYDEPS${PYTHONPATH:+:$PYTHONPATH}"
cd "$ROOT"
exec "$PYTHON" -u worker.py
