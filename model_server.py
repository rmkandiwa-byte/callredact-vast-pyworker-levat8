#!/usr/bin/env python3
"""
model_server.py - faster-whisper model server for the FreePBX/PCA Vast Serverless worker.

Drop-in replacement for the OpenAI-Whisper version: same routes (/health, /transcribe), same request
fields and the same response fields, plus "confidence". It transcribes with the SAME settings as the
analyzer server's pipeline (call_pipeline.py), so Vast and server transcripts match:

    faster-whisper "small" | language English | temperature 0 | beam 1 | VAD on
    condition_on_previous_text off | initial prompt "Thank you for calling <hotel>." when given

Only difference: float16 on the GPU instead of int8 on the CPU (same model weights).

New optional request fields (old callers keep working without them):
    initial_prompt  text to prime the model, e.g. "Thank you for calling Hotel X."
    hotel_name      if initial_prompt is empty, builds "Thank you for calling <hotel_name>."

Settings (environment, all optional):
    FPBX_WHISPER_MODEL     small        model size
    FPBX_WHISPER_LANGUAGE  en           used when the request gives no language; "auto" = detect
    FPBX_WHISPER_COMPUTE   float16      CTranslate2 compute type
    FPBX_WHISPER_DEVICE    cuda
    FPBX_STT_TMPDIR        /dev/shm/fpbx-stt-vast   audio is written here (RAM) and deleted after each job
    FPBX_STT_MAX_UPLOAD    209715200    bytes

Audio and transcripts are never written to disk or logs; the log line per request carries only
request id, duration, language and instance id.
"""
import base64
import ctypes
import glob
import math
import os
import sys
import tempfile
import time

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

MODEL_NAME = os.environ.get("FPBX_WHISPER_MODEL", "small").strip() or "small"
DEFAULT_LANGUAGE = (os.environ.get("FPBX_WHISPER_LANGUAGE", "en").strip() or "en").lower()
COMPUTE_TYPE = os.environ.get("FPBX_WHISPER_COMPUTE", "float16").strip() or "float16"
DEVICE = os.environ.get("FPBX_WHISPER_DEVICE", "cuda").strip() or "cuda"
TMPDIR = os.environ.get("FPBX_STT_TMPDIR", "/dev/shm/fpbx-stt-vast")
MAX_UPLOAD = int(os.environ.get("FPBX_STT_MAX_UPLOAD", str(200 * 1024 * 1024)))

app = FastAPI(title="FreePBX STT Vast model server (faster-whisper)", docs_url=None, redoc_url=None)
model = None
device_name = DEVICE


class TranscribePayload(BaseModel):
    audio_b64: str
    filename: str = "recording.bin"
    duration: float = 0.0
    language: str = ""
    vad_filter: bool = True
    request_id: str = ""
    initial_prompt: str = ""
    hotel_name: str = ""


def current_vast_instance_id():
    try:
        value = int((os.environ.get("CONTAINER_ID") or "").strip())
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def preload_cuda_libs():
    """CTranslate2 needs cuBLAS 12 and cuDNN 9. The vastai/whisper image ships them inside torch's
    nvidia-* pip packages, which are not on the loader path; load them by full path first."""
    loaded = 0
    for base in sys.path:
        for pattern in ("nvidia/cublas/lib/libcublas*.so*", "nvidia/cudnn/lib/libcudnn*.so*"):
            for lib in sorted(glob.glob(os.path.join(base, pattern))):
                try:
                    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                    loaded += 1
                except OSError:
                    pass
    return loaded


def gpu_name():
    try:
        import subprocess
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=15)
        return out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else DEVICE
    except Exception:
        return DEVICE


@app.on_event("startup")
def load_model():
    global model, device_name
    try:
        libs = preload_cuda_libs() if DEVICE == "cuda" else 0
        from faster_whisper import WhisperModel

        device_name = gpu_name() if DEVICE == "cuda" else DEVICE
        started = time.time()
        print(f"FPBX_STT_MODEL_INFO loading faster-whisper {MODEL_NAME} ({COMPUTE_TYPE}) on {device_name}"
              f" | cuda libs preloaded: {libs}", flush=True)
        model = WhisperModel(MODEL_NAME, device=DEVICE, compute_type=COMPUTE_TYPE,
                             download_root="/root/.cache/faster-whisper")
        # warm-up on 1 s of silence so the first real job does not pay the CUDA start-up
        import numpy as np
        list(model.transcribe(np.zeros(16000, dtype=np.float32), language="en", beam_size=1)[0])
        print(f"FPBX_STT_MODEL_READY model={MODEL_NAME} engine=faster-whisper compute={COMPUTE_TYPE} "
              f"gpu={device_name} load_seconds={time.time() - started:.1f}", flush=True)
    except Exception as exc:
        print(f"FPBX_STT_MODEL_ERROR {type(exc).__name__}: {exc}", flush=True)
        raise


@app.get("/health")
def health():
    return {"ok": model is not None, "model": MODEL_NAME, "engine": "faster-whisper",
            "compute_type": COMPUTE_TYPE, "gpu": device_name, "default_language": DEFAULT_LANGUAGE}


@app.post("/transcribe")
def transcribe(payload: TranscribePayload):
    if model is None:
        raise HTTPException(status_code=503, detail="Whisper model is not ready")
    try:
        raw = base64.b64decode(payload.audio_b64, validate=True)
    except Exception:
        raise HTTPException(status_code=400, detail="audio_b64 is invalid base64")
    if not raw:
        raise HTTPException(status_code=400, detail="recording is empty")
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(status_code=413, detail=f"recording exceeds {MAX_UPLOAD} bytes")

    os.makedirs(TMPDIR, mode=0o700, exist_ok=True)
    suffix = os.path.splitext(payload.filename or "recording.bin")[1][:12] or ".bin"
    fd, path = tempfile.mkstemp(prefix="audio-", suffix=suffix, dir=TMPDIR)
    os.close(fd)
    started = time.time()
    try:
        with open(path, "wb") as handle:
            handle.write(raw)
        del raw

        lang = (payload.language or "").strip().lower() or DEFAULT_LANGUAGE
        language = None if lang == "auto" else lang
        hint = (payload.initial_prompt or "").strip()
        if not hint and (payload.hotel_name or "").strip():
            hint = f"Thank you for calling {payload.hotel_name.strip()}."
        print(f"FPBX_STT_REQUEST request_id={payload.request_id[:160]} language={language or 'auto'} "
              f"hint={'yes' if hint else 'no'} instance_id={current_vast_instance_id() or 'missing'}", flush=True)

        segs, info = model.transcribe(path, language=language, temperature=0, beam_size=1,
                                      vad_filter=bool(payload.vad_filter),
                                      condition_on_previous_text=False, initial_prompt=hint or None)
        segs = list(segs)
        text = " ".join(s.text.strip() for s in segs).strip()
        confidence = round(sum(math.exp(s.avg_logprob) for s in segs) / len(segs), 3) if segs else 0.0
        return {
            "text": text,
            "language": info.language or language or "",
            "duration": float(info.duration or payload.duration or 0.0),
            "confidence": confidence,
            "processing_seconds": round(time.time() - started, 3),
            "model": MODEL_NAME,
            "engine": "faster-whisper",
            "gpu": device_name,
            "request_id": payload.request_id,
            "instance_id": current_vast_instance_id(),
        }
    except HTTPException:
        raise
    except Exception as exc:
        import traceback
        print(f"FPBX_STT_MODEL_ERROR {type(exc).__name__}: {exc}\n{traceback.format_exc()}", flush=True)
        raise HTTPException(status_code=500, detail="remote transcription failed")
    finally:
        try:
            os.unlink(path)
        except Exception:
            pass
