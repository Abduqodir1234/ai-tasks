"""
Speech to text for the voice app, with TinyASR (the tinyasr package) on the CPU.
v1 is English only; VOICE_LANGUAGE picks the language once another one is added.
"""
import os
import tempfile
import threading
import wave
from functools import cache

import numpy as np
from tinyasr import Model

VOICE_LANGUAGE = os.environ.get("VOICE_LANGUAGE", "en")
# A tinyasr model ID: one recognizer covers a few languages. English is in en-ru-uk,
# en-es-it-pt, en-fa and en-km
STT_MODEL = os.environ.get("STT_MODEL", "en-ru-uk")
STT_THREADS = int(os.environ.get("STT_THREADS", "4"))

# Sessions transcribe in worker threads; the native model isn't documented as thread-safe
_lock = threading.Lock()


@cache
def _model() -> Model:
    """One model per process. The recognizer and its VAD download on first use (about 35 MB)."""
    model = Model(STT_MODEL, threads=STT_THREADS)
    print(f"STT: tinyasr {STT_MODEL} ({VOICE_LANGUAGE}), {STT_THREADS} threads")
    return model


def load() -> None:
    """Load the model now, so the first turn doesn't wait for it."""
    _model()


def transcribe(sample_rate: int, audio: np.ndarray) -> str:
    """
    Text of one finished turn. FastRTC gives int16 audio shaped (1, N). tinyasr only reads
    files, so the turn goes through a temporary WAV; it resamples to 16 kHz itself and runs
    its full-context pass, more accurate than its streaming one. Blocking: call it in a thread.
    """
    samples = np.asarray(audio).reshape(-1)
    if samples.size == 0:
        return ""
    if samples.dtype != np.int16:
        # Floats in [-1, 1]
        samples = (np.clip(samples, -1, 1) * 32767).astype(np.int16)
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        with wave.open(f.name, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sample_rate)
            wav.writeframes(samples.tobytes())
        with _lock:
            result = _model().transcribe(f.name, language=VOICE_LANGUAGE)
    return result.text.strip()
