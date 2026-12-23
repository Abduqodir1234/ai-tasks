"""
Speech to text for the voice app, with Moonshine (moonshine-voice) on the CPU.
v1 is English only; VOICE_LANGUAGE picks the language once another one is added.
"""
import os
from functools import cache

import numpy as np
from moonshine_voice import ModelArch, Transcriber, get_model_for_language

VOICE_LANGUAGE = os.environ.get("VOICE_LANGUAGE", "en")
# A moonshine_voice ModelArch name: TINY, BASE, or a *_STREAMING variant
STT_MODEL_ARCH = os.environ.get("STT_MODEL_ARCH", "BASE")


@cache
def _transcriber() -> Transcriber:
    """One Transcriber per process. The model downloads on first use."""
    model_path, model_arch = get_model_for_language(VOICE_LANGUAGE, ModelArch[STT_MODEL_ARCH])
    print(f"STT: moonshine {model_arch.name} ({VOICE_LANGUAGE})")
    return Transcriber(model_path=model_path, model_arch=model_arch)


def load() -> None:
    """Load the model now, so the first turn doesn't wait for it."""
    _transcriber()


def transcribe(sample_rate: int, audio: np.ndarray) -> str:
    """
    Text of one finished turn. FastRTC gives int16 audio shaped (1, N); Moonshine wants
    floats in [-1, 1] and resamples from sample_rate itself. Blocking: call it in a thread.
    """
    samples = np.asarray(audio).reshape(-1)
    if samples.size == 0:
        return ""
    if samples.dtype == np.int16:
        samples = samples.astype(np.float32) / 32768
    result = _transcriber().transcribe_without_streaming(samples.tolist(), sample_rate=sample_rate)
    return " ".join(line.text.strip() for line in result.lines if line.text.strip())
