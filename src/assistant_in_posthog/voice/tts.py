"""
Text to speech for the voice app, with Kokoro (fastrtc[tts]) on the CPU.
Audio is 24 kHz float32, the rate ReplyOnPause sends to the browser by default.
"""
import os
from collections.abc import AsyncIterator
from functools import cache

import numpy as np
from fastrtc import KokoroTTSOptions, get_tts_model

TTS_VOICE = os.environ.get("TTS_VOICE", "af_heart")
OPTIONS = KokoroTTSOptions(voice=TTS_VOICE, speed=1.0, lang="en-us")

Audio = tuple[int, np.ndarray]


@cache
def _model():
    """One Kokoro model per process. Its ONNX files download on first use."""
    print(f"TTS: kokoro, voice {TTS_VOICE}")
    return get_tts_model("kokoro")


def load() -> None:
    """Load the model now, so the first turn doesn't wait for it."""
    _model()


def synthesize(text: str) -> Audio:
    """The whole text as one clip. Blocking: used at startup for the filler lines."""
    return _model().tts(text, OPTIONS)


async def speak(text: str) -> AsyncIterator[Audio]:
    """The text as audio chunks, sentence by sentence, so playback starts after the first one."""
    async for chunk in _model().stream_tts(text, OPTIONS):
        yield chunk


def duration(audio: Audio) -> float:
    """Length of a clip in seconds."""
    sample_rate, samples = audio
    return samples.size / sample_rate
