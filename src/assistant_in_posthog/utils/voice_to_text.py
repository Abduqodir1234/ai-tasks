import threading
from functools import lru_cache
from typing import cast

import torch
from transformers import pipeline

# CUDA on NVIDIA, MPS on Apple Silicon (several times faster than the CPU), else the CPU
device = "cuda:0" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
dtype = torch.float16 if device != "cpu" else torch.float32

# So a recording made while preload() is still loading waits for it instead of loading a second copy
_loadLock = threading.Lock()


def getAsr():
    """
    Load the speech-to-text model once, on first use, so importing this module stays fast.
    """
    with _loadLock:
        return _loadAsr()


@lru_cache(maxsize=1)
def _loadAsr():
    return pipeline(
        "automatic-speech-recognition",
        # model="openai/whisper-large-v3-turbo",   # multilingual, fast
        model="BuzzASR/uzbek",                 # Uzbek-specialised Whisper
        torch_dtype=dtype,
        device=device,
    )


def preload() -> None:
    """Load the model in the background, so the first recording doesn't wait for it."""
    threading.Thread(target=getAsr, daemon=True).start()


def transcribe(path: str, language: str | None = None) -> str:
    """language None lets Whisper detect it (works for both English and Uzbek)."""
    result = cast(dict, getAsr()(
        path,
        # Only splits recordings longer than 30s; a short question is one pass either way.
        # No return_timestamps: the app only uses the text, and they cost extra decoding.
        chunk_length_s=30,
        generate_kwargs={"language": language, "task": "transcribe"},
    ))  # one file in, so the pipeline returns one dict, not a list
    return result["text"].strip()


if __name__ == "__main__":
    AUDIOS = [
        # ("stt_english.mp3", "en"),
        ("stt_uzbek.mp3", "uz"),
    ]

    for path, language in AUDIOS:
        print(f"--- {path} ({language}) ---")
        print(transcribe(path, language))
