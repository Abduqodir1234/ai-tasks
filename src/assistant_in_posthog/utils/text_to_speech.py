import asyncio
import re
import threading
from collections.abc import AsyncIterator
from functools import lru_cache

import numpy as np
import torch
from transformers import AutoTokenizer, VitsModel

# Meta MMS text-to-speech (VITS), run locally. The Uzbek model only reads Cyrillic,
# so Latin Uzbek is transliterated first (see to_cyrillic).
UZBEK_MODEL = "facebook/mms-tts-uzb-script_cyrillic"
ENGLISH_MODEL = "facebook/mms-tts-eng"

# Words common in Uzbek and rare in English, used to pick the voice
UZBEK_WORDS = {"va", "uchun", "bilan", "mumkin", "qanday", "nima", "bu", "ham", "yoki", "kerak", "emas", "lekin", "agar"}


def is_uzbek(text: str) -> bool:
    words = re.findall(r"[a-zA-Z'‘’ʻ]+", text.lower())
    if not words:
        return False
    hits = sum(word in UZBEK_WORDS for word in words)
    # o‘ / g‘ (and their ASCII spellings) only show up in Uzbek
    return hits / len(words) > 0.03 or bool(re.search(r"\b\w*[og][‘’ʻ']\w", text.lower()))


def to_plain_text(markdown: str) -> str:
    """Drop what shouldn't be read aloud: code blocks, link URLs, Markdown symbols."""
    text = re.sub(r"```.*?```", " ", markdown, flags=re.DOTALL)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"^\s*(#+|[-*+]|\d+\.)\s+", "", text, flags=re.MULTILINE)
    text = re.sub(r"[*_~>|]", "", text)
    return re.sub(r"\s+", " ", text).strip()


_LATIN_TO_CYRILLIC = [
    # Two-letter sounds first, so "sh" isn't read as "s" + "h"
    ("o‘", "ў"), ("g‘", "ғ"), ("sh", "ш"), ("ch", "ч"), ("yo", "ё"), ("yu", "ю"), ("ya", "я"), ("ye", "е"),
    ("a", "а"), ("b", "б"), ("d", "д"), ("e", "е"), ("f", "ф"), ("g", "г"), ("h", "ҳ"), ("i", "и"),
    ("j", "ж"), ("k", "к"), ("l", "л"), ("m", "м"), ("n", "н"), ("o", "о"), ("p", "п"), ("q", "қ"),
    ("r", "р"), ("s", "с"), ("t", "т"), ("u", "у"), ("v", "в"), ("x", "х"), ("y", "й"), ("z", "з"),
    ("c", "к"), ("w", "в"), ("’", "ъ"),
]


def to_cyrillic(text: str) -> str:
    """Latin Uzbek to Cyrillic, close enough for the speech model to read."""
    text = text.lower()
    # One spelling for the o‘/g‘ mark and the tutuq belgisi, whichever apostrophe was typed
    text = re.sub(r"(?<=[og])['‘’ʻʼ`]", "‘", text)
    text = re.sub(r"['ʻʼ`]", "’", text)
    # e at the start of a word is э (ekran → экран), elsewhere е
    text = re.sub(r"\be", "э", text)
    for latin, cyrillic in _LATIN_TO_CYRILLIC:
        text = text.replace(latin, cyrillic)
    return text


# The first piece is one short sentence so playback starts fast; later pieces are bigger
FIRST_PIECE_CHARS = 120
PIECE_CHARS = 400


def split_into_pieces(text: str) -> list[str]:
    """Split text at sentence ends into pieces of up to PIECE_CHARS (the first up to FIRST_PIECE_CHARS)."""
    pieces: list[str] = []
    current = ""
    for sentence in re.split(r"(?<=[.!?:])\s+", text):
        limit = FIRST_PIECE_CHARS if not pieces else PIECE_CHARS
        if current and len(current) + len(sentence) + 1 > limit:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        pieces.append(current)
    return pieces


# So two requests at once don't load a model twice, or run it from two threads
_modelLock = threading.Lock()


@lru_cache(maxsize=2)
def _load(model_name: str) -> tuple[AutoTokenizer, VitsModel]:
    # The CPU: VITS is small enough to run faster than real time there, and avoids MPS op gaps
    return AutoTokenizer.from_pretrained(model_name), VitsModel.from_pretrained(model_name).eval()


def _synthesize(text: str, model_name: str) -> tuple[int, np.ndarray]:
    with _modelLock:
        tokenizer, model = _load(model_name)
        inputs = tokenizer(text, return_tensors="pt")
        if inputs["input_ids"].shape[-1] == 0:
            return model.config.sampling_rate, np.zeros(0, dtype=np.float32)
        with torch.inference_mode():
            waveform = model(**inputs).waveform[0].numpy()
        return model.config.sampling_rate, waveform


def preload() -> None:
    """Load both voices in the background, so the first answer read aloud doesn't wait for them."""
    def load_all() -> None:
        for model_name in (UZBEK_MODEL, ENGLISH_MODEL):
            with _modelLock:
                _load(model_name)

    threading.Thread(target=load_all, daemon=True).start()


async def speak_stream(markdown: str) -> AsyncIterator[tuple[int, np.ndarray]]:
    """
    Speak markdown with an Uzbek or English voice, picked from the whole text.
    Yields (sample_rate, waveform) per piece of text, in order, so playback can start
    after the first sentence; the next piece is made while the current one plays.
    """
    text = to_plain_text(markdown)
    if not text:
        return
    if is_uzbek(text):
        model_name, text = UZBEK_MODEL, to_cyrillic(text)
    else:
        model_name = ENGLISH_MODEL
    pieces = split_into_pieces(text)
    task = asyncio.create_task(asyncio.to_thread(_synthesize, pieces[0], model_name))
    try:
        for next_piece in [*pieces[1:], None]:
            audio = await task
            if next_piece is not None:
                task = asyncio.create_task(asyncio.to_thread(_synthesize, next_piece, model_name))
            yield audio
    finally:
        # The listener left or a piece failed: stop waiting for the rest
        task.cancel()
