import wave

import numpy as np

from text_to_speech import ENGLISH_MODEL, UZBEK_MODEL, _synthesize, to_cyrillic

uz_text = "Men posthogni ishlatyapman lekin feature flag degan funksiyasida muammolar kuzatilyapti shuni togirlab ber"
en_text = (
    "Temporal is for user-facing, mission-critical workflows with complex failure scenarios, "
    "exactly-once guarantees, complex retry policies or long-running workflows. "
    "Dagster is for internal data jobs where you need rich data lineage and testing. "
    "Scheduled data transformation can be either. Temporal is also far cheaper, "
    "so if Temporal can do the job, it almost certainly should."
)


def save_wav(path: str, text: str, model_name: str) -> None:
    sample_rate, waveform = _synthesize(text, model_name)
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(sample_rate)
        f.writeframes((np.clip(waveform, -1, 1) * 32767).astype(np.int16).tobytes())


save_wav("stt_uzbek.wav", to_cyrillic(uz_text), UZBEK_MODEL)
save_wav("stt_english.wav", en_text, ENGLISH_MODEL)
