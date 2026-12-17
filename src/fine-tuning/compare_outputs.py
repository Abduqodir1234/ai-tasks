"""Compare baseline and fine-tuned Orpheus WAVs by how well ASR understands them.

Each WAV that orpheus_baseline_test.py wrote is transcribed (Uzbek with
BuzzASR/uzbek, English with whisper-large-v3-turbo) and scored against the
sentence it was asked to say. Lower CER/WER means more intelligible speech.
ASR scores are a proxy: listen to the files too.

Run, after generating both folders:
    uv run python src/fine-tuning/compare_outputs.py
    uv run python src/fine-tuning/compare_outputs.py --a outputs/baseline --b outputs/finetuned
"""

import argparse
import csv
import re
import unicodedata
from pathlib import Path

import soundfile as sf
import torch
from scipy.signal import resample_poly
from transformers import pipeline

from orpheus_baseline_test import ENGLISH_SAMPLES, UZBEK_SAMPLES, pick_device

ASR_MODELS = {"uz": "BuzzASR/uzbek", "en": "openai/whisper-large-v3-turbo"}
ASR_LANGUAGE = {"uz": "uzbek", "en": "english"}
ASR_RATE = 16_000  # Whisper's input rate; the pipeline needs torchaudio to resample itself
HERE = Path(__file__).parent


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).lower()
    # o', g' are written with several apostrophe characters
    text = re.sub(r"[ʻʼ’‘`´]", "'", text)
    text = re.sub(r"[^\w\s']", " ", text)
    return " ".join(text.split())


def edit_distance(a: list, b: list) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, start=1):
        cur = [i]
        for j, y in enumerate(b, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def error_rates(ref: str, hyp: str) -> tuple[float, float]:
    ref, hyp = normalize(ref), normalize(hyp)
    cer = edit_distance(list(ref), list(hyp)) / max(len(ref), 1)
    wer = edit_distance(ref.split(), hyp.split()) / max(len(ref.split()), 1)
    return cer, wer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--a", default="outputs/baseline", help="First folder (relative to this script)")
    parser.add_argument("--b", default="outputs/finetuned", help="Second folder")
    parser.add_argument("--csv", default="outputs/comparison.csv")
    args = parser.parse_args()

    samples = [("en", t) for t in ENGLISH_SAMPLES] + [("uz", t) for t in UZBEK_SAMPLES]
    files = {f"{lang}_{i:02d}.wav": (lang, text) for i, (lang, text) in enumerate(samples, start=1)}
    folders = {"a": HERE / args.a, "b": HERE / args.b}

    device = pick_device()
    dtype = torch.float16 if device != "cpu" else torch.float32
    rows = []
    for lang in ("en", "uz"):
        asr = pipeline("automatic-speech-recognition", model=ASR_MODELS[lang], device=device, dtype=dtype)
        for name, (file_lang, text) in files.items():
            if file_lang != lang:
                continue
            row = {"file": name, "text": text}
            for key, folder in folders.items():
                path = folder / name
                if not path.exists():
                    row.update({f"{key}_secs": None, f"{key}_asr": "(missing)", f"{key}_cer": None, f"{key}_wer": None})
                    continue
                audio, rate = sf.read(path, dtype="float32")
                secs = len(audio) / rate
                if rate != ASR_RATE:
                    audio = resample_poly(audio, ASR_RATE, rate).astype("float32")
                hyp = asr(
                    {"raw": audio, "sampling_rate": ASR_RATE},
                    generate_kwargs={"language": ASR_LANGUAGE[lang], "task": "transcribe"},
                )["text"].strip()
                cer, wer = error_rates(text, hyp)
                row.update({f"{key}_secs": secs, f"{key}_asr": hyp, f"{key}_cer": cer, f"{key}_wer": wer})
            rows.append(row)
        del asr

    rows.sort(key=lambda r: r["file"])
    out = HERE / args.csv
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fmt = lambda v: "  -  " if v is None else f"{v:5.2f}"
    print(f"\nA = {args.a}, B = {args.b}\n")
    print(f"{'file':10} {'A secs':>6} {'B secs':>6} {'A CER':>6} {'B CER':>6} {'A WER':>6} {'B WER':>6}")
    for r in rows:
        print(
            f"{r['file']:10} {fmt(r['a_secs']):>6} {fmt(r['b_secs']):>6} {fmt(r['a_cer']):>6} "
            f"{fmt(r['b_cer']):>6} {fmt(r['a_wer']):>6} {fmt(r['b_wer']):>6}"
        )
    for r in rows:
        print(f"\n{r['file']}  {r['text']}\n  A: {r['a_asr']}\n  B: {r['b_asr']}")

    for lang in ("en", "uz"):
        for key in ("a", "b"):
            vals = [r[f"{key}_cer"] for r in rows if r["file"].startswith(lang) and r[f"{key}_cer"] is not None]
            if vals:
                print(f"mean CER {lang} {key.upper()}: {sum(vals) / len(vals):.3f}")
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
