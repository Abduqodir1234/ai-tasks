"""Turn the dataset's metadata.csv rows into WAV files.

Each row's language is detected from its text:
  - Uzbek rows are spoken by gapiring (Uzbek TTS on the CPU).
  - English rows are spoken by edge-tts: Microsoft Edge's online read-aloud
    voices, free and without an API key. It needs internet access and sends
    the English rows' text to Microsoft.

Each WAV is written to the row's file_name, relative to its split's
metadata.csv (dataset/train/wavs/0001.wav, ...). Both engines produce 24 kHz
mono; edge-tts sends MP3, which is decoded and saved as WAV.
Rows whose WAV already exists are skipped, so after generate_dataset_text.py
appends rows only the new ones are spoken, and an interrupted run can be
restarted. Each WAV is written to a .part file first and renamed when
complete, so a half-written file is never taken for a finished one.

Run:
    uv run python src/fine-tuning/synthesize_dataset.py
    uv run python src/fine-tuning/synthesize_dataset.py --splits test --limit 5
"""

import argparse
import csv
import time
from pathlib import Path

import soundfile as sf
from edge_tts import Communicate
from edge_tts.exceptions import EdgeTTSException

from language import detect_language

SAMPLE_RATE = 24_000


class UzbekVoice:
    def __init__(self, size: str, voice: str, role: str) -> None:
        from gapiring import Gapiring

        print(f"Loading gapiring ({size}) ...")
        self.tts = Gapiring(size)
        self.voice, self.role = voice, role

    def save(self, path: Path, text: str) -> float:
        return self.tts.save(path, text, voice=self.voice, role=self.role)


class EnglishVoice:
    def __init__(self, voice: str) -> None:
        self.voice = voice

    def save(self, path: Path, text: str) -> float:
        mp3 = path.with_suffix(".mp3")
        try:
            Communicate(text, self.voice, max_retries=3).save_sync(str(mp3))
            audio, rate = sf.read(mp3, dtype="float32")
        finally:
            mp3.unlink(missing_ok=True)
        if rate != SAMPLE_RATE:
            raise ValueError(f"edge-tts sent {rate} Hz audio, expected {SAMPLE_RATE}")
        sf.write(path, audio, SAMPLE_RATE)
        return len(audio) / SAMPLE_RATE


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--dataset", default="dataset", help="Folder relative to this script")
    parser.add_argument("--splits", nargs="+", default=["train", "test"])
    parser.add_argument("--limit", type=int, help="Only the first N rows of each split, for a trial run")
    parser.add_argument("--overwrite", action="store_true", help="Redo WAVs that already exist")
    parser.add_argument("--uz-size", default="large", choices=["large", "edge", "nano"])
    parser.add_argument("--uz-voice", default="f1", choices=["f1", "m1"])
    parser.add_argument(
        "--uz-role", default="assistant_formal", help="gapiring role; assistant_formal keeps every take even"
    )
    parser.add_argument(
        "--en-voice", default="en-US-AriaNeural", help="edge-tts voice; `edge-tts --list-voices` shows all"
    )
    parser.add_argument("--min-seconds", type=float, default=10, help="Warn about clips shorter than this")
    args = parser.parse_args()

    root = Path(__file__).parent / args.dataset
    engines: dict[str, UzbekVoice | EnglishVoice] = {}

    def engine(lang: str):
        # Load each model only when a row needs it.
        if lang not in engines:
            engines[lang] = (
                UzbekVoice(args.uz_size, args.uz_voice, args.uz_role)
                if lang == "uz"
                else EnglishVoice(args.en_voice)
            )
        return engines[lang]

    done, skipped, failed, short = 0, 0, [], []
    for split in args.splits:
        folder = root / split
        with (folder / "metadata.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))[: args.limit]

        for n, row in enumerate(rows, start=1):
            path = folder / row["file_name"]
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and not args.overwrite:
                skipped += 1
                continue
            lang = detect_language(row["text"])
            t0 = time.perf_counter()
            part = path.with_name(f"{path.stem}.part.wav")
            try:
                seconds = engine(lang).save(part, row["text"])
                part.replace(path)
            except (ValueError, EdgeTTSException) as err:
                failed.append(f"{split}/{row['file_name']}: {err}")
                print(f"[{split} {n}/{len(rows)}] {lang} FAILED {row['file_name']}: {err}")
                continue
            finally:
                part.unlink(missing_ok=True)
            done += 1
            if seconds < args.min_seconds:
                short.append(f"{split}/{row['file_name']} ({seconds:.1f}s)")
            print(
                f"[{split} {n}/{len(rows)}] {lang} {seconds:5.1f}s audio in "
                f"{time.perf_counter() - t0:5.1f}s -> {path.relative_to(root)}"
            )

    print(f"\nWrote {done}, skipped {skipped} existing, failed {len(failed)}.")
    for line in failed:
        print(f"  failed: {line}")
    if short:
        print(f"{len(short)} clips are shorter than {args.min_seconds:g}s:")
        for line in short:
            print(f"  short: {line}")


if __name__ == "__main__":
    main()
