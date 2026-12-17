"""Build the Orpheus TTS fine-tuning text from real Wikipedia prose.

Writes one metadata.csv per split, with columns file_name,text:

    dataset/train/metadata.csv   5000 rows
    dataset/test/metadata.csv     250 rows
    dataset/sources.csv          which article each row came from

The text is real Wikipedia prose, not model-generated.

Existing rows are kept: a run only appends the rows a split is missing to
reach --train or --test, numbered after the last existing file. So WAVs
already made for earlier rows still match their text, and
synthesize_dataset.py only has to speak the new rows. New rows come from
articles no existing row uses, so train and test still never share an
article.

About 15% of each split is English (--english-ratio), mixed in at random
positions among the new rows, so the model keeps its English while it learns Uzbek.

Text comes from the Uzbek and English Wikipedia dumps on Hugging Face
(wikimedia/wikipedia, 20231101), streamed and shuffled by --seed. Each row is
consecutive sentences from one paragraph of one article, so it reads as
connected speech. Rows run from --min-chars to --max-chars characters, about
10 to 17 seconds of speech.

Sentences are dropped when a TTS model could not read them as written: digits,
brackets, quotes, symbols, letters outside the Latin alphabet, or many
capitalized words (lists of names). A row is also dropped when
language.detect_language disagrees with its Wikipedia's language, so
synthesize_dataset.py sends every row to the right voice. Train and test rows
come from different articles, and each article gives at most
--rows-per-article rows.

file_name points into a wavs/ folder beside each metadata.csv
(dataset/train/wavs/0001.wav). Hugging Face's `audiofolder` loader reads it
relative to metadata.csv.

Wikipedia text is CC BY-SA 4.0: sources.csv lists the articles for attribution.

Run:
    uv run python src/fine-tuning/generate_dataset_text.py
"""

import argparse
import csv
import os
import random
import re
import sys
from pathlib import Path

from datasets import load_dataset

from language import detect_language

WIKI_DATASET = "wikimedia/wikipedia"
WIKI_DUMP = "20231101"

# Every apostrophe variant used for o' and g' becomes the plain one.
APOSTROPHES = str.maketrans({c: "'" for c in "ʻʼ‘’`´"})
# Letters, the apostrophe, spaces and sentence punctuation only.
READABLE = re.compile(r"^[A-Za-z' ,.;:!?—–-]+$")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")
MIN_SENTENCE_CHARS = 25


def clean_sentence(sentence: str) -> str | None:
    """Return the sentence if a TTS model can read it as written, else None."""
    s = " ".join(sentence.translate(APOSTROPHES).split())
    if len(s) < MIN_SENTENCE_CHARS or not s.endswith((".", "!", "?")):
        return None
    if not READABLE.match(s):
        return None
    words = s.split()
    # Abbreviations such as "km." or "b.c." end sentences too early.
    if any(len(w.rstrip(".,;:")) <= 2 and w.endswith(".") for w in words):
        return None
    capitalized = sum(w[0].isupper() for w in words[1:])
    if capitalized > len(words) // 3:
        return None
    return s


def article_rows(text: str, min_chars: int, max_chars: int) -> list[str]:
    """Group consecutive clean sentences of each paragraph into rows."""
    rows = []
    for paragraph in text.split("\n"):
        current: list[str] = []
        for raw in SENTENCE_END.split(paragraph.strip()):
            sentence = clean_sentence(raw)
            if sentence is None:
                # A gap breaks the flow: start the row over after it.
                current = []
                continue
            current.append(sentence)
            row = " ".join(current)
            if len(row) > max_chars:
                # Start over from this sentence, or skip it if it alone is too long.
                current = [sentence] if len(sentence) <= max_chars else []
                row = " ".join(current)
            if len(row) >= min_chars:
                rows.append(row)
                current = []
    return rows


def collect(
    lang: str,
    needed: tuple[int, int],
    args,
    rng: random.Random,
    used_articles: set[str],
    seen: set[str],
):
    """Return (train, test) lists of (row, title, url), from different articles.

    Articles in used_articles and rows in seen are skipped, so new rows never
    repeat or share an article with rows already in the dataset.
    """
    train_needed, test_needed = needed
    if train_needed == 0 and test_needed == 0:
        return [], []
    stream = load_dataset(WIKI_DATASET, f"{WIKI_DUMP}.{lang}", split="train", streaming=True)
    stream = stream.shuffle(seed=args.seed, buffer_size=10_000)

    train, test = [], []
    for article in stream:
        if article["url"] in used_articles:
            continue
        rows = [
            r
            for r in article_rows(article["text"], args.min_chars, args.max_chars)
            if r not in seen and detect_language(r) == lang
        ]
        if not rows:
            continue
        rows = rng.sample(rows, min(len(rows), args.rows_per_article))
        seen.update(rows)
        used_articles.add(article["url"])
        # Whole articles go to one split, so test text never shares an article with train.
        target = test if len(test) < test_needed else train
        target.extend((row, article["title"], article["url"]) for row in rows)
        if len(train) >= train_needed and len(test) >= test_needed:
            break
    if len(train) < train_needed or len(test) < test_needed:
        raise RuntimeError(f"{lang}: only {len(train)} train and {len(test)} test rows found")
    return train[:train_needed], test[:test_needed]


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def append_csv(path: Path, header: list[str], rows: list[list[str]]) -> None:
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if new_file:
            writer.writerow(header)
        writer.writerows(rows)


def append_split(
    folder: Path, existing: list[dict[str, str]], rows: list[tuple[str, str, str]]
) -> list[list[str]]:
    """Append rows to folder/metadata.csv after the existing ones; return their sources rows."""
    folder.mkdir(parents=True, exist_ok=True)
    start = max((int(Path(r["file_name"]).stem) for r in existing), default=0) + 1
    metadata, sources = [], []
    for i, (text, title, url) in enumerate(rows, start=start):
        file_name = f"wavs/{i:04d}.wav"
        metadata.append([file_name, text])
        sources.append([folder.name, file_name, title, url])
    append_csv(folder / "metadata.csv", ["file_name", "text"], metadata)
    return sources


def missing_counts(existing: list[dict[str, str]], total: int, english_ratio: float, split: str):
    """Return (uz, en) rows to add so the split has total rows, english_ratio of them English."""
    if len(existing) > total:
        raise SystemExit(
            f"{split} already has {len(existing)} rows, more than {total}. "
            "Rows are never removed, since their WAVs may exist."
        )
    have_en = sum(detect_language(r["text"]) == "en" for r in existing)
    missing = total - len(existing)
    en = min(max(0, round(total * english_ratio) - have_en), missing)
    return missing - en, en


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--train", type=int, default=5000, help="Total train rows, existing ones included")
    parser.add_argument("--test", type=int, default=250, help="Total test rows, existing ones included")
    parser.add_argument("--english-ratio", type=float, default=0.15)
    # About 16 characters per second of fast speech: 160 chars is about 10 s.
    parser.add_argument("--min-chars", type=int, default=160)
    parser.add_argument("--max-chars", type=int, default=280)
    parser.add_argument("--rows-per-article", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="dataset", help="Folder relative to this script")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    out = Path(__file__).parent / args.out
    existing = {split: read_csv(out / split / "metadata.csv") for split in ("train", "test")}
    used_articles = {r["url"] for r in read_csv(out / "sources.csv")}
    seen = {r["text"] for rows in existing.values() for r in rows}

    uz_train, en_train = missing_counts(existing["train"], args.train, args.english_ratio, "train")
    uz_test, en_test = missing_counts(existing["test"], args.test, args.english_ratio, "test")
    print(f"Existing: {len(existing['train'])} train, {len(existing['test'])} test rows.")
    if uz_train + en_train + uz_test + en_test == 0:
        print("Nothing to add.")
        return

    print(f"Streaming Uzbek Wikipedia for {uz_train} + {uz_test} rows ...")
    uz_tr, uz_te = collect("uz", (uz_train, uz_test), args, rng, used_articles, seen)
    print(f"Streaming English Wikipedia for {en_train} + {en_test} rows ...")
    en_tr, en_te = collect("en", (en_train, en_test), args, rng, used_articles, seen)

    train, test = uz_tr + en_tr, uz_te + en_te
    rng.shuffle(train)
    rng.shuffle(test)

    sources = append_split(out / "train", existing["train"], train)
    sources += append_split(out / "test", existing["test"], test)
    append_csv(out / "sources.csv", ["split", "file_name", "title", "url"], sources)

    print(f"Added train: {uz_train} Uzbek + {en_train} English. Test: {uz_test} Uzbek + {en_test} English.")
    print(f"Wrote to {out}")
    sys.stdout.flush()
    # The datasets streaming reader leaves threads that keep the process
    # alive after main returns, so exit directly once the files are written.
    os._exit(0)


if __name__ == "__main__":
    main()
