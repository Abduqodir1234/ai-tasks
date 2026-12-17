"""Push the TTS dataset (text + WAVs) to the Hugging Face Hub.

Uploads dataset/ as it is on disk:

    train/metadata.csv  train/wavs/*.wav
    test/metadata.csv   test/wavs/*.wav
    sources.csv         Wikipedia articles, for CC BY-SA 4.0 attribution

The Hub reads this `audiofolder` layout directly, so the dataset viewer works
and the dataset loads with:

    load_dataset("<user>/uzbek-tts")

Every row is checked for its WAV before anything is uploaded.

Log in once first:
    uv run hf auth login        (or set HF_TOKEN)

Run:
    uv run python src/fine-tuning/push_dataset.py --repo <user>/uzbek-tts
    uv run python src/fine-tuning/push_dataset.py --repo <user>/uzbek-tts --public

The repo is private unless --public is given. Re-running uploads only changed files.
"""

import argparse
import csv
import sys
from pathlib import Path

from huggingface_hub import HfApi

README = """---
license: cc-by-sa-4.0
language:
- uz
- en
task_categories:
- text-to-speech
configs:
- config_name: default
  data_files:
  - split: train
    path: train/**
  - split: test
    path: test/**
---

# Uzbek + English TTS fine-tuning set

24 kHz mono WAVs with their text, about 85% Uzbek and 15% English.

- Text: sentences from Uzbek and English Wikipedia (CC BY-SA 4.0).
  `sources.csv` lists the article behind each row.
- Audio: synthetic. Uzbek rows by gapiring, English rows by edge-tts.
"""


def missing_wavs(root: Path, splits: list[str]) -> list[str]:
    """Return split/file_name for every metadata row whose WAV does not exist."""
    missing = []
    for split in splits:
        with (root / split / "metadata.csv").open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if not (root / split / row["file_name"]).exists():
                    missing.append(f"{split}/{row['file_name']}")
    return missing


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--repo", required=True, help="Hub dataset id, e.g. user/uzbek-tts")
    parser.add_argument("--dataset", default="dataset", help="Folder relative to this script")
    parser.add_argument("--public", action="store_true", help="Create the repo as public")
    args = parser.parse_args()

    root = Path(__file__).parent / args.dataset
    splits = ["train", "test"]

    missing = missing_wavs(root, splits)
    if missing:
        print(f"{len(missing)} rows have no WAV yet. Run synthesize_dataset.py first:")
        for name in missing[:20]:
            print(f"  missing: {name}")
        if len(missing) > 20:
            print(f"  ... and {len(missing) - 20} more")
        sys.exit(1)

    api = HfApi()
    api.create_repo(args.repo, repo_type="dataset", private=not args.public, exist_ok=True)
    print(f"Uploading {root} to {args.repo} ...")
    api.upload_folder(
        folder_path=root,
        repo_id=args.repo,
        repo_type="dataset",
        allow_patterns=["*/metadata.csv", "*/wavs/*.wav", "sources.csv"],
        # synthesize_dataset.py's unfinished writes, left behind if it was killed.
        ignore_patterns=["*.part.wav"],
        commit_message="Upload TTS dataset",
    )
    api.upload_file(
        path_or_fileobj=README.encode(),
        path_in_repo="README.md",
        repo_id=args.repo,
        repo_type="dataset",
        commit_message="Add dataset card",
    )
    print(f"Done: https://huggingface.co/datasets/{args.repo}")


if __name__ == "__main__":
    main()
