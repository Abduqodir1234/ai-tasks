# Orpheus TTS fine-tuning for Uzbek

LoRA fine-tuning of [Orpheus 3B](https://huggingface.co/canopylabs/orpheus-3b-0.1-ft) (`unsloth/orpheus-3b-0.1-ft-unsloth-bnb-4bit`) to speak Uzbek, while keeping its English.

- Dataset: [`gofurboyev/uzbek-tts`](https://huggingface.co/datasets/gofurboyev/uzbek-tts). It has 5,000 train and 250 test rows of Wikipedia prose, about 15% English and 10–17 s per clip.
- Model: [`gofurboyev/orpheus-uz-lora`](https://huggingface.co/gofurboyev/orpheus-uz-lora) holds the LoRA adapters; `gofurboyev/orpheus-uz-lora-merged` holds the merged 16-bit model. Both are private.
- Speakers: the model learned `uz_f1` (Uzbek) and `en_aria` (English). Start each prompt with one of them, as in `uz_f1: Assalomu alaykum!`.

## Pipeline

```
generate_dataset_text.py  →  synthesize_dataset.py  →  push_dataset.py  →  modal_finetune.py  →  orpheus_baseline_test.py  →  compare_outputs.py
   text from Wikipedia         text → WAV              upload to Hub         train on Modal          speak test sentences          score with ASR
```

| File | What it does |
|---|---|
| `generate_dataset_text.py` | Writes `dataset/{train,test}/metadata.csv` from Uzbek and English Wikipedia. Train and test rows come from different articles. A rerun only adds the missing rows. |
| `synthesize_dataset.py` | Speaks each row into `wavs/NNNN.wav` at 24 kHz mono. Uzbek rows use `gapiring` on the CPU. English rows use `edge-tts`, which is online and sends the English text to Microsoft. Existing WAVs are skipped. |
| `language.py` | Tells Uzbek from English by counting marker words. |
| `push_dataset.py` | Uploads `dataset/` to the Hub in the `audiofolder` layout. |
| `modal_finetune.py` | Trains on a Modal L4 GPU. It encodes audio to SNAC tokens, trains LoRA (r=64, 3 epochs, lr 2e-4), writes test WAVs and pushes to the Hub. It resumes from the last checkpoint. |
| `finetune_orpheus_latest.ipynb` | The same training for Google Colab. |
| `finetune_orpheus_kaggle.ipynb` | The same training for Kaggle. It pushes checkpoints to the Hub to survive the 12-hour session limit. |
| `orpheus_baseline_test.py` | Speaks 3 English and 5 Uzbek test sentences with any Orpheus model. |
| `compare_outputs.py` | Transcribes two folders of WAVs (`BuzzASR/uzbek` for Uzbek, `whisper-large-v3-turbo` for English) and reports CER/WER against the intended text. |
| `simple-ai-tuning.py` | An unrelated warm-up: compares SmolLM3-3B base and instruct, and explores SmolTalk2. |

`dataset/` and all audio files are git-ignored. Regenerate them with the scripts.

## Setup

Run all commands from the repo root.

```bash
uv sync
uv run hf auth login     # write token: the dataset and model repos are private
```

## 1. Build the dataset

```bash
uv run python src/fine-tuning/generate_dataset_text.py      # --train 5000 --test 250 --english-ratio 0.15
uv run python src/fine-tuning/synthesize_dataset.py         # --splits test --limit 5 for a trial run
uv run python src/fine-tuning/push_dataset.py --repo gofurboyev/uzbek-tts
```

## 2. Train

On Modal:

```bash
uv run modal secret create orpheus-finetune HF_TOKEN=hf_...   # write access
uv run modal run --detach src/fine-tuning/modal_finetune.py
modal app logs orpheus-finetune                                 # follow the run
uv run modal volume get orpheus-finetune samples/lora-r64-lr2e-4 src/fine-tuning/outputs/
```

Loss curves go to the Trackio Space `gofurboyev/orpheus-uz-trackio`. Rerunning with the same `RUN_NAME` resumes training; a new `RUN_NAME` starts over.

Training needs an NVIDIA GPU, because Unsloth and bitsandbytes 4-bit require one. Without Modal, use the Colab or Kaggle notebook.

## 3. Compare with the base model

```bash
# Base model, voice "tara" → outputs/baseline/
uv run python src/fine-tuning/orpheus_baseline_test.py

# Fine-tuned LoRA (needs peft) → outputs/finetuned/
uv run --with peft python src/fine-tuning/orpheus_baseline_test.py \
    --model gofurboyev/orpheus-uz-lora --voice uz=uz_f1,en=en_aria --out outputs/finetuned

# ASR scores → outputs/comparison.csv
uv run python src/fine-tuning/compare_outputs.py
```

On an Apple Silicon Mac, generation takes about 35–60 s per sentence.

### Results (`outputs/comparison.csv`)

| | Base model | Fine-tuned |
|---|---|---|
| Uzbek mean CER | 0.119 | 0.020 |
| English mean CER | 0.050 | 0.050 |

The fine-tuned model said 3 of the 5 Uzbek sentences word-perfect, including "o'zbek", which the base model got wrong. Its Uzbek also sounds closer to normal speed: the base model took 1.2–2.2× as long to say the same sentences. English is unchanged; its only error is ASR writing "25" for "twenty five". Each sentence was generated once with sampling, so treat these numbers as a quick check, and listen to the files too.
