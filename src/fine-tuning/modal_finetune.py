"""Fine-tune Orpheus 3B on Uzbek + English on Modal.

The Modal version of finetune_orpheus_latest.ipynb (Colab): the same data,
sequence format, LoRA settings and hyperparameters, as one GPU function.

1. Download the dataset push_dataset.py uploaded to the Hub.
2. Encode every WAV into SNAC audio tokens (cached in the volume per dataset
   revision, so a resumed or repeated run skips this).
3. Train LoRA adapters with TRL's SFTTrainer, logging to Trackio.
4. Write test sentences as WAVs to the volume.
5. Push the adapters, and the merged 16-bit model, to the Hub.

Checkpoints are kept in a Modal volume. If the run fails or the container is
preempted, Modal retries it and training resumes from the last checkpoint.
A finished or stopped run is resumed the same way by running it again with
the same RUN_NAME; change RUN_NAME to start over.

Setup, from the repo root:
    uv run modal secret create orpheus-finetune HF_TOKEN=hf_...   # write access
    uv run modal run --detach src/fine-tuning/modal_finetune.py

--detach keeps the run going when this terminal closes. Follow it with
`modal app logs orpheus-finetune`, and the curves on the Trackio Space.
Listen to the test sentences:
    uv run modal volume get orpheus-finetune samples/lora-r64-lr2e-4 outputs/
"""

from pathlib import Path

import modal

APP_NAME = "orpheus-finetune"
MODEL = "unsloth/orpheus-3b-0.1-ft-unsloth-bnb-4bit"
SNAC_MODEL = "hubertsiuzdak/snac_24khz"

HUB_DATASET = "gofurboyev/uzbek-tts"
# Fine-tuned model on the Hub: LoRA adapters here, the merged model at HUB_MODEL + "-merged".
HUB_MODEL = "gofurboyev/orpheus-uz-lora"
PUSH_MERGED = True  # also push a standalone 16-bit model (~6.6 GB)
HUB_PRIVATE = True

TRACKIO_PROJECT = "orpheus-uz"
TRACKIO_SPACE = "gofurboyev/orpheus-uz-trackio"
# Names the checkpoint folder and the Trackio run, so a rerun resumes both.
RUN_NAME = "lora-r64-lr2e-4"

SPEAKERS = {"uz": "uz_f1", "en": "en_aria"}
MAX_LENGTH = 2048  # tokens; a 17 s clip is about 1,500
SEED = 3407

# 24 GB, bf16. Batch 2 at 2,048 tokens, as on Colab; an L40S or A100 is faster and costs more.
GPU = "L4"
# Modal's limit for one function call. A longer run continues in the retry.
TIMEOUT = 24 * 60 * 60

VOLUME_DIR = Path("/vol")
CHECKPOINTS_DIR = VOLUME_DIR / "checkpoints" / RUN_NAME
TOKENIZED_DIR = VOLUME_DIR / "tokenized"
SAMPLES_DIR = VOLUME_DIR / "samples" / RUN_NAME
REMOTE_SRC = "/root/fine_tuning"

# Orpheus special tokens and SNAC audio token layout.
START_OF_HUMAN, END_OF_TEXT, END_OF_HUMAN = 128259, 128009, 128260
START_OF_AI, END_OF_AI = 128261, 128262
START_OF_SPEECH, END_OF_SPEECH = 128257, 128258
PAD = 128263
AUDIO_TOKEN_OFFSET, CODEBOOK_SIZE = 128266, 4096
SAMPLE_RATE = 24_000

# Checkpoints, tokenized data and the Hugging Face cache, kept between runs.
volume = modal.Volume.from_name(APP_NAME, create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("unsloth", "snac", "soundfile", "huggingface_hub", "trackio")
    .env({"HF_HOME": str(VOLUME_DIR / "hf")})
    # Last, so code changes don't rebuild the layers above
    .add_local_file(Path(__file__).parent / "language.py", f"{REMOTE_SRC}/language.py")
)

app = modal.App(APP_NAME, image=image)


@app.function(
    gpu=GPU,
    timeout=TIMEOUT,
    retries=modal.Retries(max_retries=2, initial_delay=10.0),
    secrets=[modal.Secret.from_name(APP_NAME)],
    volumes={str(VOLUME_DIR): volume},
)
def train(push: bool = True) -> None:
    import csv
    import os
    import sys

    # Unsloth patches transformers and TRL, so it is imported first.
    from unsloth import FastLanguageModel, is_bfloat16_supported

    import soundfile as sf
    import torch
    from datasets import Dataset, load_from_disk
    from huggingface_hub import snapshot_download
    from snac import SNAC
    from transformers import TrainerCallback
    from transformers.trainer_utils import get_last_checkpoint
    from trl import SFTConfig, SFTTrainer

    sys.path.insert(0, REMOTE_SRC)
    from language import detect_language

    # --- Data -------------------------------------------------------------
    data_dir = Path(snapshot_download(HUB_DATASET, repo_type="dataset"))
    # The snapshot folder is named after the dataset's commit, so new rows get a new cache.
    tokenized = TOKENIZED_DIR / data_dir.name

    def read_split(split):
        with (data_dir / split / "metadata.csv").open(encoding="utf-8") as f:
            rows = [
                {"path": str(data_dir / split / r["file_name"]), "text": r["text"]}
                for r in csv.DictReader(f)
            ]
        for r in rows:
            r["lang"] = detect_language(r["text"])
        return rows

    train_rows, test_rows = read_split("train"), read_split("test")
    print(len(train_rows), "train rows,", len(test_rows), "test rows")
    print({lang: sum(r["lang"] == lang for r in train_rows) for lang in SPEAKERS})

    # --- Model ------------------------------------------------------------
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=MODEL,
        max_seq_length=MAX_LENGTH,
        dtype=None,
        load_in_4bit=True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=64,
        lora_alpha=64,
        lora_dropout=0,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=SEED,
    )
    model.print_trainable_parameters()
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = PAD

    # --- Encode audio into Orpheus tokens ---------------------------------
    snac = SNAC.from_pretrained(SNAC_MODEL).eval().to("cuda")

    @torch.inference_mode()
    def audio_tokens(path):
        audio, rate = sf.read(path, dtype="float32")
        assert rate == SAMPLE_RATE, f"{path}: {rate} Hz, expected {SAMPLE_RATE}"
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        wav = torch.from_numpy(audio)[None, None].to("cuda")
        c0, c1, c2 = [c[0].tolist() for c in snac.encode(wav)]
        tokens = []
        for i in range(len(c0)):
            frame = [c0[i], c1[2 * i], c2[4 * i], c2[4 * i + 1], c1[2 * i + 1], c2[4 * i + 2], c2[4 * i + 3]]
            tokens += [AUDIO_TOKEN_OFFSET + slot * CODEBOOK_SIZE + c for slot, c in enumerate(frame)]
        return tokens

    def tokenize(rows, name):
        examples, too_long = [], 0
        for n, row in enumerate(rows, start=1):
            text_ids = tokenizer.encode(f"{SPEAKERS[row['lang']]}: {row['text']}", add_special_tokens=True)
            ids = (
                [START_OF_HUMAN] + text_ids + [END_OF_TEXT, END_OF_HUMAN, START_OF_AI, START_OF_SPEECH]
                + audio_tokens(row["path"])
                + [END_OF_SPEECH, END_OF_AI]
            )
            # Truncating would cut the end-of-speech tokens, so drop long rows instead.
            if len(ids) > MAX_LENGTH:
                too_long += 1
            else:
                examples.append({"input_ids": ids})
            if n % 500 == 0:
                print(f"{name}: encoded {n}/{len(rows)}")
        print(f"{name}: {len(examples)} examples, {too_long} dropped as longer than {MAX_LENGTH} tokens")
        return Dataset.from_list(examples)

    if (tokenized / "train").exists():
        print(f"Using tokenized data from {tokenized}")
        train_ds, eval_ds = load_from_disk(tokenized / "train"), load_from_disk(tokenized / "test")
    else:
        train_ds, eval_ds = tokenize(train_rows, "train"), tokenize(test_rows, "test")
        train_ds.save_to_disk(tokenized / "train")
        eval_ds.save_to_disk(tokenized / "test")
        volume.commit()

    snac.to("cpu")
    torch.cuda.empty_cache()

    # --- Train ------------------------------------------------------------
    class CommitVolume(TrainerCallback):
        """Commit each checkpoint, so a retry after a crash or preemption sees it."""

        def on_save(self, args, state, control, **kwargs):
            volume.commit()

    config = SFTConfig(
        output_dir=str(CHECKPOINTS_DIR),
        num_train_epochs=3,
        # Effective batch 2 x 4 = 8, as in the notebook.
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        weight_decay=0.01,
        optim="adamw_8bit",
        max_grad_norm=1.0,
        bf16=is_bfloat16_supported(),
        fp16=not is_bfloat16_supported(),
        max_length=MAX_LENGTH,
        packing=False,
        dataset_kwargs={"skip_prepare_dataset": True},  # already tokenized above
        eval_strategy="steps",
        eval_steps=150,
        save_strategy="steps",
        save_steps=150,
        save_total_limit=3,
        load_best_model_at_end=False,  # True would end on the checkpoint with the lowest eval_loss
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=5,
        seed=SEED,
        report_to="trackio",
        project=TRACKIO_PROJECT,
        run_name=RUN_NAME,
        trackio_space_id=TRACKIO_SPACE,
        hub_private_repo=HUB_PRIVATE,  # Trackio makes the Space private too
    )
    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        args=config,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        callbacks=[CommitVolume()],
    )
    checkpoint = get_last_checkpoint(str(CHECKPOINTS_DIR)) if CHECKPOINTS_DIR.exists() else None
    print(f"Resuming from {checkpoint}" if checkpoint else "Starting a new run")
    print(trainer.train(resume_from_checkpoint=checkpoint))

    final_dir = CHECKPOINTS_DIR / "final"
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    volume.commit()
    print(f"Trackio dashboard: https://huggingface.co/spaces/{TRACKIO_SPACE}")

    # --- Test sentences ---------------------------------------------------
    FastLanguageModel.for_inference(model)
    snac.to("cuda")

    def codes_to_audio(tokens):
        tokens = [t - AUDIO_TOKEN_OFFSET for t in tokens[: len(tokens) // 7 * 7]]
        layers = [[], [], []]
        for i in range(0, len(tokens), 7):
            f = [t - slot * CODEBOOK_SIZE for slot, t in enumerate(tokens[i : i + 7])]
            layers[0] += [f[0]]
            layers[1] += [f[1], f[4]]
            layers[2] += [f[2], f[3], f[5], f[6]]
        if any(c < 0 or c >= CODEBOOK_SIZE for layer in layers for c in layer):
            raise ValueError("Model produced out-of-range audio codes")
        with torch.inference_mode():
            audio = snac.decode([torch.tensor(layer, device="cuda")[None] for layer in layers])
        return audio.squeeze().float().cpu().numpy()

    def speak(text):
        prompt = [START_OF_HUMAN] + tokenizer.encode(f"{SPEAKERS[detect_language(text)]}: {text}")
        prompt += [END_OF_TEXT, END_OF_HUMAN]
        input_ids = torch.tensor([prompt], device="cuda")
        out = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=MAX_LENGTH,
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            repetition_penalty=1.1,
            eos_token_id=END_OF_SPEECH,
            pad_token_id=PAD,
        )[0, input_ids.shape[1] :].tolist()
        if START_OF_SPEECH in out:
            out = out[len(out) - out[::-1].index(START_OF_SPEECH) :]
        return codes_to_audio([t for t in out if t >= AUDIO_TOKEN_OFFSET])

    samples = [r["text"] for r in test_rows[:3]] + [
        "Assalomu alaykum! Bugun Toshkentda havo quyoshli.",
        "Hello! This is a quick test after fine-tuning.",
    ]
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    with (SAMPLES_DIR / "samples.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["file_name", "text"])
        for i, text in enumerate(samples, start=1):
            name = f"{i:02d}.wav"
            try:
                sf.write(SAMPLES_DIR / name, speak(text), SAMPLE_RATE)
            except ValueError as err:
                print(f"Sample {i} failed: {err}")
                continue
            writer.writerow([name, text])
    volume.commit()
    print(f"Test sentences: {SAMPLES_DIR}")

    # --- Push to the Hub --------------------------------------------------
    if not push:
        return
    token = os.environ["HF_TOKEN"]
    model.push_to_hub(HUB_MODEL, private=HUB_PRIVATE, token=token)
    tokenizer.push_to_hub(HUB_MODEL, private=HUB_PRIVATE, token=token)
    print(f"Adapters: https://huggingface.co/{HUB_MODEL}")
    if PUSH_MERGED:
        model.push_to_hub_merged(
            f"{HUB_MODEL}-merged", tokenizer, save_method="merged_16bit", private=HUB_PRIVATE, token=token
        )
        print(f"Merged model: https://huggingface.co/{HUB_MODEL}-merged")


@app.local_entrypoint()
def main(push: bool = True):
    train.remote(push=push)
