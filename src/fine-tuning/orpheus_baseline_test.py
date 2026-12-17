"""Baseline check for Orpheus-TTS 3B before Uzbek fine-tuning.

Generates the same set of English and Uzbek sentences with the pretrained
model and saves WAV files, so later fine-tuned checkpoints can be compared
by ear against this baseline.

Run:
    uv run python src/fine-tuning/orpheus_baseline_test.py
    uv run --with peft python src/fine-tuning/orpheus_baseline_test.py \
        --model gofurboyev/orpheus-uz-lora --voice uz=uz_f1,en=en_aria --out outputs/finetuned

A LoRA repo loads on top of its base model, which needs peft. The fine-tuned
model was trained with the speakers uz_f1 and en_aria, not tara.

The default is Unsloth's 4-bit copy of orpheus-3b-0.1-ft, which needs
bitsandbytes. The canopylabs originals are gated: accept the license on
Hugging Face and run `huggingface-cli login` before using them.
"""

import argparse
import time
from pathlib import Path

import soundfile as sf
import torch
from snac import SNAC
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "unsloth/orpheus-3b-0.1-ft-unsloth-bnb-4bit"
SNAC_MODEL = "hubertsiuzdak/snac_24khz"
SAMPLE_RATE = 24_000

# Orpheus special tokens
START_OF_HUMAN = 128259
END_OF_TEXT = 128009
END_OF_HUMAN = 128260
START_OF_SPEECH = 128257
END_OF_SPEECH = 128258
AUDIO_TOKEN_OFFSET = 128266
CODEBOOK_SIZE = 4096

ENGLISH_SAMPLES = [
    "Hello! This is a quick test of the text to speech model.",
    "The weather in Tashkent is sunny today, with a high of twenty five degrees.",
    "Could you please send me the report by Friday afternoon?",
]

UZBEK_SAMPLES = [
    "Assalomu alaykum! Bu nutq sintezi modelining sinovi.",
    "Bugun Toshkentda havo quyoshli, harorat yigirma besh daraja.",
    "Iltimos, hisobotni juma kuni tushdan keyin yuboring.",
    "O'zbekiston poytaxti Toshkent shahri hisoblanadi.",
    "Men o'zbek tilida gapirishni yaxshi ko'raman.",
]


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def build_input_ids(tokenizer, text: str, voice: str | None) -> torch.Tensor:
    prompt = f"{voice}: {text}" if voice else text
    text_ids = tokenizer(prompt, return_tensors="pt").input_ids
    start = torch.tensor([[START_OF_HUMAN]])
    end = torch.tensor([[END_OF_TEXT, END_OF_HUMAN]])
    return torch.cat([start, text_ids, end], dim=1)


def extract_audio_codes(generated: torch.Tensor) -> list[int]:
    """Keep the tokens after the last start-of-speech marker, as SNAC codes."""
    row = generated[0]
    starts = (row == START_OF_SPEECH).nonzero(as_tuple=True)[0]
    if len(starts) > 0:
        row = row[starts[-1].item() + 1 :]
    row = row[row != END_OF_SPEECH]
    usable = (len(row) // 7) * 7
    return [t - AUDIO_TOKEN_OFFSET for t in row[:usable].tolist()]


def codes_to_audio(snac_model: SNAC, codes: list[int], device: str):
    """Split interleaved 7-token frames into SNAC's 3 codebook layers and decode."""
    layer_1, layer_2, layer_3 = [], [], []
    for i in range(len(codes) // 7):
        f = codes[7 * i : 7 * i + 7]
        layer_1.append(f[0])
        layer_2.append(f[1] - 1 * CODEBOOK_SIZE)
        layer_3.append(f[2] - 2 * CODEBOOK_SIZE)
        layer_3.append(f[3] - 3 * CODEBOOK_SIZE)
        layer_2.append(f[4] - 4 * CODEBOOK_SIZE)
        layer_3.append(f[5] - 5 * CODEBOOK_SIZE)
        layer_3.append(f[6] - 6 * CODEBOOK_SIZE)

    all_codes = layer_1 + layer_2 + layer_3
    if any(c < 0 or c >= CODEBOOK_SIZE for c in all_codes):
        raise ValueError("Model produced out-of-range audio codes")

    layers = [
        torch.tensor(layer, device=device).unsqueeze(0)
        for layer in (layer_1, layer_2, layer_3)
    ]
    with torch.inference_mode():
        audio = snac_model.decode(layers)
    return audio.squeeze().float().cpu().numpy()


def synthesize(model, tokenizer, snac_model, text, voice, device, max_new_tokens):
    input_ids = build_input_ids(tokenizer, text, voice).to(device)
    attention_mask = torch.ones_like(input_ids)
    with torch.inference_mode():
        generated = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.6,
            top_p=0.95,
            repetition_penalty=1.1,
            eos_token_id=END_OF_SPEECH,
            pad_token_id=END_OF_SPEECH,
        )
    codes = extract_audio_codes(generated[:, input_ids.shape[1] :])
    if not codes:
        raise ValueError("Model produced no audio tokens")
    return codes_to_audio(snac_model, codes, device)


def parse_voices(spec: str) -> dict[str, str | None]:
    """'tara' gives every language one voice; 'uz=uz_f1,en=en_aria' sets one per language."""
    if "=" not in spec:
        return {"en": spec or None, "uz": spec or None}
    voices = dict(part.split("=", 1) for part in spec.split(","))
    return {lang: voices.get(lang) or None for lang in ("en", "uz")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default=DEFAULT_MODEL, help="HF id or local checkpoint")
    parser.add_argument(
        "--voice",
        default="tara",
        help="Speaker name prefix for -ft models, or one per language as 'uz=uz_f1,en=en_aria'; "
        "'' for none (pretrained models have no named voices)",
    )
    parser.add_argument("--out", default="outputs/baseline", help="Output folder for WAVs")
    parser.add_argument("--max-new-tokens", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    voices = parse_voices(args.voice)
    device = pick_device()
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"Device: {device}, dtype: {dtype}")
    torch.manual_seed(args.seed)

    out_dir = Path(__file__).parent / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.model} ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    # bnb-4bit checkpoints carry their own quantization config and cannot be
    # moved with .to(), so place them with device_map instead.
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map=device)
    model.eval()
    snac_model = SNAC.from_pretrained(SNAC_MODEL).eval().to(device)

    samples = [("en", t) for t in ENGLISH_SAMPLES] + [("uz", t) for t in UZBEK_SAMPLES]
    for i, (lang, text) in enumerate(samples, start=1):
        path = out_dir / f"{lang}_{i:02d}.wav"
        t0 = time.perf_counter()
        try:
            audio = synthesize(
                model, tokenizer, snac_model, text, voices[lang], device, args.max_new_tokens
            )
        except ValueError as err:
            print(f"[{lang}] FAILED {text!r}: {err}")
            continue
        sf.write(path, audio, SAMPLE_RATE)
        secs = len(audio) / SAMPLE_RATE
        print(f"[{lang}] {secs:5.1f}s audio in {time.perf_counter() - t0:5.1f}s -> {path.name}  {text}")

    print(f"\nDone. Listen to the files in {out_dir}")


if __name__ == "__main__":
    main()
