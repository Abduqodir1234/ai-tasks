# PostHog Assistant

A local chat assistant that answers questions about PostHog from its [docs](https://posthog.com/docs) and [company handbook](https://posthog.com/handbook). Pages are scraped into a Chroma vector database, and a tool-calling LLM searches it before every answer and cites the pages it used. Everything runs locally on Ollama and Hugging Face models. A voice chat (English) talks to the same assistant: you speak, it answers out loud.

## How it works

```
question
  └─ rewrite (gpt-oss)             make the latest message stand alone, using the chat history
      └─ agent (gpt-oss + tools)   must call search_posthog before replying
          └─ search_posthog        up to 8 query variants → Chroma (Qwen3-Embedding-0.6B)
              └─ rerank            BAAI/bge-reranker-v2-m3 cross-encoder → top_k chunks
          └─ answer                grounded in the results only, with source links
```

The agent loop in `llm_as_controller.py` guards against gpt-oss quirks:

- A reply with no search, or an empty reply, is nudged up to `MAX_NUDGES` times. If the model still hasn't searched, the search is run for it with the rewritten prompt.
- After `MAX_TOOL_ROUNDS` tool rounds, the model is asked to answer from the results it already has.
- Tool-call JSON that Ollama can't parse is retried up to `MAX_INVOKE_ATTEMPTS` times.
- An empty final answer is replaced with `EMPTY_ANSWER_FALLBACK`.

## Models

| Model | Where | Used for |
|---|---|---|
| `gpt-oss` (Ollama) | `llm_as_controller.py` | Agent: tool calls and the final answer; prompt rewriting |
| `BAAI/bge-reranker-v2-m3` (Hugging Face) | `llm_as_controller.py`, `llm.py` | Reranking retrieved chunks |
| `Qwen/Qwen3-Embedding-0.6B` (Hugging Face) | ingest and search | Embeddings; searches use its `query` prompt |
| `qwen3:8b` (Ollama) | `ingest.py`, `evaluation/evaluator.py` | Rewriting pages before chunking; LLM judge |
| `qwen3:1.7b` (Ollama) | `voice/utils/fix_transcript.py` | Voice chat: fixing speech-to-text mistakes before the question goes to the agent |
| TinyASR `en-ru-uk` (tinyasr) | `voice/stt.py` | Voice chat: speech to text, on the CPU |
| Kokoro (fastrtc) | `voice/tts.py` | Voice chat: text to speech, voice `af_heart`, on the CPU |
| Silero VAD (fastrtc) | `voice/handler.py` | Voice chat: detecting when the user stops talking |

`llm.py` is the older pipeline without tool calling (`qwen3:8b` answers, `qwen3:1.7b` rewrites). The Gradio app uses `llm_as_controller.py`.

## Project structure

```
assistant_in_posthog/
├── app.py                    # Gradio page: text chat, and voice mode switched on at the bottom
├── assistant_runtime.py      # Runs llm_as_controller locally or on Modal (LLM_RUNTIME)
├── llm_as_controller.py      # Tool-calling agent (used by app.py and the evaluator)
├── llm.py                    # Older fixed pipeline: retrieve → rerank → answer
├── ingest.py                 # Scrape docs + handbook into the vector db
├── vector_db_ui.py           # Gradio UI to inspect the db: stats and a t-SNE plot of the vectors
├── modal_deploy/
│   └── app.py                # llm_as_controller as a Modal class, with Ollama on an A10
├── vector_store/             # Chroma or Postgres behind one interface (VECTOR_STORE)
├── postgres_migration/       # Alembic schema and the Chroma → Postgres copy
├── constants/
│   └── assistant_constant.py # Model names and all prompts
├── tools/
│   └── retrieve_from_rag.py  # Similarity search on the db
├── voice/
│   ├── stt.py                # Speech to text (TinyASR)
│   ├── tts.py                # Text to speech (Kokoro)
│   ├── get_graph.py          # The voice turn as a LangGraph
│   ├── graph.py              # answer() and drop_last_turn(): what voice/handler.py calls
│   └── utils/
│       ├── fix_transcript.py # Fix speech-to-text mistakes with a small LLM
│       └── clean_res.py      # Turn a markdown answer into text that TTS can read
├── utils/
│   ├── llm_utils.py          # Rerank, prompt rewrite, page optimizing
│   ├── split_text.py         # Chunking and page titles on chunks
│   ├── html_cleaner.py       # Fetch a page (Markdown at <url>.md, else cleaned HTML)
│   ├── link_collector.py     # Read page links from the sitemap and llms.txt
│   └── ...
└── evaluation/
    ├── evaluator.py          # Retrieval + answer quality eval with an HTML report
    ├── tests.json            # Tests the evaluator runs by default (now the 5 that failed on Modal)
    ├── tests.full.json       # Full test set
    └── results/              # One folder per run (not committed)
```

The vector db is stored in `src/vector_db`, next to this folder.

## Setup

1. Install the dependencies from the repo root, as described in the [main README](../../README.md).
2. Install [Ollama](https://ollama.com), then pull the models:
   ```bash
   ollama pull gpt-oss
   ollama pull qwen3:8b
   ```
3. Set `HF_TOKEN` in the repo's `.env`. The Hugging Face models download on first run; the reranker is about 2.3 GB.

Run every command below from `src/assistant_in_posthog`.

## 1. Ingest

```bash
uv run python ingest.py
```

This reads the pages listed in `SECTION_SOURCES`:

- `handbook`: the `/handbook/` and `/teams/` pages from the posthog.com sitemap.
- `docs`: the docs pages from `llms.txt`, plus pages that `llms.txt` leaves out: every data pipeline destination, the product overview and SDK reference pages, the pricing and plan pages (`/pricing`, `/platform-packages`, `/enterprise`, `/startups`, `/discounts`, `/feature-matrix`), and the `/compare/` pages.

For each page it:

1. Fetches it as Markdown (`<url>.md`), falling back to cleaned HTML.
2. Rewrites it with `qwen3:8b` so every section has a descriptive heading and makes sense alone. A page over 40,000 chars is rewritten in parts split at headings, each sent with the page outline. A rewrite that fails or comes back too short is dropped, and the original page is kept.
3. Splits it into 1000-char chunks with 200 chars of overlap and starts each chunk with the page title.
4. Stores the chunks with `source`, `title` and `section` (`docs` or `handbook`) metadata.

OpenAPI spec pages and "coming soon" destination pages are skipped (`EXCLUDED_PATHS`). Pages already in the db are skipped too, so to rebuild the db after changing chunking or the rewrite, move `src/vector_db` aside and run the ingest again.

If fetching fails with `URLError: [Errno 8] nodename nor servname provided`, your DNS can't resolve posthog.com. Check for a DNS blocker, or switch to a public resolver such as 1.1.1.1.

## 2. Chat

```bash
uv run python app.py
```

Opens the Gradio chat in your browser.

`LLM_RUNTIME` in `.env` picks where the assistant runs, for the chat and the evaluator:

```
LLM_RUNTIME=local   # llm_as_controller in this process, with local Ollama (the default)
LLM_RUNTIME=modal   # the PostHogAssistant class deployed to Modal
```

To look inside the db:

```bash
uv run python vector_db_ui.py
```

### Voice chat

Switch on **Voice mode** at the bottom of the chat page (`uv run python app.py`): talk, pause, and the assistant answers out loud. The voice chat has its own history, separate from the text chat's. It works on localhost only: WebRTC over the public share link would need HTTPS and a TURN server. The page shows a transcript of both sides, with the answer's links. It also needs `qwen3:1.7b` in Ollama (`ollama pull qwen3:1.7b`).

```
mic → FastRTC (WebRTC, pause detection) → TinyASR (speech to text) → LangGraph → Kokoro (text to speech) → speaker
```

The LangGraph in `voice/get_graph.py` runs once per turn:

```
START → fix_transcript → main → cleanup_text → save_turn → END
```

- `fix_transcript`: a small Ollama model fixes speech-to-text mistakes, such as "post hog" → "PostHog" or "next JS" → "Next.js", and drops filler words. If it fails, the transcript is used as it is.
- `main`: the same `assistant_runtime.main` as the text chat, so `LLM_RUNTIME` applies here too.
- `cleanup_text`: turns the markdown answer into text to speak. Code blocks become "The code is shown on screen", links become "the link on screen", and tables are read row by row. The full answer is shown in the transcript.
- `save_turn`: adds the question and answer to the session's history. Each browser connection is one `thread_id` in an `InMemorySaver`. The history is written only in this last node, so an interrupted turn is never saved.

`voice/handler.py` plays a filler line ("One moment, let me check the docs.") while the answer is written, and another every 8s. It waits at most 60s for the answer, and speaks an apology when it fails or times out. Talking over the assistant stops its audio as soon as you start talking. It cancels the answer if it is still being written, and drops the turn from the history if it was still being spoken.

Pause detection checks 3s of audio at a time (`AlgoOptions` in `voice/handler.py`): a chunk with over 2s of speech starts a turn, and a later chunk with under 1s of speech ends it. So anything under about 2s of speech gets no answer, and a reply can start up to about 3s after you stop talking.

Settings in `.env`, all optional:

```
STT_MODEL=en-ru-uk               # a tinyasr model ID with English: en-ru-uk, en-es-it-pt, en-fa or en-km
STT_THREADS=4                    # CPU threads for speech to text
TTS_VOICE=af_heart               # a Kokoro voice
FIX_TRANSCRIPT_MODEL=qwen3:1.7b  # the Ollama model for fix_transcript; qwen3:8b fixes more, in about 1s
OLLAMA_URL=http://localhost:11434
```

Models download on the first run: the TinyASR recognizer and its VAD (about 35 MB, from GitHub, checked by SHA-256) and the Kokoro ONNX files from Hugging Face. Kokoro's first load can take about 2 minutes.

Limits of v1: English only; one user at a time; localhost only (WebRTC from another machine needs HTTPS and a TURN server); history is lost when the page reloads.

## 3. Evaluate

```bash
uv run python -m evaluation.evaluator                                  # tests.json
uv run python -m evaluation.evaluator --tests evaluation/tests.full.json
uv run python -m evaluation.evaluator --limit 5                        # first 5 tests
uv run python -m evaluation.evaluator --index 3                        # one test, with full answer and judge feedback
uv run python -m evaluation.evaluator --runtime modal                  # against the Modal deployment
```

`--runtime` overrides `LLM_RUNTIME` for that run, and `results.json` records which one answered. The judge always runs on local Ollama.

Each test is a JSON object; only `question` and `reference_answer` are required:

```json
{"question": "...", "reference_answer": "...", "keywords": ["..."], "source": "https://posthog.com/handbook/...", "category": "how_to"}
```

Each test is scored on:

- **Retrieval:** MRR and nDCG of the `source` page, keyword coverage, and whether the source was retrieved and cited.
- **Answer:** an LLM judge (`qwen3:8b`, change it with `--judge-model`) scores accuracy, completeness, relevance and clarity from 1 to 5 against the reference answer.

Results go to `evaluation/results/<timestamp>/` as `results.json` and `report.html`.

The evaluator imports `llm_as_controller` once per run, so code and prompt changes take effect on the next run.

## 4. Deploy to Modal

`modal_deploy/app.py` runs `llm_as_controller` unchanged inside a Modal class (`PostHogAssistant`), with methods `main` and `answer_question`. Only `llm_as_controller.py` and the packages it imports are shipped; `.env` files never are.

- Ollama runs in the container, since `llm_as_controller` calls it at `localhost:11434`. `gpt-oss` and the Hugging Face models are cached in Modal volumes, so only the first start downloads them.
- GPU: `A10` (24 GB). `gpt-oss` 20b with a 32k context, the embedding model and the reranker fit on the GPU. On a `T4` (16 GB) Ollama ran some layers on the CPU and answers took ~40-50 s.
- The vector store is Postgres (`VECTOR_STORE=postgres` is set in the image): the local Chroma db isn't shipped. The Postgres server must be reachable from Modal, so not `localhost`.

```bash
uv run modal secret create posthog-assistant POSTGRES_URL=... HF_TOKEN=...
uv run modal run modal_deploy/app.py --prompt "How do I set up feature flags?"   # one question
uv run modal deploy modal_deploy/app.py
```

Then set `LLM_RUNTIME=modal` to send the chat and the evaluator to it.
