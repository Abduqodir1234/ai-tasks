"""
Runs the PostHog assistant (llm_as_controller) on Modal, unchanged.

llm_as_controller talks to Ollama at localhost:11434, so the container runs
Ollama itself. The vector store is Postgres: the local Chroma db isn't shipped.

Setup, from src/assistant_in_posthog:
    uv run modal secret create posthog-assistant POSTGRES_URL=... HF_TOKEN=...
    uv run modal run modal_deploy/app.py --prompt "How do I set up feature flags?"
    uv run modal deploy modal_deploy/app.py

Only llm_as_controller and the packages it imports are shipped; the Gradio app,
llm.py, ingest and the evaluation stay local.
"""
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

APP_NAME = "posthog-assistant"
# src/assistant_in_posthog, whose modules llm_as_controller imports as top-level packages
PROJECT_DIR = Path(__file__).parent.parent
REMOTE_PROJECT_DIR = "/root/assistant_in_posthog"
# What llm_as_controller imports, directly or through vector_store (postgres_migration.settings)
CONTROLLER_PACKAGES = ["constants", "dtos", "tools", "utils", "vector_store", "postgres_migration"]
# The model llm_as_controller asks Ollama for; gpt-oss is the 20b one (~14 GB)
OLLAMA_MODEL = "gpt-oss"
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODELS_DIR = "/ollama-models"
HF_CACHE_DIR = "/hf-cache"
# 16 GB. gpt-oss 20b (~13 GB) plus its 32k context, the embedding model and the
# reranker don't all fit, so Ollama runs some layers on the CPU: answers are slower
GPU = "T4"

# Kept in volumes, so they download once instead of on every cold start
ollama_volume = modal.Volume.from_name(f"{APP_NAME}-ollama", create_if_missing=True)
hf_volume = modal.Volume.from_name(f"{APP_NAME}-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("curl", "zstd")
    .run_commands("curl -fsSL https://ollama.com/install.sh | sh")
    .uv_pip_install(
        "langchain-community",
        "langchain-huggingface",
        "langchain-ollama",
        "langchain-postgres==0.0.19",
        "langchain-text-splitters",
        "alembic",
        "psycopg[binary]",
        "python-dotenv",
        "sentence-transformers",
        "torch",
        "trafilatura",
    )
    .env({
        # Chroma's db stays local, so the deployed app reads Postgres
        "VECTOR_STORE": "postgres",
        "OLLAMA_MODELS": OLLAMA_MODELS_DIR,
        "HF_HOME": HF_CACHE_DIR,
    })
    # Last, so code changes don't rebuild the layers above
    .add_local_file(PROJECT_DIR / "llm_as_controller.py", f"{REMOTE_PROJECT_DIR}/llm_as_controller.py")
)
for package in CONTROLLER_PACKAGES:
    # .env files are never shipped: secrets come from the Modal secret
    image = image.add_local_dir(
        PROJECT_DIR / package,
        f"{REMOTE_PROJECT_DIR}/{package}",
        ignore=["**/.env", "**/.env.*", "**/__pycache__"],
    )

app = modal.App(APP_NAME, image=image)


@app.cls(
    gpu=GPU,
    secrets=[modal.Secret.from_name(APP_NAME)],
    volumes={OLLAMA_MODELS_DIR: ollama_volume, HF_CACHE_DIR: hf_volume},
    scaledown_window=300,
    timeout=600,
)
class PostHogAssistant:
    @modal.enter()
    def start(self):
        self.ollama = subprocess.Popen(["ollama", "serve"])
        wait_for_ollama()
        # Returns at once when the model is already in the volume
        subprocess.run(["ollama", "pull", OLLAMA_MODEL], check=True)
        ollama_volume.commit()

        sys.path.insert(0, REMOTE_PROJECT_DIR)
        # Importing loads the embedding model, the reranker and the vector store
        import llm_as_controller

        self.controller = llm_as_controller
        hf_volume.commit()

    # history: earlier turns as [{"role": "user" | "assistant", "content": "..."}]
    # Async, since llm_as_controller is; callers can still use .remote, or .remote.aio to await
    @modal.method()
    async def main(self, prompt: str, history: list | None = None):
        return await self.controller.main(prompt, history or [])

    @modal.method()
    async def answer_question(self, prompt: str, history: list | None = None):
        return await self.controller.answer_question(prompt, history or [])

    @modal.exit()
    def stop(self):
        self.ollama.terminate()


def wait_for_ollama(timeout: float = 60) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            urllib.request.urlopen(OLLAMA_URL, timeout=2)
            return
        except OSError:
            time.sleep(0.5)
    raise RuntimeError(f"Ollama didn't start within {timeout:.0f}s")


@app.local_entrypoint()
def main(prompt: str = "How do I set up feature flags in a Next.js app?"):
    print(PostHogAssistant().main.remote(prompt))
