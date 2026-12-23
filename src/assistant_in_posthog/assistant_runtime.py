"""
Where the assistant (llm_as_controller) runs, picked by LLM_RUNTIME in .env:
    local  in this process, with Ollama at localhost:11434 (the default)
    modal  in the PostHogAssistant class deployed with modal_deploy/app.py

main and answer_question are async and match llm_as_controller's, so callers never branch on it.
"""
import os
from functools import cache
from typing import Any, Awaitable, Callable

from dotenv import load_dotenv
from langchain_core.documents import Document

from dtos.llm_dto import GradioChatHistory

LOCAL = "local"
MODAL = "modal"

# Without override, so LLM_RUNTIME set in the shell (or by evaluator --runtime) wins over .env
load_dotenv()


def configured_runtime() -> str:
    """LLM_RUNTIME from the environment, "local" when unset."""
    runtime = os.environ.get("LLM_RUNTIME", LOCAL).strip().lower()
    if runtime not in (LOCAL, MODAL):
        raise ValueError(f"LLM_RUNTIME must be {LOCAL!r} or {MODAL!r}, not {runtime!r}")
    return runtime


@cache
def _functions() -> tuple[Callable[..., Awaitable], Callable[..., Awaitable]]:
    """
    (main, answer_question) for LLM_RUNTIME. Each runtime is imported only when
    picked: local loads the models and the vector store, modal loads neither.
    """
    if configured_runtime() == MODAL:
        import modal

        from modal_deploy.app import APP_NAME, PostHogAssistant

        # The deployed class, looked up by name; calls run in Modal's containers.
        # .remote.aio is the awaitable form of .remote
        assistant = modal.Cls.from_name(APP_NAME, PostHogAssistant.__name__)()
        print(f"Assistant: Modal app {APP_NAME!r}")
        return assistant.main.remote.aio, assistant.answer_question.remote.aio

    import llm_as_controller

    print("Assistant: local")
    return llm_as_controller.main, llm_as_controller.answer_question


async def main(prompt: str, history: list[GradioChatHistory] = []) -> str | list[str | dict[Any, Any]]:
    return await _functions()[0](prompt, history)


async def answer_question(prompt: str, history: list[GradioChatHistory] = []) -> tuple[str | list[str | dict[Any, Any]], list[Document]]:
    return await _functions()[1](prompt, history)
