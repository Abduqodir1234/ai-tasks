import os

import gradio as gr
from dotenv import load_dotenv

from dtos.llm_dto import GradioChatHistory
from assistant_runtime import main

load_dotenv(override=True)


def gradioToChatHistory(gradioHistory: list[dict]) -> list[GradioChatHistory]:
    """
    Turn Gradio 6 history into the {role, content: str} messages llm.main expects.
    Gradio stores content as a list of parts ({"type": "text", "text": ...}) and adds
    metadata/options keys that convert_to_messages and combined_question can't use.
    """
    history: list[GradioChatHistory] = []
    for message in gradioHistory:
        content = message["content"]
        if isinstance(content, list):
            content = "\n".join(
                part["text"] for part in content if part.get("type") == "text" and part.get("text")
            )
        if not content:
            continue  # skip file-only or empty messages
        history.append({"role": message["role"], "content": content})
    return history


# Async, so Gradio runs it on its event loop and the assistant's ainvoke calls don't block a thread
async def chat(prompt: str, gradioHistory: list[dict]) -> str:
    try:
        reply = await main(prompt, gradioToChatHistory(gradioHistory))
    except Exception as e:
        # Show the error in the chat instead of Gradio's generic "Error" toast
        print(f"Chat failed: {type(e).__name__}: {e}")
        return f"Sorry, something went wrong: {type(e).__name__}: {e}"
    return reply if isinstance(reply, str) else str(reply)


def authFromEnv() -> list[tuple[str, str]] | None:
    """
    Logins from GRADIO_AUTH in .env, written as "user1:password1,user2:password2".
    None when it isn't set.
    """
    logins = []
    for entry in os.environ.get("GRADIO_AUTH", "").split(","):
        username, separator, password = entry.strip().partition(":")
        if separator and username and password:
            logins.append((username, password))
    return logins or None


auth = authFromEnv()


gr.ChatInterface(
    fn=chat,
    # Gradio 5 defaults to [user, bot] pairs; gradioToChatHistory reads {role, content} messages
    type="messages",
    title="PostHog Assistant",
    description="Ask about PostHog docs and handbook. Answers come from the ingested pages.",
    examples=[
        "How do I set up feature flags in a Next.js app?",
        "What is the difference between product analytics and web analytics?",
        "Why does PostHog exist? What is its mission?",
    ],
    # A public share link is only made when logins are set, so the chat is never open to anyone
).launch(inbrowser=True, share=auth is not None, auth=auth)
