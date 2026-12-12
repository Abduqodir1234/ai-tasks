import os
import shutil
import uuid
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv

from dtos.llm_dto import GradioChatHistory
from assistant_runtime import main
from utils.text_to_speech import preload as preloadVoices, speak_stream
from utils.voice_to_text import preload, transcribe

load_dotenv(override=True)

# Gradio keeps recordings in a temp cache that gets cleaned up, so copy them here
RECORDINGS = Path(__file__).parent / "recordings"
RECORDINGS.mkdir(exist_ok=True)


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


def saveRecording(path: str) -> Path:
    saved = RECORDINGS / f"{uuid.uuid4().hex}{Path(path).suffix}"
    shutil.copy(path, saved)
    return saved


def speechToText(value: dict):
    """
    Runs when the chat box changes. When a mic recording was just added to it, save
    the recording, transcribe it in the language it was spoken in, and put the text
    in the box in its place, so it can be checked before sending.
    Any other change is skipped, which also stops this from re-running on its own output.
    While transcribing, the box shows "Transcribing..." and is locked.
    """
    files = (value or {}).get("files") or []
    if not files:
        yield gr.skip()
        return
    typed = (value.get("text") or "").strip()
    yield gr.MultimodalTextbox(value={"text": f"{typed} 🎙️ Transcribing...".strip(), "files": []}, interactive=False)
    try:
        transcript = transcribe(str(saveRecording(files[-1])))
    except Exception as e:
        print(f"Transcribe failed: {type(e).__name__}: {e}")
        gr.Warning(f"Couldn't transcribe the recording: {type(e).__name__}: {e}")
        transcript = ""
    yield gr.MultimodalTextbox(value={"text": f"{typed} {transcript}".strip(), "files": []}, interactive=True)


async def readLastAnswer(gradioHistory: list[dict]):
    """Speak the assistant's latest answer, streamed to the player a sentence or so at a time."""
    answers = [m["content"] for m in gradioToChatHistory(gradioHistory or []) if m["role"] == "assistant"]
    if not answers:
        gr.Warning("There is no answer to read yet.")
        return
    try:
        async for audio in speak_stream(answers[-1]):
            yield audio
    except Exception as e:
        print(f"Text to speech failed: {type(e).__name__}: {e}")
        gr.Warning(f"Couldn't read the answer aloud: {type(e).__name__}: {e}")


def chat(message: dict, gradioHistory: list[dict]) -> str:
    """message is {"text": str, "files": []}; recordings are already turned into text by speechToText."""
    try:
        reply = main(message.get("text") or "", gradioToChatHistory(gradioHistory))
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


preload()
preloadVoices()

with gr.Blocks(title="PostHog Assistant") as demo:
    chatInterface = gr.ChatInterface(
        fn=chat,
        multimodal=True,
        # The mic button sits inside the chat box
        textbox=gr.MultimodalTextbox(sources=["microphone"], placeholder="Type or record a question..."),
        title="PostHog Assistant",
        description="Ask about PostHog docs and handbook. Answers come from the ingested pages.",
        examples=[
            "How do I set up feature flags in a Next.js app?",
            "What is the difference between product analytics and web analytics?",
            "Why does PostHog exist? What is its mission?",
        ],
    )
    # Fires on every keystroke too; those return gr.skip() at once, so hide the spinner
    chatInterface.textbox.change(
        speechToText, inputs=chatInterface.textbox, outputs=chatInterface.textbox, show_progress="hidden"
    )

    readButton = gr.Button("🔊 Read the last answer", size="sm")
    answerAudio = gr.Audio(label="Answer", autoplay=True, interactive=False, streaming=True)
    readButton.click(readLastAnswer, inputs=chatInterface.chatbot, outputs=answerAudio)

# A public share link is only made when logins are set, so the chat is never open to anyone
demo.launch(inbrowser=True, share=auth is not None, auth=auth)
