"""
The PostHog assistant's page: a text chat, and a voice mode switched on at the bottom.

Run from src/assistant_in_posthog:  uv run app.py
"""
import os

import gradio as gr
from dotenv import load_dotenv
from fastrtc import WebRTC

load_dotenv(override=True)

# Imported after load_dotenv: assistant_runtime reads LLM_RUNTIME, voice reads its settings
from assistant_runtime import main
from dtos.llm_dto import GradioChatHistory
from voice import handler as voice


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


def showMode(voiceMode: bool):
    """Show the text chat or the voice chat, whichever the switch picks."""
    return gr.Column(visible=not voiceMode), gr.Column(visible=voiceMode)


with gr.Blocks(title="PostHog Assistant") as demo:
    with gr.Column() as textPanel:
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
        )

    # The voice chat keeps its own history (voice/graph.py), separate from the text chat's
    with gr.Column(visible=False) as voicePanel:
        gr.Markdown("## PostHog Voice Assistant\nTalk, pause, and the assistant answers out loud.")
        transcript = gr.Chatbot(type="messages", label="Transcript", height=400)
        # full_screen=False: the default fills the whole page with its wave and squeezes the mic
        # button against what's below it. This is the layout FastRTC's own UI uses with a chatbot
        voiceStream = WebRTC(
            label="Voice",
            mode="send-receive",
            modality="audio",
            full_screen=False,
            button_labels={"start": "Start talking", "stop": "Stop", "waiting": "Connecting..."},
        )
    voiceStream.stream(fn=voice.make_handler(), inputs=[voiceStream], outputs=[voiceStream])
    voiceStream.on_additional_outputs(lambda _old, new: new, inputs=[transcript], outputs=[transcript])

    voiceMode = gr.Checkbox(label="Voice mode", value=False)
    voiceMode.change(showMode, inputs=voiceMode, outputs=[textPanel, voicePanel])


if __name__ == "__main__":
    # Loads the speech models and the assistant before the page opens
    voice.warmup()
    # A public share link is only made when logins are set, so the chat is never open to anyone.
    # Voice mode works on localhost only: WebRTC elsewhere needs HTTPS and a TURN server
    demo.launch(inbrowser=True, share=auth is not None, auth=auth)
