"""
The voice mode of app.py: one turn of voice chat, run by FastRTC.

Browser <-> WebRTC <-> FastRTC: ReplyOnPause waits for the user to stop talking,
then respond() transcribes the turn (Moonshine), gets the answer from voice/graph.py,
and speaks it (Kokoro). A filler line plays while the answer is being written.

Import after load_dotenv: assistant_runtime reads LLM_RUNTIME, and voice reads its settings.
"""
import asyncio
import random
import time
from dataclasses import dataclass, field

import numpy as np
from fastrtc import AdditionalOutputs, AlgoOptions, ReplyOnPause, get_current_context
from fastrtc.utils import split_output

import assistant_runtime
from dtos.voice_dto import VoiceAnswer
from voice import graph, stt, tts

FILLER_LINES = [
    "One moment, let me check the docs.",
    "Good question. Let me look that up.",
    "Give me a second, I'm searching the docs.",
]
# Another filler plays when the answer is still not ready this long after the last one ended
FILLER_REPEAT_S = 8
# The longest wait for an answer, including the wait for another session's answer
ANSWER_TIMEOUT_S = 60
ERROR_LINE = "Sorry, something went wrong. Please try again."
# How often respond() hands control back to FastRTC while it waits for the answer.
# FastRTC's audio loop blocks on each step of respond(), so a step must stay short
# for a new turn (the user interrupting) to start without waiting for the old answer.
POLL_S = 0.2

# v1 is single-user: one answer is written at a time, since Ollama runs one request at a time
answer_lock = asyncio.Semaphore(1)


@dataclass
class Session:
    """State of one browser connection (one webrtc_id)."""
    turn: int = 0
    task: asyncio.Task | None = None  # the graph.answer call of the latest turn
    answer_saved: bool = False        # the latest turn's answer is in the graph's history
    playback_ends_at: float = 0.0     # when the latest answer's audio should finish playing
    chat: list[dict] = field(default_factory=list)  # the transcript shown in the page


sessions: dict[str, Session] = {}
filler_clips: list[tuple[int, np.ndarray]] = []


def warmup() -> None:
    """Load every model before the page opens, so the first turn doesn't wait for downloads."""
    started = time.monotonic()
    stt.load()
    tts.load()
    filler_clips.extend(tts.synthesize(line) for line in FILLER_LINES)
    # Imports the configured runtime: locally, that loads the reranker, embeddings and vector store
    assistant_runtime._functions()
    print(f"Warmup done in {time.monotonic() - started:.1f}s")


def handle_previous_turn(session_id: str, session: Session) -> None:
    """
    A new turn started. If the previous answer was still being written, cancel it: graph.answer
    saves nothing when cancelled. If its audio was still playing, the user cut it off, so drop
    that turn from the history. The server can't see what the browser played, so "still playing"
    is estimated from the audio length.
    """
    if session.task and not session.task.done():
        session.task.cancel()
        print("Interrupted while thinking: answer cancelled")
    elif session.answer_saved and time.monotonic() < session.playback_ends_at:
        graph.drop_last_turn(session_id)
        if session.chat and session.chat[-1]["role"] == "assistant":
            session.chat[-1]["content"] += "\n\n*(interrupted)*"
        print("Interrupted while speaking: turn dropped from history")
    session.answer_saved = False
    session.playback_ends_at = 0.0


async def answer_with_limits(session_id: str, transcript: str) -> VoiceAnswer:
    async with answer_lock:
        return await asyncio.wait_for(graph.answer(session_id, transcript), ANSWER_TIMEOUT_S)


async def respond(audio: tuple[int, np.ndarray]):
    """One turn: called by ReplyOnPause with the audio of what the user just said."""
    session_id = get_current_context().webrtc_id
    session = sessions.setdefault(session_id, Session())
    handle_previous_turn(session_id, session)
    session.turn += 1
    turn = session.turn
    started = time.monotonic()

    try:
        transcript = await asyncio.to_thread(stt.transcribe, *audio)
    except Exception as e:
        print(f"STT failed: {type(e).__name__}: {e}")
        return
    stt_s = time.monotonic() - started
    if not transcript:
        print(f"Turn {turn}: no speech in the audio, skipped")
        return
    session.chat.append({"role": "user", "content": transcript})
    yield AdditionalOutputs(list(session.chat))

    task = asyncio.create_task(answer_with_limits(session_id, transcript))
    session.task = task

    filler = random.choice(filler_clips)
    yield filler
    next_filler_at = time.monotonic() + tts.duration(filler) + FILLER_REPEAT_S
    while not task.done():
        await asyncio.wait({task}, timeout=POLL_S)
        if session.turn != turn:
            return  # a newer turn took over; it cancelled this answer
        if not task.done() and time.monotonic() >= next_filler_at:
            filler = random.choice(filler_clips)
            yield filler
            next_filler_at = time.monotonic() + tts.duration(filler) + FILLER_REPEAT_S
        else:
            yield None  # nothing to play yet: hand control back to FastRTC
    answer_s = time.monotonic() - started - stt_s

    try:
        result = task.result()
        speech = result["speech"]
        session.chat.append({"role": "assistant", "content": result["text"]})
        session.answer_saved = True
    except asyncio.CancelledError:
        return
    except Exception as e:  # includes TimeoutError from ANSWER_TIMEOUT_S
        print(f"Turn {turn}: answer failed: {type(e).__name__}: {e}")
        speech = ERROR_LINE
        session.chat.append({"role": "assistant", "content": ERROR_LINE})
    yield AdditionalOutputs(list(session.chat))

    first_audio_s = None
    async for chunk in tts.speak(speech):
        if session.turn != turn:
            return
        now = time.monotonic()
        if first_audio_s is None:
            first_audio_s = now - started - stt_s - answer_s
            session.playback_ends_at = now
        session.playback_ends_at += tts.duration(chunk)
        yield chunk
    print(
        f"Turn {turn}: stt {stt_s:.2f}s, answer {answer_s:.2f}s, "
        f"first answer audio {first_audio_s or 0:.2f}s after the answer, total {time.monotonic() - started:.2f}s"
    )


class BargeInReplyOnPause(ReplyOnPause):
    """
    ReplyOnPause stops the reply only when the user's interrupting turn ends (a pause after
    speech), so the answer keeps playing while they talk. This stops the audio as soon as
    voice detection says they started talking; the turn itself still starts at the pause.
    """

    def receive(self, frame: tuple[int, np.ndarray]) -> None:
        was_talking = self.state.started_talking
        super().receive(frame)
        if self.can_interrupt and not was_talking and self.state.started_talking:
            # Drop the audio already queued for the browser: a whole answer is synthesized
            # faster than it plays, so most of it is usually waiting there
            self.clear_queue()

    def emit(self):
        output = super().emit()
        if self.can_interrupt and self.state.started_talking:
            # The old reply runs until the pause closes it: drop its audio, keep the transcript
            audio, additional_outputs = split_output(output)
            if audio is not None:
                return additional_outputs
        return output

    def copy(self):
        # ReplyOnPause.copy builds a plain ReplyOnPause; FastRTC copies the handler per connection
        return BargeInReplyOnPause(
            self.fn,
            self.startup_fn,
            self.algo_options,
            self.model_options,
            self.can_interrupt,
            self.expected_layout,
            self.output_sample_rate,
            self.output_frame_size,
            self.input_sample_rate,
            self.model,
            self.needs_args,
        )


def make_handler() -> BargeInReplyOnPause:
    """The FastRTC handler for app.py's WebRTC component."""
    return BargeInReplyOnPause(
        respond,
        can_interrupt=True,
        # Voice detection checks 3s of audio at a time: a chunk with over 2s of speech starts
        # a turn, and a later chunk with under 1s of speech ends it. Shorter utterances never
        # start a turn, and a reply can start up to about 3s after the user stops talking.
        algo_options=AlgoOptions(audio_chunk_duration=1.5, started_talking_threshold=1.0, speech_threshold=1.0),
    )
