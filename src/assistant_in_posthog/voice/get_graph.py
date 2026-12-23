"""
The voice turn as a LangGraph: START → fix_transcript → main → cleanup_text → save_turn → END.

Each session is one thread_id: InMemorySaver keeps its history between turns.
The history is written only in save_turn, the last node, so a turn the user
interrupts (the run is cancelled before it ends) is never saved.
"""
from typing import Annotated, NotRequired, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from assistant_runtime import main
from dtos.llm_dto import GradioChatHistory
from voice.utils.clean_res import to_speech
from voice.utils.fix_transcript import fix_transcript


class StateGraphDto(TypedDict):
    # Not set on a session's first turn; earlier turns after that, kept by InMemorySaver
    histories: NotRequired[Annotated[list[AnyMessage], add_messages]]
    transcript: str  # input: what the user just said this turn, as speech-to-text wrote it
    question: str    # the transcript with speech-to-text mistakes fixed; what main answers
    text: str        # main's full answer, shown in the transcript
    speech: str      # the answer cleaned up for TTS


class GraphInputDto(TypedDict):
    """What answer() passes in each turn; the rest of the state comes from the checkpointer and the nodes."""
    transcript: str


def to_chat_history(messages: list[AnyMessage]) -> list[GradioChatHistory]:
    """add_messages stores HumanMessage/AIMessage objects; main wants {role, content} dicts."""
    return [
        {"role": "user" if message.type == "human" else "assistant", "content": str(message.content)}
        for message in messages
    ]


async def call_fix_transcript(state: StateGraphDto):
    return {"question": await fix_transcript(state["transcript"])}


async def call_main(state: StateGraphDto):
    reply = await main(state["question"], to_chat_history(state.get("histories", [])))
    return {"text": reply if isinstance(reply, str) else str(reply)}


async def cleanup_text(state: StateGraphDto):
    return {"speech": await to_speech(state["text"])}


def save_turn(state: StateGraphDto):
    """add_messages appends these two messages to the saved history."""
    return {"histories": [
        {"role": "user", "content": state["question"]},
        {"role": "assistant", "content": state["text"]},
    ]}


builder = StateGraph(StateGraphDto, input_schema=GraphInputDto)
builder.add_node("fix_transcript", call_fix_transcript)
builder.add_node("main", call_main)
builder.add_node("cleanup_text", cleanup_text)
builder.add_node("save_turn", save_turn)
builder.add_edge(START, "fix_transcript")
builder.add_edge("fix_transcript", "main")
builder.add_edge("main", "cleanup_text")
builder.add_edge("cleanup_text", "save_turn")
builder.add_edge("save_turn", END)

graph = builder.compile(checkpointer=InMemorySaver())
