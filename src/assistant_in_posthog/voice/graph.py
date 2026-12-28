"""
The LangGraph part of the voice app: the user's to write. voice/handler.py calls only
answer() and drop_last_turn(), so keep those signatures.

The graph itself is in voice/get_graph.py.
"""
from langchain_core.messages import RemoveMessage
from langchain_core.runnables import RunnableConfig

from dtos.voice_dto import VoiceAnswer
from voice.get_graph import GraphInputDto, graph


def _config(session_id: str) -> RunnableConfig:
    """Each session is one thread in the graph's checkpointer."""
    return {"configurable": {"thread_id": session_id}}


async def answer(session_id: str, transcript: str) -> VoiceAnswer:
    """
    Answer one turn of a session: the transcript is what the user just said.
    The graph saves the turn in its last node, so cancelling this (the user
    interrupted) saves nothing.
    """
    graph_input: GraphInputDto = {"transcript": transcript}
    res = await graph.ainvoke(graph_input, _config(session_id))
    return {"text": res["text"], "speech": res["speech"]}


def drop_last_turn(session_id: str) -> None:
    """Remove the session's last user and assistant messages: the user cut the answer off."""
    config = _config(session_id)
    messages = graph.get_state(config).values.get("histories", [])
    if messages:
        graph.update_state(config, {"histories": [RemoveMessage(id=m.id) for m in messages[-2:]]})
