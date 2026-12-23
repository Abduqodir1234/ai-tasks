from typing import TypedDict


class VoiceAnswer(TypedDict):
    text: str    # the full answer, shown in the transcript (markdown and links kept)
    speech: str  # the same answer cleaned up to be read aloud (no markdown, code or URLs)
