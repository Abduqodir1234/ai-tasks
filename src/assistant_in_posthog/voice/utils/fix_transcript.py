"""
Fix speech-to-text mistakes in a transcript before it reaches the assistant.

The speech-to-text model writes what it hears: product names split or misspelled ("post hog", "next JS"),
filler words ("um", "you know"), repeated words and missing punctuation. A small local
model rewrites the transcript into the question the user meant, without changing its meaning.
On any failure the transcript is used as it is.
"""
import os

from langchain_ollama import ChatOllama
from pydantic import BaseModel, Field

from utils.llm_utils import OLLAMA_ASYNC_CLIENT_KWARGS

FIX_TRANSCRIPT_MODEL = os.environ.get("FIX_TRANSCRIPT_MODEL", "qwen3:1.7b")
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")

FIX_TRANSCRIPT_PROMPT = """You fix speech-to-text transcripts of questions about PostHog, the product analytics platform.
The text was transcribed from speech, so it can have misheard or split words, wrong spelling of product and
technology names, filler words, repeated words and missing punctuation.

Rewrite it as the question the user meant:
- Fix misheard words and names, for example "post hog" -> "PostHog", "next JS" -> "Next.js", "feature flag" stays "feature flag".
- Remove filler words (um, uh, like, you know) and repeated words.
- Add punctuation and capitalization.
- Keep the user's meaning, wording and language. Never answer the question, add facts or add new details.
- If the text is already correct, return it unchanged.

Examples:
Input: um how does post hog session replay you know work
Output: How does PostHog session replay work?
Input: how do I set up feature flags in a next JS app
Output: How do I set up feature flags in a Next.js app?
Input: what is the the pricing for for product analytics
Output: What is the pricing for product analytics?
Input: uh can I can I self host it
Output: Can I self-host it?"""


class FixedTranscript(BaseModel):
    text: str = Field(description="The corrected transcript, as one question or statement")


_llm = ChatOllama(
    async_client_kwargs=OLLAMA_ASYNC_CLIENT_KWARGS,
    base_url=OLLAMA_URL,
    model=FIX_TRANSCRIPT_MODEL,
    temperature=0,
    reasoning=False,
).with_structured_output(FixedTranscript)


async def fix_transcript(transcript: str) -> str:
    """The corrected transcript, or the original when the model fails or returns something unusable."""
    try:
        res = await _llm.ainvoke([
            {"role": "system", "content": FIX_TRANSCRIPT_PROMPT},
            {"role": "user", "content": transcript},
        ])
        fixed = res.text.strip() if isinstance(res, FixedTranscript) else ""
    except Exception as e:  # a voice turn must not fail because of this optional step
        print(f"Transcript fix failed: {type(e).__name__}: {e}")
        return transcript
    # A much longer result means the model answered or added things instead of correcting
    if not fixed or len(fixed) > 2 * len(transcript) + 20:
        return transcript
    return fixed
