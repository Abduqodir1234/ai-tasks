import asyncio
import re
import threading

import httpx
from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field
from sentence_transformers import CrossEncoder

from constants.assistant_constant import (
    OPTIMIZE_DOC_PART_USER_PROMPT,
    OPTIMIZE_DOC_SYSTEM_PROMPT,
    OPTIMIZE_DOC_USER_PROMPT,
    REWRITE_PROMPT_SYSTEM_PROMPT,
    REWRITE_PROMPT_USER_PROMPT,
)
from dtos.llm_dto import GradioChatHistory


# Pass as async_client_kwargs to every ChatOllama. Its async http client is made with the model,
# and a kept-alive connection belongs to the event loop that opened it, so a second asyncio.run
# in the same process failed with "Event loop is closed". Without keep-alive every request opens
# its own connection in the running loop; Ollama is on localhost, so that costs little
OLLAMA_ASYNC_CLIENT_KWARGS = {"limits": httpx.Limits(max_keepalive_connections=0)}


class RewrittenPrompt(BaseModel):
    prompt: str = Field(description="The latest message rewritten to stand alone, with any relevant context from history")


class OptimizedPage(BaseModel):
    content: str = Field(description="The whole page rewritten in Markdown, starting with a '# <title>' heading")


def combined_question(question: str, history: list[GradioChatHistory] = []) -> str:
    """
    Combine all the user's messages into a single string.
    """
    prior = "\n".join(m["content"] for m in history if m["role"] == "user")
    return prior + "\n" + question


RERANK_BATCH_SIZE = 8
# One rerank at a time: searches run at once, and two reranks together could run the GPU,
# which Ollama shares, out of memory; the torch model isn't promised to be thread-safe either.
# A threading lock, not an asyncio one, so it works whatever event loop, or thread, calls it
_rerankLock = threading.Lock()


def _rank_one_at_a_time(reranker: CrossEncoder, question: str, texts: list[str]):
    with _rerankLock:
        return reranker.rank(question, texts, batch_size=RERANK_BATCH_SIZE)


async def rerank_context(question: str, docs: list[Document], reranker: CrossEncoder) -> list[Document]:
    """
    Score every doc against question with the cross-encoder reranker and return
    them most relevant first. If scoring fails, the original order is returned.
    The reranker has no async API, so it runs in a thread to keep the event loop free,
    one rerank at a time (see _rerankLock).
    """
    if len(docs) < 2:
        return docs

    try:
        # Small batches: on Apple Silicon the GPU shares memory with Ollama, and a batch of
        # 32 chunks of up to 1024 tokens ran out of it
        ranked = await asyncio.to_thread(_rank_one_at_a_time, reranker, question, [doc.page_content for doc in docs])
    except Exception as e:
        print(f"Rerank failed, keeping retriever order: {type(e).__name__}: {e}")
        return docs

    order = [int(r["corpus_id"]) for r in ranked]
    print("Rerank order:", [(id + 1, round(float(r["score"]), 3)) for id, r in zip(order, ranked)])
    return [docs[id] for id in order]


async def improve_current_prompt(prompt: str, history: list[GradioChatHistory], llm: BaseChatModel) -> str:
    """
    Ask llm to improve the prompt by adding context from history.
    llm must support with_structured_output. If the call fails or the answer is
    empty, the prompt is returned as given.
    """

    prior = "\n".join(m["content"] for m in history if m["role"] == "user")
    messages = [
        SystemMessage(content=REWRITE_PROMPT_SYSTEM_PROMPT),
        HumanMessage(content=REWRITE_PROMPT_USER_PROMPT.format(prior_messages=prior, current_prompt=prompt)),
    ]
    try:
        result = await llm.with_structured_output(RewrittenPrompt).ainvoke(messages)
        rewritten = RewrittenPrompt.model_validate(result).prompt.strip()
    except Exception as e:
        print(f"Rewrite failed, keeping original prompt: {type(e).__name__}: {e}")
        return prompt
    print("Rewritten prompt:", rewritten)
    return rewritten or prompt


# Parts share this many chars so a sentence cut at a part boundary is whole in one of them;
# the shared text is rewritten in both parts, so it shows up twice in the joined page
PAGE_PART_OVERLAP = 200
# Split points for pages longer than maxChars, tried in order: headings first so
# each part keeps whole sections, then paragraphs, lines and words
PAGE_PART_SEPARATORS = ["\n# ", "\n## ", "\n### ", "\n#### ", "\n\n", "\n", " ", ""]


async def optimize_document(content: str, title: str | None, llm: BaseChatModel, maxChars: int = 30000, minRatio: float = 0.5) -> str:
    """
    Ask llm to rewrite a whole page so its chunks are easier to retrieve:
    descriptive headings, sections that make sense alone, schemas turned into
    sentences. See OPTIMIZE_DOC_SYSTEM_PROMPT. llm must support with_structured_output.

    A page longer than maxChars would not fit the model's context, so it is split
    into parts of at most maxChars - PAGE_PART_OVERLAP chars that overlap by
    PAGE_PART_OVERLAP, at headings where possible, and each part is rewritten on its own (see optimize_part), with the page's outline (see
    page_outline) so the model knows what the whole page is about. Parts after
    the first lose the repeated "# <title>" heading the model starts every answer with.
    """
    if not content.strip():
        return content
    if len(content) <= maxChars:
        return await optimize_part(content, title, llm, minRatio)

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=maxChars - PAGE_PART_OVERLAP,
        chunk_overlap=PAGE_PART_OVERLAP,
        separators=PAGE_PART_SEPARATORS,
        keep_separator="start",
        length_function=len,
    )
    parts = splitter.split_text(content)
    print(f"Page {title!r} is {len(content)} chars, optimizing it in {len(parts)} parts")
    outline = page_outline(content, title)
    # One part at a time, as before: Ollama runs one request per model by default,
    # and ingest already rewrites several pages at once
    optimized = []
    for i, part in enumerate(parts):
        prompt = OPTIMIZE_DOC_PART_USER_PROMPT.format(
            title=title or "", outline=outline, content=part, part=i + 1, parts=len(parts)
        )
        rewritten = await optimize_part(part, title, llm, minRatio, prompt)
        if i > 0:
            rewritten = strip_title_heading(rewritten, title)
        optimized.append(rewritten)
    return "\n\n".join(optimized)


async def optimize_part(content: str, title: str | None, llm: BaseChatModel, minRatio: float, prompt: str | None = None) -> str:
    """
    Rewrite content, which must fit the model's context, with one llm call.
    prompt is the user message; without it content is sent as a whole page.
    The original content is returned when the call fails, or when the answer is
    shorter than minRatio of the original, which means the model summarized or
    cut the page instead of rewriting it.
    """
    messages = [
        SystemMessage(content=OPTIMIZE_DOC_SYSTEM_PROMPT),
        HumanMessage(content=prompt or OPTIMIZE_DOC_USER_PROMPT.format(title=title or "", content=content)),
    ]
    try:
        result = await llm.with_structured_output(OptimizedPage).ainvoke(messages)
        optimized = OptimizedPage.model_validate(result).content
    except Exception as e:
        print(f"Optimize failed for {title!r}, keeping original: {type(e).__name__}: {e}")
        return content

    if len(optimized.strip()) < len(content) * minRatio:
        print(f"Optimize answer for {title!r} too short, keeping original")
        return content
    return optimized.strip()


HEADING_PATTERN = re.compile(r"^#{1,4} .+")
# A page with hundreds of headings (e.g. an API reference) would crowd out the part itself
MAX_OUTLINE_CHARS = 4000


def page_outline(content: str, title: str | None) -> str:
    """
    List the title and the #-#### headings of content, indented by level, skipping
    lines inside ``` code blocks (shell comments start with # too).
    Cut at MAX_OUTLINE_CHARS.
    """
    lines = [title] if title else []
    inCode = False
    for line in content.splitlines():
        if line.lstrip().startswith("```"):
            inCode = not inCode
        elif not inCode and HEADING_PATTERN.match(line) and line.lstrip("#").strip() != title:
            level = len(line) - len(line.lstrip("#"))
            lines.append("  " * (level - 1) + "- " + line.lstrip("#").strip())
    outline = "\n".join(lines)
    return outline if len(outline) <= MAX_OUTLINE_CHARS else outline[:MAX_OUTLINE_CHARS].rsplit("\n", 1)[0] + "\n- ..."


def strip_title_heading(content: str, title: str | None) -> str:
    """Drop a first line that is the "# <title>" heading, so a split page has it only once."""
    first, _, rest = content.partition("\n")
    if title and first.strip().lower() == f"# {title}".lower():
        return rest.lstrip("\n")
    return content
