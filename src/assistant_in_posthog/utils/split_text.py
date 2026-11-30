import re

from langchain_text_splitters import RecursiveCharacterTextSplitter

HEADING_PATTERN = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")


def split_text_into_chunks(text: str, chunk_size: int=1000, chunk_overlap: int=200):
    """
    Split text into chunks of a specified size with a specified overlap.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    return text_splitter.split_text(text)


def add_title_to_chunks(chunks: list[str], title: str | None) -> list[str]:
    """
    Start every chunk with its page title, so a chunk split off from the page's
    intro (e.g. a bare list of book titles) still matches searches for the page's topic.
    Chunks whose first line already holds the title (usually the first one) are kept as they are.
    """
    if not title:
        return chunks
    return [
        chunk if title.lower() in chunk.split("\n", 1)[0].lower() else f"{title}\n\n{chunk}"
        for chunk in chunks
    ]


def find_headings(text: str) -> list[tuple[int, int, str]]:
    """
    Every Markdown heading in text as (offset, level, heading text), in order.
    Lines inside ``` code blocks are skipped, so a "# comment" in code isn't taken for a heading.
    """
    headings = []
    offset = 0
    inCode = False
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped.startswith("```"):
            inCode = not inCode
        elif not inCode and (match := HEADING_PATTERN.match(stripped)):
            headings.append((offset, len(match.group(1)), match.group(2)))
        offset += len(line)
    return headings


def heading_path(headings: list[tuple[int, int, str]], offset: int, title: str | None) -> list[str]:
    """
    The headings a position in the text sits under, outermost first, e.g. ["How did it happen", "The workflow"].
    Only headings before offset count, so a chunk starting with its own heading gets that heading's parents.
    A heading that repeats the page title is left out, since the title is added separately.
    """
    stack: list[tuple[int, str]] = []
    for headingOffset, level, text in headings:
        if headingOffset >= offset:
            break
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, text))
    return [text for _, text in stack if not (title and text.strip().lower() == title.strip().lower())]


def add_heading_path_to_chunks(text: str, chunks: list[str], title: str | None) -> list[str]:
    """
    Start every chunk with its page title and the section headings it sits under,
    e.g. "Small teams > How small teams work", so a chunk that is a bare bullet list
    (like "between 2-6 people") still matches searches for its section's topic, and the
    reranker can tell which part of the page it is from.
    chunks must come from splitting text, in order, so each one can be found in it.
    A chunk without section headings gets the title only, as add_title_to_chunks does.
    """
    headings = find_headings(text)
    result = []
    searchFrom = 0
    for chunk in chunks:
        # Chunks overlap, so each one starts at or after the previous chunk's start
        offset = text.find(chunk, searchFrom)
        if offset == -1:
            # The splitter strips whitespace at chunk edges; the first line is enough to place it
            offset = text.find(chunk.split("\n", 1)[0], searchFrom)
        if offset == -1:
            offset = searchFrom
        searchFrom = offset
        path = heading_path(headings, offset, title)
        if not path:
            result.extend(add_title_to_chunks([chunk], title))
            continue
        header = " > ".join([title, *path] if title else path)
        result.append(f"{header}\n\n{chunk}")
    return result
