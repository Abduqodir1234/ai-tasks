from abc import ABC, abstractmethod
from typing import Literal

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore as LangchainVectorStore

Section = Literal["docs", "handbook"]


class VectorStoreChanged(RuntimeError):
    """The db changed under this process, e.g. Chroma while another process writes to it."""


class VectorStore(ABC):
    """
    What the assistant, ingest.py and vector_db_ui.py need from a vector db.
    Each backend (Chroma, Postgres) implements it; create_vector_store() picks
    one from VECTOR_STORE, so callers never branch on the backend.
    """

    name: str

    def __init__(self, db: LangchainVectorStore):
        # The LangChain store underneath, for anything this interface doesn't cover
        self.db = db

    @abstractmethod
    def search(self, query: str, top_k: int = 5, section: Section | None = None) -> list[Document]:
        """
        The top_k chunks closest to query, closest first. section limits the search
        to "docs" or "handbook" chunks. Each chunk's metadata has the "source" url
        and "title" of its page.
        """

    def insert_chunks(self, chunks: list[str], metadata: dict | None = None) -> None:
        """
        Embed and store one page's chunks. metadata (e.g. {"source": url, "title": ...})
        is stored with every chunk. None values are dropped: Chroma rejects them, and
        both backends then hold the same metadata.
        """
        if not chunks:
            print("No chunks to insert into vector DB.")
            return
        metadata = {key: value for key, value in (metadata or {}).items() if value is not None}
        # One dict per chunk: a store may keep or change the dict it is given
        self.db.add_texts(chunks, metadatas=[dict(metadata) for _ in chunks])

    @abstractmethod
    def stored_urls(self, section: Section) -> set[str]:
        """Every "source" and "link" url of the section's stored chunks, without a trailing slash."""

    @abstractmethod
    def section_counts(self) -> tuple[dict[str, int], int]:
        """({section: chunk count}, archived chunk count). Backends without archiving return 0."""

    @abstractmethod
    def sample_chunks(self, sample_size: int, section: Section | None) -> tuple[list, list[str], list[dict]]:
        """
        Up to sample_size random chunks, as (embeddings, documents, metadatas).
        Raises VectorStoreChanged when the db changed while reading.
        """

    @abstractmethod
    def describe(self) -> str:
        """Where the data lives, for logs and the UI. Never includes credentials."""
