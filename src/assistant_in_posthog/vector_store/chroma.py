import random
from pathlib import Path

from chromadb.errors import InternalError
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from constants.assistant_constant import VECTOR_DB_NAME

from .base import Section, VectorStore, VectorStoreChanged

# src/vector_db, as an absolute path: a bare "vector_db" resolves against the
# current directory and can open a different, empty db
CHROMA_DIR = str(Path(__file__).parent.parent.parent / VECTOR_DB_NAME)
# Chroma's get() takes this many rows per call; one get over every chunk hits
# SQLite's "too many SQL variables"
PAGE_SIZE = 5000


class ChromaVectorStore(VectorStore):
    """The local Chroma db in src/vector_db."""

    name = "chroma"

    def __init__(self, embedding: Embeddings | None, directory: str = CHROMA_DIR):
        # Chroma ranks by L2 unless told otherwise. The space is fixed when the
        # collection is created, so an existing L2 db needs re-ingesting
        super().__init__(Chroma(
            persist_directory=directory,
            embedding_function=embedding,
            collection_metadata={"hnsw:space": "cosine"},
        ))
        self.directory = directory

    def search(self, query: str, top_k: int = 5, section: Section | None = None) -> list[Document]:
        # similarity_search, not retriever.invoke: invoke ignores k and has no filter
        return self.db.similarity_search(query, k=top_k, filter={"section": section} if section else None)

    def stored_urls(self, section: Section) -> set[str]:
        urls = set()
        offset = 0
        while True:
            stored = self.db.get(where={"section": section}, include=["metadatas"], limit=PAGE_SIZE, offset=offset)["metadatas"]
            for metadata in stored:
                for key in ("source", "link"):
                    if (metadata or {}).get(key):
                        urls.add(str(metadata[key]).rstrip("/"))
            if len(stored) < PAGE_SIZE:
                return urls
            offset += PAGE_SIZE

    def section_counts(self) -> tuple[dict[str, int], int]:
        counts: dict[str, int] = {}
        for metadata in self.db.get(include=["metadatas"])["metadatas"]:
            section = (metadata or {}).get("section", "unknown")
            counts[section] = counts.get(section, 0) + 1
        return counts, 0

    def sample_chunks(self, sample_size: int, section: Section | None):
        collection = self.db._collection
        ids = collection.get(where={"section": section} if section else None, include=[])["ids"]
        if len(ids) > sample_size:
            ids = random.Random(42).sample(ids, sample_size)
        if not ids:
            return [], [], []
        try:
            data = collection.get(ids=ids, include=["embeddings", "documents", "metadatas"])
        except InternalError as e:
            # Chroma's local db is single-process: while ingest.py writes, this process's
            # loaded index misses the new ids and get(ids=...) fails with "Error finding id"
            raise VectorStoreChanged(str(e)) from e
        return list(data["embeddings"]), data["documents"], [m or {} for m in data["metadatas"]]

    def describe(self) -> str:
        return f"Chroma at {self.directory}, collection {self.db._collection.name!r}"
