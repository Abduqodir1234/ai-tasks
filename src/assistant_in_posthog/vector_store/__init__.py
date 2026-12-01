"""
The vector db behind one interface (VectorStore), whichever backend holds it.

VECTOR_STORE in .env picks the backend:
    chroma    the local Chroma db in src/vector_db (the default)
    postgres  PGVector at POSTGRES_URL (see postgres_migration)
"""
import os
import threading

from langchain_core.embeddings import Embeddings

from .base import Section, VectorStore, VectorStoreChanged

CHROMA = "chroma"
POSTGRES = "postgres"

_store: VectorStore | None = None
_lock = threading.Lock()


def configured_backend() -> str:
    """VECTOR_STORE from the environment, "chroma" when unset."""
    backend = os.environ.get("VECTOR_STORE", CHROMA).strip().lower()
    if backend not in (CHROMA, POSTGRES):
        raise ValueError(f"VECTOR_STORE must be {CHROMA!r} or {POSTGRES!r}, not {backend!r}")
    return backend


def create_vector_store(embedding: Embeddings | None) -> VectorStore:
    """
    Return the process's shared VectorStore for VECTOR_STORE, creating it on the
    first call; later calls return the same one. embedding may be None when only
    stored vectors are read (vector_db_ui.py). Each backend is imported only when
    picked, so Chroma users need no Postgres settings.
    """
    global _store
    if _store is None:
        with _lock:
            # Check again: another thread may have created it while we waited
            if _store is None:
                if configured_backend() == POSTGRES:
                    from .postgres import PostgresVectorStore

                    _store = PostgresVectorStore(embedding)
                else:
                    from .chroma import ChromaVectorStore

                    _store = ChromaVectorStore(embedding)
                print(f"Vector store: {_store.describe()}")
    return _store


__all__ = ["CHROMA", "POSTGRES", "Section", "VectorStore", "VectorStoreChanged", "configured_backend", "create_vector_store"]
