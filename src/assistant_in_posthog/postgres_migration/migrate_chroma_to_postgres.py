"""
Copy every chunk from the Chroma db into Postgres (PGVector), with its id,
text, metadata and stored embedding, so nothing is embedded again.

Run the schema migration first, then this, from src/assistant_in_posthog:

    uv run alembic -c postgres_migration/alembic.ini upgrade head
    uv run python -m postgres_migration.migrate_chroma_to_postgres --dry-run
    uv run python -m postgres_migration.migrate_chroma_to_postgres

Chunks keep their Chroma ids. A chunk whose id is already in Postgres is
skipped, not updated, so a run that stopped half way can be started again
without adding duplicates or overwriting rows.
"""
import argparse
import time

import chromadb
from langchain_core.embeddings import Embeddings
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert

from postgres_migration.settings import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DIR,
    EMBEDDING_DIMENSION,
    PG_COLLECTION_METADATA,
    PG_COLLECTION_NAME,
    postgres_url,
)
from vector_store.base import strip_nul
from vector_store.postgres import MigratedPGVector


class StoredEmbeddingsOnly(Embeddings):
    """
    PGVector needs an Embeddings object, but the migration only passes vectors
    it already has. This one fails loudly if anything tries to embed text,
    and avoids loading the embedding model.
    """

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise RuntimeError("The migration reuses Chroma's embeddings; nothing should be embedded")

    def embed_query(self, text: str) -> list[float]:
        raise RuntimeError("The migration reuses Chroma's embeddings; nothing should be embedded")


def openChroma(chromaDir: str):
    """The Chroma collection ingest.py writes to. Raises if it doesn't exist."""
    client = chromadb.PersistentClient(path=chromaDir)
    return client.get_collection(CHROMA_COLLECTION_NAME)


def openPostgres(url: str) -> MigratedPGVector:
    """
    PGVector on the tables the Alembic migration created; stops when the schema
    isn't at the latest revision. create_extension=False: the migration already
    created the extension, and this needs no superuser rights.
    """
    return MigratedPGVector(
        embeddings=StoredEmbeddingsOnly(),
        connection=url,
        embedding_length=EMBEDDING_DIMENSION,
        collection_name=PG_COLLECTION_NAME,
        collection_metadata=PG_COLLECTION_METADATA,
        create_extension=False,
        use_jsonb=True,
    )


def countPostgresChunks(store: MigratedPGVector) -> int:
    """How many chunks the PGVector collection holds."""
    with store._make_sync_session() as session:
        collection = store.get_collection(session)
        if collection is None:
            return 0
        count = session.scalar(
            select(func.count()).select_from(store.EmbeddingStore).where(store.EmbeddingStore.collection_id == collection.uuid)
        )
        return count or 0


def insertNewChunks(store: MigratedPGVector, ids, texts, embeddings, metadatas) -> int:
    """
    Insert the chunks whose id isn't in Postgres yet and skip the rest.
    PGVector's add_embeddings would update existing rows instead (ON CONFLICT DO UPDATE).
    Returns how many rows were inserted.
    NUL bytes are removed from texts and metadata first: Postgres text and jsonb can't hold them.
    """
    with store._make_sync_session() as session:
        collection = store.get_collection(session)
        if collection is None:
            raise SystemExit(f"PGVector collection {PG_COLLECTION_NAME!r} not found")
        rows = [
            {"id": id, "collection_id": collection.uuid, "embedding": embedding, "document": strip_nul(text), "cmetadata": strip_nul(metadata)}
            for id, text, embedding, metadata in zip(ids, texts, embeddings, metadatas)
        ]
        table = store.EmbeddingStore.__table__
        # Counted from RETURNING: rowcount is -1 for this multi-row insert, and
        # ON CONFLICT DO NOTHING returns only the rows it inserted
        stmt = insert(table).values(rows).on_conflict_do_nothing(index_elements=["id"]).returning(table.c.id)
        inserted = len(session.execute(stmt).all())
        session.commit()
        return inserted


def migrate(chromaDir: str, batchSize: int, dryRun: bool) -> None:
    collection = openChroma(chromaDir)
    total = collection.count()
    print(f"Chroma: {total} chunks in collection {CHROMA_COLLECTION_NAME!r} at {chromaDir}")
    if total == 0:
        print("Nothing to migrate")
        return

    # A mismatch would fail on the first insert, after the run had started; check it up front
    firstEmbeddings = collection.get(limit=1, include=["embeddings"])["embeddings"]
    if firstEmbeddings is None or len(firstEmbeddings) == 0:
        raise SystemExit("Chroma returned no embeddings; the collection can't be migrated without them")
    dimension = len(firstEmbeddings[0])
    if dimension != EMBEDDING_DIMENSION:
        raise SystemExit(
            f"Chroma embeddings have {dimension} dimensions, the Postgres column has {EMBEDDING_DIMENSION}. "
            "Change EMBEDDING_DIMENSION and add a migration for the new column size."
        )

    if dryRun:
        print(f"Dry run: would copy {total} chunks ({dimension}-dim embeddings) into PGVector collection {PG_COLLECTION_NAME!r}")
        return

    store = openPostgres(postgres_url())
    print(f"Postgres: collection {PG_COLLECTION_NAME!r} holds {countPostgresChunks(store)} chunks before the copy")

    copied = 0
    skipped = 0
    start = time.perf_counter()
    # Read in pages: one get over every chunk hits SQLite's "too many SQL variables"
    for offset in range(0, total, batchSize):
        batch = collection.get(
            limit=batchSize,
            offset=offset,
            include=["documents", "metadatas", "embeddings"],
        )
        ids, documents, metadatas, embeddings = batch["ids"], batch["documents"], batch["metadatas"], batch["embeddings"]
        if not ids:
            break
        if documents is None or metadatas is None or embeddings is None:
            raise SystemExit(f"Chroma left out documents, metadatas or embeddings at offset {offset}")
        inserted = insertNewChunks(
            store,
            ids=ids,
            texts=[document or "" for document in documents],
            # Chroma returns numpy arrays; psycopg needs plain lists of floats
            embeddings=[[float(value) for value in vector] for vector in embeddings],
            metadatas=[dict(metadata or {}) for metadata in metadatas],
        )
        copied += inserted
        skipped += len(ids) - inserted
        print(f"Read {offset + len(ids)}/{total}: {copied} inserted, {skipped} skipped as already in Postgres ({time.perf_counter() - start:.0f}s)")

    stored = countPostgresChunks(store)
    print(f"Done: inserted {copied} chunks, skipped {skipped} already in Postgres, in {time.perf_counter() - start:.0f}s; Postgres collection now holds {stored}")
    if stored != total:
        print(
            f"Warning: Postgres holds {stored} chunks, Chroma {total}. "
            "More in Postgres means it already had chunks Chroma doesn't; fewer means some failed to copy."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Copy the Chroma vector db into Postgres (PGVector).")
    parser.add_argument("--chroma-dir", default=CHROMA_DIR, help="Chroma persist directory (default: src/vector_db)")
    parser.add_argument("--batch-size", type=int, default=100, help="Chunks per read and insert (default: 100)")
    parser.add_argument("--dry-run", action="store_true", help="Only read Chroma and report what would be copied")
    args = parser.parse_args()
    migrate(args.chroma_dir, args.batch_size, args.dry_run)
