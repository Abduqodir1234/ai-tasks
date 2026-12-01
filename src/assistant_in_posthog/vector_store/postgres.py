"""
The Postgres (PGVector) backend. Its queries are written here instead of through
PGVector's API because is_archive is a column, and PGVector only filters on cmetadata.

Only imported when VECTOR_STORE=postgres, so the Chroma setup needs neither
POSTGRES_URL nor a Postgres server.
"""
import sqlalchemy as sa
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_postgres import PGVector

from postgres_migration.settings import (
    ALEMBIC_SCRIPTS_DIR,
    EMBEDDING_DIMENSION,
    IS_ARCHIVE_COLUMN,
    PG_COLLECTION_METADATA,
    PG_COLLECTION_NAME,
    postgres_url,
)

from .base import Section, VectorStore

# First pgvector version with hnsw.iterative_scan, which keeps scanning the index
# until enough rows pass the WHERE clause
ITERATIVE_SCAN_MIN_VERSION = (0, 8)


class MigratedPGVector(PGVector):
    """
    PGVector on the tables the Alembic migrations own (see postgres_migration).

    PGVector's constructor calls create_tables_if_not_exists, which would create
    its tables without is_archive or the HNSW index when the migrations haven't
    run, and the migrations would then fail on the existing tables. This class
    checks the db is at the migrations' head revision instead, and stops with
    the command to run when it isn't.
    """

    supports_iterative_scan = False

    def create_tables_if_not_exists(self) -> None:
        head = ScriptDirectory(ALEMBIC_SCRIPTS_DIR).get_current_head()
        with self._make_sync_session() as session:
            current = MigrationContext.configure(session.connection()).get_current_revision()
            version = session.scalar(sa.text("SELECT extversion FROM pg_extension WHERE extname = 'vector'"))
        if current != head:
            raise RuntimeError(
                f"The Postgres schema is at revision {current or 'none'}, the code needs {head}. "
                "Run from src/assistant_in_posthog: uv run alembic -c postgres_migration/alembic.ini upgrade head"
            )
        self.supports_iterative_scan = parse_version(version) >= ITERATIVE_SCAN_MIN_VERSION


def parse_version(version: str | None) -> tuple[int, ...]:
    """'0.8.0' -> (0, 8, 0); None or an unreadable version -> ()."""
    try:
        return tuple(int(part) for part in (version or "").split("."))
    except ValueError:
        return ()


class PostgresVectorStore(VectorStore):
    """PGVector at POSTGRES_URL, in the tables the postgres_migration revisions create."""

    name = "postgres"
    db: MigratedPGVector

    def __init__(self, embedding: Embeddings | None):
        # create_extension=False: the migration already created the extension, and
        # this needs no superuser rights. embedding may be None when only stored vectors are read
        super().__init__(MigratedPGVector(
            embeddings=embedding,  # type: ignore[arg-type]
            connection=postgres_url(),
            embedding_length=EMBEDDING_DIMENSION,
            collection_name=PG_COLLECTION_NAME,
            collection_metadata=PG_COLLECTION_METADATA,
            create_extension=False,
            use_jsonb=True,
        ))
        self.table = self.db.EmbeddingStore
        # Not on PGVector's model, so named from the table the model maps
        self.is_archive = sa.literal_column(f"{self.table.__table__.name}.{IS_ARCHIVE_COLUMN}", sa.Boolean())

    def _select(self, session, section: Section | None, *columns):
        """
        SELECT columns (whole rows when none) of this collection's chunks, of one
        section when given; None when the collection doesn't exist.
        """
        collection = self.db.get_collection(session)
        if collection is None:
            return None
        stmt = (sa.select(*columns) if columns else sa.select(self.table)).where(self.table.collection_id == collection.uuid)
        if section:
            # @> uses the GIN index on cmetadata
            stmt = stmt.where(self.table.cmetadata.contains({"section": section}))
        return stmt

    def search(self, query: str, top_k: int = 5, section: Section | None = None) -> list[Document]:
        """
        Cosine distance, skipping archived chunks. ORDER BY distance + LIMIT lets
        Postgres use the HNSW index. The WHERE clause is applied to the index's
        candidates, so pgvector >= 0.8 is told to keep scanning until top_k rows
        pass it; older versions can return fewer.
        """
        distance = self.table.embedding.cosine_distance(self.db.embeddings.embed_query(query))
        with self.db._make_sync_session() as session:
            stmt = self._select(session, section)
            if stmt is None:
                return []
            if self.db.supports_iterative_scan:
                # LOCAL: reset when this session's transaction ends
                session.execute(sa.text("SET LOCAL hnsw.iterative_scan = strict_order"))
            # NOT is_archive, written as the HNSW index's predicate (migration 0003), so the planner uses it
            stmt = stmt.where(sa.not_(self.is_archive)).order_by(distance).limit(top_k)
            rows = session.scalars(stmt).all()
        return [Document(id=row.id, page_content=row.document or "", metadata=row.cmetadata or {}) for row in rows]

    def stored_urls(self, section: Section) -> set[str]:
        """Archived chunks count too: their page is stored, so ingest doesn't fetch it again."""
        with self.db._make_sync_session() as session:
            stmt = self._select(session, section, self.table.cmetadata["source"].astext, self.table.cmetadata["link"].astext)
            rows = session.execute(stmt).all() if stmt is not None else []
        return {url.rstrip("/") for row in rows for url in row if url}

    def section_counts(self) -> tuple[dict[str, int], int]:
        section = self.table.cmetadata["section"].astext
        with self.db._make_sync_session() as session:
            stmt = self._select(session, None, section, sa.func.count(), sa.func.count().filter(self.is_archive))
            if stmt is None:
                return {}, 0
            # By position: the key is a bound parameter, and Postgres doesn't match $1 in
            # GROUP BY to $1 in SELECT as the same expression
            rows = session.execute(stmt.group_by(sa.text("1"))).all()
        return {name or "unknown": count for name, count, _ in rows}, sum(archived for _, _, archived in rows)

    def sample_chunks(self, sample_size: int, section: Section | None):
        with self.db._make_sync_session() as session:
            stmt = self._select(session, section, self.table.embedding, self.table.document, self.table.cmetadata)
            rows = session.execute(stmt.order_by(sa.func.random()).limit(sample_size)).all() if stmt is not None else []
        return [row[0] for row in rows], [row[1] or "" for row in rows], [row[2] or {} for row in rows]

    def describe(self) -> str:
        # The url holds the password, so only the parts that identify the db are shown
        url = sa.engine.make_url(postgres_url())
        return f"Postgres {url.host}:{url.port or 5432}/{url.database}, collection {PG_COLLECTION_NAME!r}"
