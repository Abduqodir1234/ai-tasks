import os
from pathlib import Path

from dotenv import load_dotenv

from constants.assistant_constant import EMBEDDING_MODEL_NAME, VECTOR_DB_NAME

load_dotenv(override=True)

# The Chroma db that ingest.py writes, in src/vector_db
CHROMA_DIR = str(Path(__file__).parent.parent.parent / VECTOR_DB_NAME)
# langchain_chroma's default collection name, which ingest.py uses
CHROMA_COLLECTION_NAME = "langchain"

# PGVector keeps every collection in the same two tables; this is the one the assistant uses
PG_COLLECTION_NAME = "posthog_assistant"
PG_COLLECTION_METADATA = {"embedding_model": EMBEDDING_MODEL_NAME}
# Qwen3-Embedding-0.6B vectors have 1024 dimensions. The column is fixed to this
# size so it can have an HNSW index; a different embedding model needs a new migration
EMBEDDING_DIMENSION = 1024
# Column the migrations add to PGVector's embedding table (0002); archived chunks are left out of searches
IS_ARCHIVE_COLUMN = "is_archive"
# The Alembic scripts; the app checks the db is at their head revision before using it
ALEMBIC_SCRIPTS_DIR = str(Path(__file__).parent / "alembic")


def postgres_url() -> str:
    """
    The SQLAlchemy url of the Postgres db, from POSTGRES_URL in .env.
    PGVector needs the psycopg 3 driver: postgresql+psycopg://user:password@host:5432/dbname
    """
    url = os.environ.get("POSTGRES_URL")
    if not url:
        raise SystemExit(
            "POSTGRES_URL is not set. Add it to .env, e.g. "
            "POSTGRES_URL=postgresql+psycopg://user:password@localhost:5432/posthog_assistant"
        )
    if not url.startswith("postgresql+psycopg://"):
        raise SystemExit("POSTGRES_URL must start with postgresql+psycopg:// (the psycopg 3 driver PGVector uses)")
    return url
