"""Create the pgvector extension and PGVector's tables

The tables match langchain-postgres's models (see _get_embedding_collection_store),
so PGVector uses them as they are; it is created with create_extension=False and
its create_tables_if_not_exists finds them already there.

Revision ID: 0001
Revises:
Create Date: 2026-11-30
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects import postgresql

from postgres_migration.settings import EMBEDDING_DIMENSION

revision: str = "0001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")

    op.create_table(
        "langchain_pg_collection",
        sa.Column("uuid", postgresql.UUID(as_uuid=True), primary_key=True),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("cmetadata", sa.JSON(), nullable=True),
        sa.UniqueConstraint("name", name="langchain_pg_collection_name_key"),
    )

    op.create_table(
        "langchain_pg_embedding",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column(
            "collection_id",
            postgresql.UUID(as_uuid=True),
            sa.ForeignKey("langchain_pg_collection.uuid", ondelete="CASCADE"),
            nullable=True,
        ),
        sa.Column("embedding", Vector(EMBEDDING_DIMENSION), nullable=True),
        sa.Column("document", sa.String(), nullable=True),
        sa.Column("cmetadata", postgresql.JSONB(), nullable=True),
    )
    # Metadata filters, e.g. {"section": "docs"}; PGVector declares this index itself
    op.create_index(
        "ix_cmetadata_gin",
        "langchain_pg_embedding",
        ["cmetadata"],
        postgresql_using="gin",
        postgresql_ops={"cmetadata": "jsonb_path_ops"},
    )
    # PGVector doesn't add a vector index, so every search would scan all rows.
    # vector_cosine_ops serves the <=> operator PGVector uses for its default COSINE distance
    op.create_index(
        "ix_langchain_pg_embedding_hnsw_cosine",
        "langchain_pg_embedding",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )


def downgrade() -> None:
    op.drop_index("ix_langchain_pg_embedding_hnsw_cosine", table_name="langchain_pg_embedding")
    op.drop_index("ix_cmetadata_gin", table_name="langchain_pg_embedding")
    op.drop_table("langchain_pg_embedding")
    op.drop_table("langchain_pg_collection")
    # The vector extension is left in place: other schemas in the db may use it
