"""Leave archived chunks out of the HNSW index

An HNSW scan collects hnsw.ef_search candidates first and applies the WHERE
clause after, so archived chunks in the index could fill the candidate list and
leave searches with fewer results than asked for. Searches filter on
NOT is_archive, which matches this index's predicate, so the planner uses it.

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-30
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: Union[str, None] = "0002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

INDEX_NAME = "ix_langchain_pg_embedding_hnsw_cosine"


def upgrade() -> None:
    op.drop_index(INDEX_NAME, table_name="langchain_pg_embedding")
    op.create_index(
        INDEX_NAME,
        "langchain_pg_embedding",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
        postgresql_where=sa.text("NOT is_archive"),
    )


def downgrade() -> None:
    op.drop_index(INDEX_NAME, table_name="langchain_pg_embedding")
    op.create_index(
        INDEX_NAME,
        "langchain_pg_embedding",
        ["embedding"],
        postgresql_using="hnsw",
        postgresql_ops={"embedding": "vector_cosine_ops"},
    )
