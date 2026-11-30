"""Add is_archive to langchain_pg_embedding

Every chunk starts as not archived. The server default fills existing rows and
the rows PGVector and the copy script insert, since neither sets the column.

Revision ID: 0002
Revises: 0001
Create Date: 2026-11-30
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: Union[str, None] = "0001"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column(
        "langchain_pg_embedding",
        sa.Column("is_archive", sa.Boolean(), nullable=False, server_default=sa.false()),
    )


def downgrade() -> None:
    op.drop_column("langchain_pg_embedding", "is_archive")
