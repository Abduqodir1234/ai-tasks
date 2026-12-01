from logging.config import fileConfig

from alembic import context
from langchain_postgres.vectorstores import Base, _get_embedding_collection_store
from sqlalchemy import engine_from_config, pool

from postgres_migration.settings import EMBEDDING_DIMENSION, IS_ARCHIVE_COLUMN, postgres_url

config = context.config
if config.config_file_name is not None:
    fileConfig(config.config_file_name)
config.set_main_option("sqlalchemy.url", postgres_url())

# PGVector's own SQLAlchemy models (langchain_pg_collection, langchain_pg_embedding).
# Comparing against them lets `alembic check` and autogenerate spot when a new
# langchain-postgres version changes its tables
_get_embedding_collection_store(EMBEDDING_DIMENSION)
target_metadata = Base.metadata

# Indexes the migrations add that PGVector's models don't declare, so autogenerate
# doesn't try to drop them
EXTRA_INDEXES = {"ix_langchain_pg_embedding_hnsw_cosine"}
# Columns the migrations add to PGVector's tables, likewise kept out of autogenerate
EXTRA_COLUMNS = {("langchain_pg_embedding", IS_ARCHIVE_COLUMN)}


def include_object(object, name, type_, reflected, compare_to):
    if type_ == "index" and name in EXTRA_INDEXES:
        return False
    if type_ == "column" and (object.table.name, name) in EXTRA_COLUMNS:
        return False
    return True


def run_migrations_offline() -> None:
    """Print the SQL instead of running it (alembic upgrade head --sql)."""
    context.configure(
        url=config.get_main_option("sqlalchemy.url"),
        target_metadata=target_metadata,
        include_object=include_object,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    connectable = engine_from_config(
        config.get_section(config.config_ini_section, {}),
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
    )
    with connectable.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata, include_object=include_object)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
