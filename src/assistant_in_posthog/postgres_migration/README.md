# Chroma → Postgres migration

Moves the vector db from Chroma (`src/vector_db`) to Postgres with the
[pgvector](https://github.com/pgvector/pgvector) extension, in the tables
[langchain-postgres](https://github.com/langchain-ai/langchain-postgres)'s `PGVector` uses.
The stored embeddings are copied as they are, so nothing is embedded again.

```
postgres_migration/
├── alembic.ini                       # Alembic config; the db url comes from POSTGRES_URL
├── alembic/
│   ├── env.py                        # Compares against PGVector's SQLAlchemy models
│   └── versions/
│       ├── 0001_pgvector_schema.py   # vector extension, PGVector tables, GIN + HNSW indexes
│       ├── 0002_chunk_is_archive.py  # is_archive flag on every chunk, false by default
│       └── 0003_hnsw_skip_archived.py # HNSW index leaves archived chunks out
├── settings.py                       # POSTGRES_URL, collection names, embedding size
└── migrate_chroma_to_postgres.py     # Copies the chunks from Chroma into Postgres
```

## Schema

Alembic owns the schema. The tables match PGVector's own models, so the app can open
them with `PGVector(..., create_extension=False)` and PGVector finds them already there.

| Table | Holds |
|---|---|
| `langchain_pg_collection` | One row per collection; the assistant uses `posthog_assistant` |
| `langchain_pg_embedding` | One row per chunk: `id` (the Chroma id), `document`, `cmetadata` (`source`, `title`, `section`), `embedding vector(1024)`, `is_archive` (boolean, default `false`) |

Indexes on `langchain_pg_embedding`:

- `ix_cmetadata_gin`: GIN on `cmetadata`, for filters such as `{"section": "docs"}`. PGVector declares this one itself.
- `ix_langchain_pg_embedding_hnsw_cosine`: HNSW with `vector_cosine_ops`, for PGVector's default cosine distance, over chunks `WHERE NOT is_archive` (0003). PGVector adds no vector index, so without this one every search scans every row.

The vector column is fixed at 1024 dimensions (Qwen3-Embedding-0.6B) so it can have an HNSW
index. Changing the embedding model needs a new migration.

## Run

You need a Postgres server with the pgvector extension available, for example the
`pgvector/pgvector:pg17` Docker image. `CREATE EXTENSION vector` needs a role that may
create extensions; after that, the app and the copy script need no extra rights.

1. Add the db url to the repo's `.env`. It must use the psycopg 3 driver:
   ```
   POSTGRES_URL=postgresql+psycopg://user:password@localhost:5432/posthog_assistant
   ```
2. From `src/assistant_in_posthog`, create the schema:
   ```bash
   uv run alembic -c postgres_migration/alembic.ini upgrade head
   ```
   To see the SQL without running it, add `--sql`.
3. Check what will be copied. This reads Chroma only:
   ```bash
   uv run python -m postgres_migration.migrate_chroma_to_postgres --dry-run
   ```
4. Copy the chunks:
   ```bash
   uv run python -m postgres_migration.migrate_chroma_to_postgres
   ```
   The script prints the Postgres chunk count before and after, and warns when it
   doesn't match Chroma's. Chunks keep their Chroma ids. An id already in Postgres
   is skipped (`ON CONFLICT (id) DO NOTHING`), so running it again neither duplicates
   nor overwrites rows.

## Switching the app and ingest to Postgres

`VECTOR_STORE` in `.env` picks the backend for `llm_as_controller.py`, `llm.py`,
`ingest.py` and `vector_db_ui.py`:

```
VECTOR_STORE=postgres   # PGVector at POSTGRES_URL
VECTOR_STORE=chroma     # the local Chroma db in src/vector_db (the default)
```

They all go through `vector_store.create_vector_store()`, which returns a
`ChromaVectorStore` or `PostgresVectorStore` behind the same `VectorStore`
interface (`search`, `insert_chunks`, `stored_urls`, `section_counts`, `sample_chunks`).

With `postgres`:

- The app, ingest and the copy script stop with the command to run when the
  schema isn't at the latest revision. They never create tables themselves, so
  only Alembic does.
- Searches skip chunks whose `is_archive` is true. On pgvector 0.8 or newer they
  set `hnsw.iterative_scan`, so a section filter still returns `top_k` chunks;
  older versions can return fewer.
- Ingest skips pages that are already stored, including archived ones.

To undo the schema: `uv run alembic -c postgres_migration/alembic.ini downgrade base`.
This drops both tables and every chunk in them; the `vector` extension stays.

## Schema changes

Add a revision with `uv run alembic -c postgres_migration/alembic.ini revision -m "<what changes>"`.
`vector_store/postgres.py` and the copy script use PGVector internals
(`_make_sync_session`, `EmbeddingStore`, `get_collection`), so `pyproject.toml` pins
`langchain-postgres==0.0.19`. After upgrading it,
`uv run alembic -c postgres_migration/alembic.ini check` reports whether its models still
match the tables.
