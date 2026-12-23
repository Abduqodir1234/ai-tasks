import asyncio

from langchain_core.documents import Document

from vector_store import Section, VectorStore


async def fetch_related_context(
    store: VectorStore,
    query: str,
    top_k: int = 5,
    section: Section | None = None,
) -> list[Document]:
    """
    Retrieve relevant data from RAG (Retrieval-Augmented Generation) based on the query.

    Args:
        store (VectorStore): The vector db to search, from `create_vector_store()`; Chroma or Postgres.
        query (str): The input query for which relevant data needs to be retrieved.
        top_k (int): The number of top relevant results to retrieve. Default is 5.
        section: Search only "docs" or only "handbook" chunks. None searches both.

    Returns:
        list[Document]: The closest chunks. Each one's metadata has the "source" url and "title" of its page.
    """
    # store.search is sync (embedding + a db query), so it runs in a thread to keep the event loop free
    return await asyncio.to_thread(store.search, query, top_k=top_k, section=section)
