import asyncio
import os
from typing import Any, Literal, TypedDict

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
import torch
from sentence_transformers import CrossEncoder

from dtos.llm_dto import GradioChatHistory
from constants.assistant_constant import EMBEDDING_MODEL_NAME, RERANK_MODEL_NAME, RELEVANT_CONTEXT_COUNT, SYSTEM_PROMPT, RELEVANT_DOCS_COUNT
from vector_store import create_vector_store
from utils.llm_utils import OLLAMA_ASYNC_CLIENT_KWARGS, combined_question, rerank_context, improve_current_prompt
from langchain_core.messages import SystemMessage, HumanMessage, convert_to_messages

load_dotenv(override=True)


llm = ChatOllama(
    async_client_kwargs=OLLAMA_ASYNC_CLIENT_KWARGS,
    base_url="http://localhost:11434", 
    model="qwen3:8b", 
    verbose=True, 
    temperature=0.2,
)

rewritePromptLlm = ChatOllama(
    async_client_kwargs=OLLAMA_ASYNC_CLIENT_KWARGS,
    base_url="http://localhost:11434",
    model="qwen3:1.7b",
    temperature=0,
    reasoning=False,
)
HF_TOKEN = os.environ.get("HF_TOKEN")
# fp16 halves the reranker's memory; bge-reranker-v2-m3 is meant to run in fp16
reranker = CrossEncoder(RERANK_MODEL_NAME, token=HF_TOKEN, max_length=1024, model_kwargs={"dtype": torch.float16})
embedding = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL_NAME, model_kwargs={"token": HF_TOKEN})

# Chroma or Postgres, from VECTOR_STORE in .env
vectorStore = create_vector_store(embedding)


# def inspectVectorDb(sampleSize=3):
#     """Print how many vectors the collection holds and a few sample rows."""
#     print(f"Vector DB: {vectorStore.describe()}")
#     print(f"Collection: {vectorStore.db._collection.name}, vectors: {vectorStore.db._collection.count()}")

#     sample = vectorStore.db.get(limit=sampleSize, include=["documents", "metadatas", "embeddings"])
#     for id, document, metadata, vector in zip(
#         sample["ids"], sample["documents"], sample["metadatas"], sample["embeddings"]
#     ):
#         print(f"- id: {id}")
#         print(f"  metadata: {metadata}")
#         print(f"  text: {document[:200]!r}")
#         print(f"  vector: {len(vector)} dims, first 5: {[round(float(x), 4) for x in vector[:5]]}")


async def main(prompt: str, history: list[GradioChatHistory] = []) -> str | list[str | dict[Any, Any]]:
    """
    Generate a response to a prompt using the LLM and the vector database.
    """
    # inspectVectorDb()
    improvedPrompt = await improve_current_prompt(prompt, history, rewritePromptLlm)
    original_combined_prompt = combined_question(prompt, history)
    improved_combined_prompt = combined_question(improvedPrompt, history)
    print(f"Combined prompt: {original_combined_prompt}")
    # vectorStore.search, not a retriever: on Postgres it skips archived chunks
    # Both searches run at once; vectorStore.search is sync, so each runs in a thread
    original_prompt_docs, improved_prompt_docs = await asyncio.gather(
        asyncio.to_thread(vectorStore.search, original_combined_prompt, top_k=RELEVANT_DOCS_COUNT),
        asyncio.to_thread(vectorStore.search, improved_combined_prompt, top_k=RELEVANT_DOCS_COUNT),
    )

    # Rank by the current question only; older questions would pull the order off-topic
    docs = (await rerank_context(improvedPrompt, original_prompt_docs+improved_prompt_docs, reranker))[:RELEVANT_CONTEXT_COUNT]
    print(f"Kept top {len(docs)} documents after rerank")
    relevant_context = "\n\n".join([doc.page_content for doc in docs])
    messages = [SystemMessage(content = SYSTEM_PROMPT.format(context=relevant_context))]
    messages.extend(convert_to_messages(history))
    messages.append(HumanMessage(content=prompt))
    llmRes = await llm.ainvoke(messages)
    return llmRes.content

