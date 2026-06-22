#app/rag.py 
# RAG module for retrieving relevant document chunks and generating answers using a language model
# This module manages ChromaDB, retrieval, building prompts with citations, and calling Ollama’s HTTP AP
# vector store + retrieval + LLM call

import os
from typing import List, Dict, Any

import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv
import requests

from .ingest import embedd_texts

load_dotenv()

CHROMA_DB_DIR = os.getenv("CHROMA_DB_DIR", "./chroma_db")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3")

_client = chromadb.PersistantCLient(
    path = CHROMA_DB_DIR,
    settings = Settings(
        # Disable telemetry to avoid sending usage data to ChromaDB
        anonymized_telemetry = False,
    ),
)

# Name of the ChromaDB collection to store document chunks and embeddings
COLLECTION_NAME = "documents"

# Function to get or create the ChromaDB collection for storing document chunks and embeddings
def get_collection():
    return _client.get_or_create_collection(
        name = COLLECTION_NAME,
        metadata ={"hnsw:space": "cosine"},
    )

# 
def upset_document(
    doc_id: str,
    chunks: List[Dict[str, Any]],
    embeddings: List[List[float]],
):
    collection = get_collection()
    # Prepare data for upsert - create unique IDs, metadata, and documents lists
    ids = []
    metadata = []
    documents = []
    #value of chunk_id is the index of the chunk in the list of chunks for that document    
    for chunk, emb in zip(chunks, embeddings):
        ids.append(f"{doc_id}_{chunk['chunk_id']}")
        metadata.append(
            {
                "doc_id": doc_id,
                "chunk_id": chunk["id"],
                "page_number": chunk.get["page_number"],
            }
        )
        documents.append(chunk["text"])
    # 
    collection.upsert(
        ids = ids,
        metadatas = metadata,
        documents = documents,
        embeddings = embeddings,
    )

# Function to query the ChromaDB collection for relevant document chunks based on a user query and return the results with metadata and distances (if available)
def query_documents(
        query: str,
        embedding_model,
        top_k: int = 5
) -> Dict[str, Any]:
    collection = get_collection()
    query_embedding = embedding_model.encode([query], convert_to_numpy=False)[0]
    
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    # Process results to extract matches with their IDs, documents, metadata, and distances (if available) for building prompts with citations
    matches = []
    for i in range(len(results["ids"][0])):
        matches.append(
            {
                "id": results["ids"][0][i],
                "document": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distance"][0][i]
                if "distance" in results
                else None,
            }
        )

    return {"matches": matches}

# Function to build a prompt for the language model using the user question and retrieved document chunks, including citations for each chunk based on their metadata (doc_id, page_number, chunk_id) to provide context for generating accurate answers
def build_prompt(question: str, matches: List[Dict[str, Any]]) -> str:
    context_blocks = []
    for m in matches:
        meta = m["metadata"]
        page = meta.get("page_number")
        chunk_id = meta.get("chunk_id")
        header = f"[source: doc={meta.get('doc_id')}, page={page}, chunk={chunk_id}]"
        context_blocks.append(f"{header}\n{m['document']}")

    context_str = "\n\n".join(context_blocks)
# The prompt instructs the language model to answer questions based ONLY on the provided context, and to include clear explanations with citations from the context when relevant. If the answer is not found in the context, it should explicitly state that it cannot find the answer.
    prompt = (
        "You are a helpful assistant that answers questions based ONLY on the provided context.\n"
        "If the answer is not in the context, say you cannot find it.\n\n"
        "Context:\n"
        f"{context_str}\n\n"
        "Question:\n"
        f"{question}\n\n"
        "Answer with clear explanations and include [doc, page, chunk] citations from the context when relevant."
    )

    return prompt

# Function to call the Ollama language model API with the generated prompt and return the response, handling any potential errors and ensuring a response is returned even if the API call fails
def call_ollama(prompt: str) -> str:
    url = "http://localhost:11434/api/v1/generate"
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
    }

    resp = requests.post(url, json=payload, timeout=600)
    resp.raise_for_status()
    data = resp.json()
    return data.get("response", "")

