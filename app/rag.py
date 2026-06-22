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
    path = 
)

