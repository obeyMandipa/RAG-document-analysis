#app/ingest.py
# Ingest module for loading, extracting, chunking, and embedding documents

import os
from typing import List, Dict, Any, Tuple

from pypdf import PdfReader
import docx 
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter
from dotnev import load_dotenv

load_dotnev()

# Load embedding model name from environment variable, default to a common sentence transformer if not set
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL",
    "sentence-transformers/all-MiniLM-L6-v2",
)
_embedding_model = SentenceTransformer(EMBEDDING_MODEL_NAME)

# Function to load and extract text from a PDF file
def load_pdf(path: str) -> List[Dict[str, Any]]:
    reader = PdfReader(path)
    pages = []
    for page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages.append({"page_number": i + 1, "text": text})
    return pages

# Function to load and extract text from a DOCX file
def load_docx(path: str) -> List[Dict[str, Any]]:
    doc = docx.Document(path)
    full_text = "\n".join(p.text for p in doc.paragraphs)
    return [{"page_number": None, "text": full_text}]

# Function to load and extract text from a TXT file 
def load_txt(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()
    return [{"page_number": None, "text": text}]    

# Main function to load a document based on its file extension and extract text 
def load_document(path: str) -> List[Dict[str, Any]]:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return load_pdf(path)
    elif ext in [".docx", ".doc"]:
        return load_docx(path)
    elif ext == ".text":
        return load_txt(path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")

# Function to chunk text from pages into smaller pieces for embedding
def chunk_pages(
        pages: List[Dict[str, Any]],
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
) -> List[Dict[str, Any]]:
    # Use RecursiveCharacterTextSplitter to create chunks of text while preserving context and avoiding splitting in the middle of sentences or paragraphs
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""]
    )

# Iterate through pages and chunk text, keeping track of page numbers for context
    chunks = []
    chunk_id = 0
    for page in pages:
        page_text = page["text"]
        page_number = page.get("page_number")
        if not page_text.strip():
            continue
        # Use the text splitter to create chunks of text, ensuring we don't split in the middle of sentences or paragraphs
        split_texts = splitter.split_text(page_text)
        for text in split_texts:
            if not text.strip():
                continue
            chunk_id += 1
            chunks.append({
                "id": f"chunk_{chunk_id}",
                "page_number": page_number,
                "text": text
            })
    return chunks

# Function to compute embeddings for the chunked texts using the specified embedding model
def embedd_texts(
        chunks: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[List[float]]]:
    # Extract texts from chunks and compute embeddings using the sentence transformer model
    texts = [c["text"] for c in chunks]
    # Compute embeddings for the chunked texts using the specified embedding model, converting to numpy array for efficient processing
    embeddings = _embedding_model.encode(texts, convert_to_numpy=False)
    return embeddings, chunks
