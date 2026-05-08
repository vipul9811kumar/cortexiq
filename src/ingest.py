"""
Phase 2: Document ingestion pipeline.

Run: python src/ingest.py
This will chunk, embed, and store all files in ./docs into ChromaDB.

Concepts covered:
- Chunking strategy: why chunk size matters (too big = diluted context, too small = lost coherence)
- Embeddings: turning text into vectors so we can find similar passages
- Vector DB: ChromaDB stores and retrieves those vectors
"""

import os
import re
import hashlib
from pathlib import Path
from dotenv import load_dotenv
import chromadb
from sentence_transformers import SentenceTransformer
from rich.console import Console
from rich.progress import track

load_dotenv()

console = Console()

CHUNK_SIZE = 512       # characters per chunk — experiment with this in Phase 2
CHUNK_OVERLAP = 64     # overlap prevents losing context at chunk boundaries
COLLECTION_NAME = "documind"


def load_text(path: Path) -> str:
    """Load text from .md, .txt, or .pdf files."""
    suffix = path.suffix.lower()
    if suffix in (".md", ".txt"):
        return path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        import fitz  # pymupdf
        doc = fitz.open(str(path))
        return "\n".join(page.get_text() for page in doc)
    return ""


def chunk_text(text: str, source: str) -> list[dict]:
    """
    Split text into overlapping chunks.

    Why overlap? If a key sentence falls at a chunk boundary, overlap ensures
    it appears fully in at least one chunk — so retrieval doesn't miss it.
    """
    # Clean up excessive whitespace
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end]
        chunks.append({
            "text": chunk,
            "source": source,
            "chunk_index": len(chunks),
        })
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks


def ingest(docs_path: str = None, chroma_path: str = None):
    docs_dir = Path(docs_path or os.environ.get("DOCS_PATH", "./docs"))
    chroma_dir = chroma_path or os.environ.get("CHROMA_PATH", "./data/chroma")

    if not docs_dir.exists():
        console.print(f"[red]Docs directory not found: {docs_dir}[/red]")
        return

    # Load embedding model (downloads ~90MB on first run)
    model_name = os.environ.get("EMBED_MODEL", "all-MiniLM-L6-v2")
    console.print(f"Loading embedding model [cyan]{model_name}[/cyan]...")
    embedder = SentenceTransformer(model_name)

    # ChromaDB stores vectors + text locally — no external service needed
    client = chromadb.PersistentClient(path=chroma_dir)
    collection = client.get_or_create_collection(COLLECTION_NAME)

    files = list(docs_dir.glob("**/*"))
    files = [f for f in files if f.suffix.lower() in (".md", ".txt", ".pdf")]

    if not files:
        console.print(f"[yellow]No .md/.txt/.pdf files found in {docs_dir}[/yellow]")
        return

    console.print(f"Found [bold]{len(files)}[/bold] file(s) to ingest.\n")

    total_chunks = 0
    for file in track(files, description="Ingesting documents..."):
        text = load_text(file)
        if not text.strip():
            continue

        chunks = chunk_text(text, str(file.name))
        texts = [c["text"] for c in chunks]

        # Embed all chunks in one batch — more efficient than one-by-one
        embeddings = embedder.encode(texts, show_progress_bar=False).tolist()

        ids = [
            hashlib.md5(f"{file.name}:{c['chunk_index']}".encode()).hexdigest()
            for c in chunks
        ]
        metadatas = [{"source": c["source"], "chunk_index": c["chunk_index"]} for c in chunks]

        # Upsert = insert or update — safe to re-run ingest without duplicates
        collection.upsert(ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas)
        total_chunks += len(chunks)

    console.print(f"\n[green]Done.[/green] Ingested [bold]{total_chunks}[/bold] chunks from {len(files)} file(s).")
    console.print(f"Collection [cyan]{COLLECTION_NAME}[/cyan] now has [bold]{collection.count()}[/bold] total chunks.")


if __name__ == "__main__":
    ingest()
