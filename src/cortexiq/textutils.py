"""
Lightweight text loading + chunking — deliberately has no heavy imports at
module level (no chromadb, no sentence-transformers, no torch), so the fully
offline provider path (HashedEmbedder + InMemoryCosineVectorStore +
TemplateInferenceProvider) can boot with nothing beyond FastAPI installed.
PDF support is loaded lazily since most demo docs are markdown/text.
"""
import re
from pathlib import Path

CHUNK_SIZE = 512
CHUNK_OVERLAP = 64


def load_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in (".md", ".txt"):
        return path.read_text(encoding="utf-8")
    if suffix == ".pdf":
        import fitz  # pymupdf — imported lazily, only needed for PDF sources

        doc = fitz.open(str(path))
        return "\n".join(page.get_text() for page in doc)
    return ""


def chunk_text(text: str, source: str) -> list[dict]:
    text = re.sub(r"\n{3,}", "\n\n", text.strip())
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunks.append({"text": text[start:end], "source": source, "chunk_index": len(chunks)})
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks
