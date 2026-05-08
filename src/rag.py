"""
Phase 2: Retrieval-Augmented Generation (RAG) pipeline.

Run: python src/rag.py "how does KV cache work?"

What happens under the hood:
1. Embed the query using the same model used during ingest
2. Find the top-k most similar chunks in ChromaDB (cosine similarity)
3. Build a prompt: system instructions + retrieved context + user question
4. Stream the answer from Groq, including which docs were used
"""

import os
import sys
import time
from dotenv import load_dotenv
import chromadb
from sentence_transformers import SentenceTransformer
from groq import Groq
from rich.console import Console
from rich.panel import Panel
from rich.rule import Rule

load_dotenv()

console = Console()

COLLECTION_NAME = "documind"
TOP_K = 4  # number of chunks to retrieve — try 2 vs 8 and compare answer quality


def build_prompt(question: str, chunks: list[str], sources: list[str]) -> list[dict]:
    context = "\n\n---\n\n".join(
        f"[Source: {src}]\n{chunk}"
        for chunk, src in zip(chunks, sources)
    )
    return [
        {
            "role": "system",
            "content": (
                "You are a technical assistant. Answer questions using ONLY the provided context. "
                "If the context doesn't contain the answer, say so — don't make things up. "
                "At the end, list the sources you used."
            ),
        },
        {
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}",
        },
    ]


def ask(question: str):
    chroma_dir = os.environ.get("CHROMA_PATH", "./data/chroma")
    model_name = os.environ.get("EMBED_MODEL", "all-MiniLM-L6-v2")

    # Load resources
    embedder = SentenceTransformer(model_name)
    db = chromadb.PersistentClient(path=chroma_dir)

    try:
        collection = db.get_collection(COLLECTION_NAME)
    except Exception:
        console.print("[red]Collection not found. Run python src/ingest.py first.[/red]")
        return

    if collection.count() == 0:
        console.print("[yellow]No documents ingested yet. Run python src/ingest.py first.[/yellow]")
        return

    # Embed the query — same model as ingest, must match or similarity is meaningless
    t0 = time.perf_counter()
    query_embedding = embedder.encode([question])[0].tolist()
    embed_ms = (time.perf_counter() - t0) * 1000

    # Retrieve top-k chunks
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(TOP_K, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    chunks = results["documents"][0]
    sources = [m["source"] for m in results["metadatas"][0]]
    distances = results["distances"][0]  # lower = more similar

    console.print(Rule("[dim]Retrieved chunks[/dim]"))
    for i, (src, dist) in enumerate(zip(sources, distances)):
        console.print(f"  [dim]{i+1}. {src}  (distance: {dist:.3f})[/dim]")
    console.print()

    # Build and send the RAG prompt
    messages = build_prompt(question, chunks, sources)

    client = Groq(api_key=os.environ["GROQ_API_KEY"])

    t1 = time.perf_counter()
    first_token_time = None
    full_text = []
    token_count = 0

    console.print("[bold cyan]Answer:[/bold cyan]")
    stream = client.chat.completions.create(
        model=os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant"),
        messages=messages,
        stream=True,
        max_tokens=1024,
    )

    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            if first_token_time is None:
                first_token_time = time.perf_counter()
            full_text.append(delta)
            token_count += 1
            print(delta, end="", flush=True)

    end = time.perf_counter()
    print("\n")

    ttft = (first_token_time - t1) if first_token_time else 0
    tps = token_count / (end - t1) if (end - t1) > 0 else 0

    console.print(
        f"[dim]  Embed: {embed_ms:.0f}ms  |  TTFT: {ttft*1000:.0f}ms  |  {tps:.0f} tokens/sec[/dim]"
    )


if __name__ == "__main__":
    if len(sys.argv) < 2:
        console.print("[yellow]Usage: python src/rag.py \"your question here\"[/yellow]")
        sys.exit(1)
    ask(" ".join(sys.argv[1:]))
