"""
Phase 1: Streaming chat with Groq API.

Run: python src/chat.py
Type a message, press Enter. Type 'quit' to exit.

What to watch for:
- Time-to-first-token (TTFT): how long before the first word appears
- Tokens/sec: how fast the model generates after that
- These two numbers are the core metrics of any inference server
"""

import os
import sys
import time
from dotenv import load_dotenv
from groq import Groq
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

load_dotenv()

console = Console()

SYSTEM_PROMPT = """You are a helpful technical assistant. Be concise and precise."""


def stream_response(client: Groq, messages: list[dict]) -> tuple[str, float, float]:
    """
    Stream a response and return (full_text, time_to_first_token, tokens_per_sec).

    TTFT and tokens/sec are the two numbers every inference engineer tracks.
    TTFT matters for interactive feel; tokens/sec matters for throughput/cost.
    """
    start = time.perf_counter()
    first_token_time = None
    full_text = []
    token_count = 0

    stream = client.chat.completions.create(
        model=os.environ.get("GROQ_MODEL", "llama-3.1-8b-instant"),
        messages=messages,
        stream=True,
        max_tokens=1024,
    )

    console.print("\n[bold cyan]Assistant:[/bold cyan] ", end="")

    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            if first_token_time is None:
                first_token_time = time.perf_counter()
            full_text.append(delta)
            token_count += 1
            print(delta, end="", flush=True)

    end = time.perf_counter()
    print()

    ttft = (first_token_time - start) if first_token_time else 0
    total_time = end - start
    tps = token_count / total_time if total_time > 0 else 0

    return "".join(full_text), ttft, tps


def main():
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        console.print("[red]Error: GROQ_API_KEY not set. Copy .env.example to .env and add your key.[/red]")
        sys.exit(1)

    client = Groq(api_key=api_key)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    console.print(Panel(
        "[bold]CortexIQ — Phase 1: Inference Basics[/bold]\n"
        f"Model: [cyan]{os.environ.get('GROQ_MODEL', 'llama-3.1-8b-instant')}[/cyan] via Groq\n"
        "Type [bold]quit[/bold] to exit  |  [bold]clear[/bold] to reset history",
        title="cortex / inference-lab"
    ))

    while True:
        try:
            user_input = console.input("\n[bold yellow]You:[/bold yellow] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not user_input:
            continue
        if user_input.lower() == "quit":
            break
        if user_input.lower() == "clear":
            messages = [{"role": "system", "content": SYSTEM_PROMPT}]
            console.print("[dim]History cleared.[/dim]")
            continue

        messages.append({"role": "user", "content": user_input})
        _, ttft, tps = stream_response(client, messages)

        # These metrics are what vLLM/TGI dashboards show — get used to reading them
        console.print(
            f"[dim]  TTFT: {ttft*1000:.0f}ms  |  {tps:.0f} tokens/sec[/dim]"
        )

        messages.append({"role": "assistant", "content": _})


if __name__ == "__main__":
    main()
