"""Showcase: PEEK answers questions about its own source code.

The context map grows across queries so the agent avoids re-discovering
the same structural knowledge on each call.
"""
from __future__ import annotations

import re
from pathlib import Path

import dspy
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel

load_dotenv()

from peek_dspy import PEEK

ROOT = Path(__file__).parent.parent / "peek_dspy"
FILES: dict[str, str] = {
    p.name: p.read_text()
    for p in ROOT.iterdir()
    if p.suffix == ".py"
}


def list_files() -> str:
    """List Python source files in peek_dspy."""
    return "\n".join(f"- {name} ({len(text)} chars)" for name, text in FILES.items())


def read_file(name: str) -> str:
    """Return the full source of a file by name."""
    return FILES.get(name, f"NOT FOUND. Available: {sorted(FILES)}")


def grep(pattern: str) -> str:
    """Search peek_dspy source for a regex; return up to 20 file:line matches."""
    out: list[str] = []
    for name, text in FILES.items():
        for i, line in enumerate(text.splitlines(), start=1):
            if re.search(pattern, line):
                out.append(f"{name}:{i}: {line.strip()}")
                if len(out) >= 20:
                    return "\n".join(out)
    return "\n".join(out) or "(no matches)"


class CodebaseQA(dspy.Signature):
    """Answer a question about the peek_dspy source code."""

    question: str = dspy.InputField()
    answer: str = dspy.OutputField()


QUESTIONS = [
    "What are the six section names in ContextMap and what kind of information goes in each?",
    "How does PEEK decide when to stop updating the context map — what parameters control this?",
    "How does the Evictor decide which items to remove first when the context map exceeds the token budget?",
    "How does PEEK inject the context_map field into the wrapped module's predictors without modifying the original signature in-place?",
]


def main() -> None:
    console = Console()

    lm = dspy.LM("anthropic/claude-haiku-4-5", temperature=0.03)
    dspy.configure(lm=lm)

    agent = dspy.ReAct(CodebaseQA, tools=[list_files, read_file, grep], max_iters=8)
    policy = PEEK(agent, token_budget=1_500, freeze_after=2, question_field="question")

    for q in QUESTIONS:
        console.rule(f"[cyan]{q[:80]}")
        pred = policy(question=q)
        console.print(f"[bold green]Answer:[/] {pred.answer}\n")

    console.print(Panel(policy.current_map_text, title="Final context map", border_style="yellow"))


if __name__ == "__main__":
    main()
