"""Conscious model — takes a BobTrace context brief and reasons via LLM API.

The subconscious (GPT-2 + Bobs) retrieves and evaluates evidence.
The conscious (big model via API) gets the curated brief and answers.
"""

import httpx

from reason.bob import BobTrace


def build_brief(trace: BobTrace) -> str:
    """Convert a BobTrace into a structured context brief for the conscious model.

    Only passes queries, retrieved facts, and evidence assessments.
    Support labels and calibration are omitted — the conscious model
    judges relevance itself from the raw evidence.
    """
    lines = []

    if not trace.steps:
        lines.append("No evidence was found.")
    else:
        lines.append("Evidence gathered:")
        for i, step in enumerate(trace.steps):
            evidence = step.get("evidence", "")
            retrieved = step.get("retrieved", "")
            query = step.get("query", "")

            lines.append(f"  [{i+1}] Query: {query}")
            lines.append(f"      Fact: {retrieved}")
            if evidence:
                lines.append(f"      Assessment: {evidence}")
            lines.append("")

    return "\n".join(lines)


SYSTEM_PROMPT = """\
You are given a question and evidence gathered by a retrieval system.
Each piece of evidence includes the search query, the retrieved fact, and
an assessment of what that fact says relative to the question.

Your job:
1. Assess whether the gathered evidence actually answers the question.
2. If yes, synthesize a clear answer grounded in the evidence.
3. If no, say what's missing and that the question can't be fully answered.

Be concise. Don't invent facts beyond what the evidence provides."""


def ask_conscious(
    trace: BobTrace,
    question: str,
    api_url: str = "http://localhost:1234/v1",
    model: str = "qwen/qwen3-4b-2507",
    temperature: float = 0.3,
    max_tokens: int = 512,
) -> str:
    """Send the brief to the conscious model and return its response."""
    brief = build_brief(trace)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "system", "content": brief},
        {"role": "user", "content": question},
    ]

    with httpx.Client() as client:
        resp = client.post(
            f"{api_url}/chat/completions",
            json={
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            },
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
