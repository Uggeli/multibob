"""Generate IntentBob training data from existing unified examples.

Takes unified examples (which have question, level, steps) and generates
intent labels: question type, complexity, entities, retrieval plan.
"""

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import httpx

from reason.unified_schema import UnifiedExample
from reason.bob import VALID_QTYPES, VALID_COMPLEXITY


SYSTEM_PROMPT = """\
You are labeling training data for an intent classification model.
Given a question and its metadata, produce structured intent labels.

Output format (exactly these 4 lines):
Type: <one of: factual, causal, comparison, aggregation, procedural>
Complexity: <one of: single_hop, multi_hop, unanswerable>
Entities: <comma-separated key entities/concepts that need resolving>
Plan: <one sentence describing the retrieval strategy>

Definitions:
- factual: asks for a specific fact (who, what, where, when)
- causal: asks why something happens or what causes something
- comparison: asks to compare two or more things
- aggregation: asks to combine info from multiple sources (how many, list all)
- procedural: asks how to do something

- single_hop: one retrieval gets the answer
- multi_hop: need to chain multiple retrievals (answer of one informs next query)
- unanswerable: the question likely can't be answered from available facts"""


def _extract_lines(text: str) -> dict[str, str]:
    """Parse Type/Complexity/Entities/Plan lines from LLM output."""
    result = {}
    for line in text.split("\n"):
        line = line.strip()
        for field in ["Type", "Complexity", "Entities", "Plan"]:
            if line.startswith(f"{field}:"):
                result[field.lower()] = line[len(field) + 1:].strip()
    return result


def generate_intent_label(
    client: httpx.Client,
    api_url: str,
    model: str,
    example: UnifiedExample,
    max_retries: int = 2,
) -> dict | None:
    """Generate intent labels for one unified example."""
    # Give the LLM the question + hints from the example structure
    level_hint = {
        1: "This question needs 1 retrieval hop.",
        2: "This question needs 2 chained retrieval hops.",
        3: "This question needs 3 chained retrieval hops.",
        5: "This question is unanswerable from the available facts.",
    }.get(example.level, "")

    queries = [s.query for s in example.steps]

    user_msg = (
        f"Question: {example.question}\n"
        f"Domain: {example.domain}\n"
        f"Hint: {level_hint}\n"
        f"Queries used: {queries}\n\n"
        f"Generate the 4 intent labels."
    )

    for attempt in range(max_retries):
        try:
            resp = client.post(
                f"{api_url}/chat/completions",
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_msg},
                    ],
                    "temperature": 0.3,
                    "max_tokens": 200,
                },
                timeout=60,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            parsed = _extract_lines(content)

            # Validate
            qtype = parsed.get("type", "").lower()
            if not any(qtype.startswith(t) for t in VALID_QTYPES):
                qtype = "factual"
            else:
                for t in VALID_QTYPES:
                    if qtype.startswith(t):
                        qtype = t
                        break

            complexity = parsed.get("complexity", "").lower()
            if not any(complexity.startswith(c) for c in VALID_COMPLEXITY):
                # Derive from level
                complexity = {1: "single_hop", 2: "multi_hop", 5: "unanswerable"}.get(
                    example.level, "single_hop"
                )
            else:
                for c in VALID_COMPLEXITY:
                    if complexity.startswith(c):
                        complexity = c
                        break

            entities = parsed.get("entities", "")
            plan = parsed.get("plan", "")

            if not entities or not plan:
                raise ValueError("Missing entities or plan")

            return {
                "question": example.question,
                "type": qtype,
                "complexity": complexity,
                "entities": entities,
                "plan": plan,
                "domain": example.domain,
                "level": example.level,
            }

        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(0.5)
            else:
                print(f"  FAILED: {e}", file=sys.stderr)
                return None


def main():
    parser = argparse.ArgumentParser(description="Generate IntentBob training data")
    parser.add_argument("--input", default="data/unified/combined_v1.jsonl",
                        help="Unified examples to label")
    parser.add_argument("--output", default="data/intent/train_v1.jsonl")
    parser.add_argument("--api-url", default="http://localhost:1234/v1")
    parser.add_argument("--model", default="qwen/qwen3-4b-2507")
    args = parser.parse_args()

    examples = []
    with open(args.input) as f:
        for line in f:
            examples.append(UnifiedExample.model_validate_json(line))

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    generated = 0
    failed = 0

    with httpx.Client() as client, open(out, "w") as f:
        for i, ex in enumerate(examples):
            print(f"[{i+1}/{len(examples)}] L{ex.level} {ex.domain}...", end=" ")

            result = generate_intent_label(client, args.api_url, args.model, ex)
            if result:
                f.write(json.dumps(result) + "\n")
                f.flush()
                generated += 1
                print("OK")
            else:
                failed += 1
                print("FAILED")

    print(f"\nGenerated: {generated}, Failed: {failed}")
    print(f"Output: {out}")


if __name__ == "__main__":
    main()
