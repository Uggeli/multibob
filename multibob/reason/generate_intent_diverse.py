"""Generate diverse IntentBob training data from scratch.

Creates questions across all types (factual, causal, comparison, aggregation,
procedural) and complexities (single_hop, multi_hop, unanswerable), plus
nonsensical/malformed human-like inputs.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import httpx

from reason.bob import VALID_QTYPES, VALID_COMPLEXITY


INTENT_SCHEMA = {
    "type": "object",
    "properties": {
        "question": {"type": "string", "description": "A realistic user question"},
        "type": {"type": "string", "enum": ["factual", "causal", "comparison", "aggregation", "procedural"]},
        "complexity": {"type": "string", "enum": ["single_hop", "multi_hop", "unanswerable"]},
        "entities": {"type": "string", "description": "Comma-separated key entities/concepts"},
        "plan": {"type": "string", "description": "One sentence retrieval strategy"},
    },
    "required": ["question", "type", "complexity", "entities", "plan"],
    "additionalProperties": False,
}


SYSTEM_PROMPT = """\
You are generating training data for an intent classification model.
Generate a realistic user question and its intent labels as JSON.

Type definitions:
- factual: asks for a specific fact (who, what, where, when)
- causal: asks why something happens or what causes something
- comparison: asks to compare two or more things
- aggregation: asks to combine info from multiple sources (how many, list all)
- procedural: asks how to do something

Complexity definitions:
- single_hop: one retrieval gets the answer
- multi_hop: need to chain multiple retrievals
- unanswerable: the question can't be answered from typical knowledge bases"""


CATEGORY_PROMPTS = {
    "factual_single": (
        "Generate a simple factual question that can be answered with one fact lookup. "
        "Type must be 'factual', Complexity must be 'single_hop'. "
        "Domain: {domain}. Seed: {seed}."
    ),
    "factual_multi": (
        "Generate a factual question that requires chaining 2-3 lookups "
        "(e.g., 'Who is the president of the country that won the 2022 World Cup?'). "
        "Type must be 'factual', Complexity must be 'multi_hop'. "
        "Domain: {domain}. Seed: {seed}."
    ),
    "causal": (
        "Generate a 'why' or 'what causes' question. "
        "Type must be 'causal'. Domain: {domain}. Seed: {seed}."
    ),
    "comparison": (
        "Generate a question comparing two or more things "
        "(e.g., 'Which is faster...' or 'What's the difference between...'). "
        "Type must be 'comparison'. Domain: {domain}. Seed: {seed}."
    ),
    "aggregation": (
        "Generate a question requiring combining multiple facts "
        "(e.g., 'How many...', 'List all...', 'What are the total...'). "
        "Type must be 'aggregation'. Domain: {domain}. Seed: {seed}."
    ),
    "procedural": (
        "Generate a 'how to' or 'how do I' question. "
        "Type must be 'procedural'. Domain: {domain}. Seed: {seed}."
    ),
    "unanswerable": (
        "Generate a question that sounds reasonable but can't be answered from "
        "typical knowledge bases (too specific, hypothetical, or requires future knowledge). "
        "Complexity must be 'unanswerable'. Domain: {domain}. Seed: {seed}."
    ),
    "nonsensical": (
        "Generate a NONSENSICAL or MALFORMED user input. Real humans type weird things: "
        "typos, incomplete sentences, mixing languages, stream-of-consciousness, "
        "contradictory questions, emoji-heavy, or just gibberish with a vague intent. "
        "Examples: 'waht teh best way 2 fix my compter its making noises??', "
        "'so like if gravity but on mars would i weigh', "
        "'explain quantum but simple like for a 5yo but also advanced', "
        "'🤔 difference cats dogs which better', "
        "'the thing with the economy and stuff whats going on'. "
        "The intent labels should reflect what the human PROBABLY means, if anything. "
        "If truly meaningless, set Complexity to 'unanswerable'. "
        "Domain: {domain}. Seed: {seed}."
    ),
}

DOMAINS = [
    "science", "history", "technology", "business", "geography",
    "daily_life", "medicine", "sports", "cooking", "law",
    "music", "gaming", "pets", "finance", "education",
]

SEEDS = [
    "quantum physics", "roman empire", "machine learning", "stock market",
    "climate change", "cooking pasta", "dog training", "guitar chords",
    "minecraft", "tax filing", "sleep quality", "electric cars",
    "space travel", "ancient egypt", "home renovation", "job interview",
    "meditation", "cryptocurrency", "gardening", "chess strategy",
    "antibiotics", "volcano eruption", "social media", "wedding planning",
    "car repair", "dna testing", "yoga", "hurricane formation",
    "startup funding", "vitamin supplements",
]


def _extract_json(text: str) -> str:
    """Extract JSON from text that may contain thinking, markdown fences, etc."""
    import re
    fence = re.search(r"```(?:json)?\s*\n(.*?)\n```", text, re.DOTALL)
    if fence:
        return fence.group(1).strip()
    brace = text.find("{")
    if brace >= 0:
        depth = 0
        for i in range(brace, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    return text[brace : i + 1]
    return text.strip()


def generate_one(
    client: httpx.Client,
    api_url: str,
    model: str,
    category: str,
    max_retries: int = 2,
) -> dict | None:
    domain = random.choice(DOMAINS)
    seed = random.choice(SEEDS)
    cat_prompt = CATEGORY_PROMPTS[category].format(domain=domain, seed=seed)

    for attempt in range(max_retries):
        try:
            resp = client.post(
                f"{api_url}/chat/completions",
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": cat_prompt},
                    ],
                    "temperature": 0.9,
                    "max_tokens": 1024,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "intent_label",
                            "strict": True,
                            "schema": INTENT_SCHEMA,
                        },
                    },
                },
                timeout=120,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]

            json_str = _extract_json(content)
            parsed = json.loads(json_str)

            question = parsed.get("question", "")
            if not question:
                raise ValueError("No question generated")

            qtype = parsed.get("type", "factual")
            if qtype not in VALID_QTYPES:
                qtype = "factual"

            complexity = parsed.get("complexity", "single_hop")
            if complexity not in VALID_COMPLEXITY:
                complexity = "single_hop"

            return {
                "question": question,
                "type": qtype,
                "complexity": complexity,
                "entities": parsed.get("entities", ""),
                "plan": parsed.get("plan", ""),
                "category": category,
                "domain": domain,
            }

        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(0.5)
            else:
                print(f"  FAILED: {e}", file=sys.stderr)
                return None


def generate_batch(
    api_url: str,
    model: str,
    count: int,
    output_path: str,
    category: str,
):
    """Generate `count` examples of a specific category."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    generated = 0
    failed = 0

    with httpx.Client() as client, open(out, "w") as f:
        for i in range(count):
            print(f"[{i+1}/{count}] {category}...", end=" ")
            result = generate_one(client, api_url, model, category)
            if result:
                f.write(json.dumps(result) + "\n")
                f.flush()
                generated += 1
                print("OK")
            else:
                failed += 1
                print("FAILED")

    print(f"\n{category}: Generated {generated}, Failed {failed}")
    print(f"Output: {out}")


def main():
    parser = argparse.ArgumentParser(description="Generate diverse IntentBob training data")
    parser.add_argument("--category", required=True,
                        choices=list(CATEGORY_PROMPTS.keys()))
    parser.add_argument("--count", type=int, default=150)
    parser.add_argument("--output", required=True)
    parser.add_argument("--api-url", default="http://localhost:1234/v1")
    parser.add_argument("--model", default="local-model")
    args = parser.parse_args()

    generate_batch(
        api_url=args.api_url,
        model=args.model,
        count=args.count,
        output_path=args.output,
        category=args.category,
    )


if __name__ == "__main__":
    main()
