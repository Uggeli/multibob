"""Data generation via OpenAI-compatible API (LM Studio, ollama, vLLM, etc.)."""

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import httpx

from reason.schema import ReasonExample, VALID_DOMAINS

# JSON schema for structured output (LM Studio response_format)
REASON_EXAMPLE_SCHEMA = {
    "type": "object",
    "properties": {
        "facts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"content": {"type": "string"}},
                "required": ["content"],
            },
        },
        "question": {"type": "string"},
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "known": {"type": "string"},
                    "unknown": {"type": "string"},
                    "query": {"type": "string"},
                    "retrieved_fact_index": {"type": "integer"},
                    "retrieved_text": {"type": "string"},
                    "confidence": {"type": "string"},
                },
                "required": ["known", "unknown", "query", "retrieved_fact_index", "retrieved_text", "confidence"],
            },
        },
        "answer": {"type": "string"},
        "is_unanswerable": {"type": "boolean"},
    },
    "required": ["facts", "question", "steps", "answer", "is_unanswerable"],
}

SYSTEM_PROMPT = """You generate training data for a retrieval-augmented reasoning model.

Given a domain and complexity level, output a single JSON object with this exact schema:

{
  "facts": [{"content": "simple declarative sentence"}],
  "question": "a question requiring the specified number of retrieval hops",
  "steps": [
    {
      "known": "what is known before this step",
      "unknown": "what needs to be found",
      "query": "2-5 word search terms",
      "retrieved_fact_index": 0,
      "retrieved_text": "must exactly match facts[retrieved_fact_index].content",
      "confidence": "sufficient — brief reason OR insufficient — brief reason"
    }
  ],
  "answer": "synthesized answer from all retrieved facts",
  "is_unanswerable": false
}

Rules:
- facts: 3-7 simple declarative sentences. Mix relevant and irrelevant.
- question: must require exactly the specified number of retrieval hops. Use what/where/who/how, not yes/no.
- steps: one step per hop. Each query is 2-5 words of natural search terms (not copying the fact).
- retrieved_text must EXACTLY match the content of facts[retrieved_fact_index].
- The first "known" is always "nothing".
- answer: natural synthesis of all retrieved information.
- confidence: after each retrieval, evaluate whether the info answers the question:
  - "sufficient — brief reason" if retrieved info answers the question (last step of answerable examples)
  - "insufficient — brief reason" if more retrieval is needed (intermediate steps, or unanswerable)
  - For multi-hop: all steps except the last say "insufficient", the last says "sufficient"

For UNANSWERABLE examples (level 5):
- The question asks about something NOT covered by ANY of the facts.
- The model still tries ONE query, retrieves the closest (but irrelevant) fact.
- is_unanswerable: true
- confidence: "insufficient — irrelevant, brief reason why the fact doesn't help"
- answer: clearly states the facts do not contain the needed information.
- The retrieved fact must be a real fact from the list but must NOT answer the question."""

EXAMPLES = {
    1: {
        "facts": [
            {"content": "The capital of France is Paris."},
            {"content": "The Eiffel Tower is in Paris."},
            {"content": "The Louvre Museum is in Paris."},
        ],
        "question": "Where is the Eiffel Tower?",
        "steps": [
            {
                "known": "nothing",
                "unknown": "Location of the Eiffel Tower.",
                "query": "Eiffel Tower location",
                "retrieved_fact_index": 1,
                "retrieved_text": "The Eiffel Tower is in Paris.",
                "confidence": "sufficient — the fact directly states the Eiffel Tower's location.",
            }
        ],
        "answer": "The Eiffel Tower is in Paris.",
        "is_unanswerable": False,
    },
    2: {
        "facts": [
            {"content": "Alice manages the Northside project."},
            {"content": "The Northside project deadline is March 15."},
            {"content": "Bob works on the Southside project."},
            {"content": "The Southside project was completed last month."},
        ],
        "question": "When is Alice's project deadline?",
        "steps": [
            {
                "known": "nothing",
                "unknown": "Which project does Alice manage?",
                "query": "Alice project assignment",
                "retrieved_fact_index": 0,
                "retrieved_text": "Alice manages the Northside project.",
                "confidence": "insufficient — found Alice's project name but not the deadline.",
            },
            {
                "known": "Alice manages the Northside project.",
                "unknown": "When is the Northside project deadline?",
                "query": "Northside project deadline",
                "retrieved_fact_index": 1,
                "retrieved_text": "The Northside project deadline is March 15.",
                "confidence": "sufficient — the deadline for the Northside project is now known.",
            },
        ],
        "answer": "Alice's project deadline is March 15.",
        "is_unanswerable": False,
    },
    5: {
        "facts": [
            {"content": "The grocery store on Main Street opens at 8 AM."},
            {"content": "The bus route 12 runs every 15 minutes during rush hour."},
            {"content": "The library closes at 9 PM on weekdays."},
            {"content": "The park has a jogging trail that is 3 miles long."},
        ],
        "question": "How much does a monthly gym membership cost?",
        "steps": [
            {
                "known": "nothing",
                "unknown": "Cost of monthly gym membership.",
                "query": "gym membership price",
                "retrieved_fact_index": 3,
                "retrieved_text": "The park has a jogging trail that is 3 miles long.",
                "confidence": "insufficient — irrelevant, the fact is about a jogging trail, not gym membership costs.",
            }
        ],
        "answer": "The available facts do not contain information about gym membership costs.",
        "is_unanswerable": True,
    },
}


def build_user_prompt(domain: str, level: int, seed_topic: str) -> str:
    example = EXAMPLES.get(level, EXAMPLES[1])
    if level == 5:
        return (
            f"Generate one UNANSWERABLE training example.\n"
            f"- Domain: {domain}\n"
            f"- Level: 5 (unanswerable — the facts do NOT contain the answer)\n"
            f"- Number of facts: {random.randint(4, 7)}\n"
            f"- Seed topic for inspiration (be creative): {seed_topic}\n"
            f"- The question must ask about something NONE of the facts cover.\n"
            f"- The model tries exactly 1 query, retrieves the closest but irrelevant fact.\n"
            f"- is_unanswerable must be true.\n"
            f"- answer must clearly state the facts don't have this information.\n\n"
            f"Here is an example of the expected output format:\n"
            f"{json.dumps(example, indent=2)}\n\n"
            f"Now generate a NEW, different example."
        )
    return (
        f"Generate one training example.\n"
        f"- Domain: {domain}\n"
        f"- Level: {level} (requires exactly {level} retrieval hop{'s' if level > 1 else ''})\n"
        f"- Number of facts: {random.randint(4, 7)}\n"
        f"- Seed topic for inspiration (be creative): {seed_topic}\n"
        f"- The question MUST require chaining {level} queries where each answer informs the next query.\n\n"
        f"Here is an example of the expected output format for level {level}:\n"
        f"{json.dumps(example, indent=2)}\n\n"
        f"Now generate a NEW, different example."
    )


SEED_TOPICS = {
    "fantasy": [
        "ancient sword", "dragon", "enchanted forest", "cursed artifact", "wizard guild",
        "castle siege", "prophecy", "potion ingredients", "underground kingdom", "magic scroll",
    ],
    "business": [
        "quarterly budget", "product launch", "team lead", "office relocation", "vendor contract",
        "hiring deadline", "market analysis", "supply chain", "customer feedback", "merger talks",
    ],
    "science": [
        "chemical reaction", "planet orbit", "cell division", "boiling point", "magnetic field",
        "fossil record", "vaccine development", "speed of sound", "photosynthesis", "gravity",
    ],
    "history": [
        "ancient treaty", "battle of", "dynasty succession", "trade route", "colonial outpost",
        "revolution causes", "archaeological site", "famous inventor", "migration pattern", "empire fall",
    ],
    "geography": [
        "mountain range", "river delta", "island chain", "desert climate", "capital city",
        "continental shelf", "volcanic region", "ocean current", "border dispute", "tectonic plate",
    ],
    "daily_life": [
        "grocery shopping", "bus schedule", "apartment lease", "gym membership", "recipe ingredient",
        "parking rules", "library hours", "pet care", "home repair", "phone plan",
    ],
    "technology": [
        "server config", "API endpoint", "database schema", "deployment pipeline", "encryption key",
        "network latency", "version update", "log monitoring", "cache policy", "auth token",
    ],
}


def _extract_json(text: str) -> str:
    """Extract JSON from text that may contain thinking tags, markdown fences, etc."""
    # Try to find JSON between markdown fences
    fence_match = re.search(r"```(?:json)?\s*\n(.*?)\n```", text, re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()

    # Try to find a JSON object (first { to last matching })
    brace_start = text.find("{")
    if brace_start >= 0:
        depth = 0
        for i in range(brace_start, len(text)):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    return text[brace_start : i + 1]

    return text.strip()


def generate_one(
    client: httpx.Client,
    api_url: str,
    model: str,
    domain: str,
    level: int,
    example_id: str,
    max_retries: int = 3,
    use_structured: bool = True,
) -> ReasonExample | None:
    """Generate and validate a single example. Returns None on persistent failure."""
    topics = SEED_TOPICS.get(domain, ["general topic"])
    seed_topic = random.choice(topics)

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(domain, level, seed_topic)},
    ]

    request_body = {
        "model": model,
        "messages": messages,
        "temperature": 0.8,
        "max_tokens": 1024,
    }

    if use_structured:
        request_body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "reason_example",
                "strict": True,
                "schema": REASON_EXAMPLE_SCHEMA,
            },
        }

    content = ""
    for attempt in range(max_retries):
        try:
            resp = client.post(
                f"{api_url}/chat/completions",
                json=request_body,
                timeout=120,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]

            # Extract JSON from potentially noisy output
            json_str = _extract_json(content)
            data = json.loads(json_str)

            data["id"] = example_id
            data["domain"] = domain
            data["level"] = level

            example = ReasonExample.model_validate(data)

            # Enforce step count matches level for levels 1-3
            if level <= 3 and len(example.steps) != level:
                raise ValueError(
                    f"Expected {level} steps for level {level}, got {len(example.steps)}"
                )

            # Level 5 (unanswerable): exactly 1 step, must be marked unanswerable
            if level == 5:
                if not example.is_unanswerable:
                    raise ValueError("Level 5 examples must have is_unanswerable=true")
                if len(example.steps) != 1:
                    raise ValueError(
                        f"Level 5 expects exactly 1 step, got {len(example.steps)}"
                    )

            return example

        except Exception as e:
            error_msg = str(e)
            if attempt < max_retries - 1:
                # Retry with fresh prompt but keep structured output
                seed_topic = random.choice(topics)
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": build_user_prompt(domain, level, seed_topic)},
                ]
                request_body["messages"] = messages
                time.sleep(1)
            else:
                print(f"  FAILED {example_id}: {error_msg}", file=sys.stderr)
                return None


def generate_dataset(
    api_url: str,
    model: str,
    level: int,
    count: int,
    output_path: str,
):
    """Generate `count` examples distributed across domains."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    per_domain = count // len(VALID_DOMAINS)
    remainder = count % len(VALID_DOMAINS)

    plan = []
    for i, domain in enumerate(VALID_DOMAINS):
        n = per_domain + (1 if i < remainder else 0)
        plan.extend([(domain, level)] * n)
    random.shuffle(plan)

    generated = 0
    failed = 0

    with httpx.Client() as client, open(out, "a") as f:
        for i, (domain, lvl) in enumerate(plan):
            example_id = f"gen_L{lvl}_{i:04d}"
            print(f"[{i+1}/{len(plan)}] {domain} L{lvl} ({example_id})...", end=" ")

            example = generate_one(client, api_url, model, domain, lvl, example_id)
            if example:
                f.write(example.model_dump_json() + "\n")
                f.flush()
                generated += 1
                print("OK")
            else:
                failed += 1
                print("FAILED")

    print(f"\nGenerated: {generated}, Failed: {failed}, Total: {generated + failed}")
    print(f"Output: {out}")


def main():
    parser = argparse.ArgumentParser(description="Generate REASON training data")
    parser.add_argument("--level", type=int, default=1, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--output", default="multibob/data/level1/train.jsonl")
    parser.add_argument("--api-url", default="http://localhost:1234/v1")
    parser.add_argument("--model", default="local-model")

    args = parser.parse_args()
    generate_dataset(
        api_url=args.api_url,
        model=args.model,
        level=args.level,
        count=args.count,
        output_path=args.output,
    )


if __name__ == "__main__":
    main()
