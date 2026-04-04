"""Data generation for unified REASON + Bayesian examples.

Uses OpenAI-compatible API (LM Studio, ollama, vLLM, etc.).
"""

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import httpx

from reason.unified_schema import (
    UnifiedExample, VALID_DOMAINS, SUPPORT_LEVELS, expected_calibration,
)

# JSON schema for structured output (LM Studio response_format)
UNIFIED_EXAMPLE_SCHEMA = {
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
        "prior": {"type": "string"},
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
                    "evidence": {"type": "string"},
                    "update": {"type": "string"},
                    "support": {
                        "type": "string",
                        "enum": SUPPORT_LEVELS,
                    },
                },
                "required": [
                    "known", "unknown", "query",
                    "retrieved_fact_index", "retrieved_text",
                    "evidence", "update", "support",
                ],
            },
        },
        "answer": {"type": "string"},
        "calibration": {"type": "string"},
        "is_unanswerable": {"type": "boolean"},
    },
    "required": [
        "facts", "question", "prior",
        "steps", "answer", "calibration", "is_unanswerable",
    ],
}

SYSTEM_PROMPT = """\
You generate training data for a retrieval-augmented reasoning model that combines \
structured retrieval with evidence strength assessment.

Given a domain and complexity level, output a single JSON object with this exact schema:

{
  "facts": [{"content": "simple declarative sentence"}],
  "question": "a question requiring the specified number of retrieval hops",
  "prior": "initial assessment before any retrieval",
  "steps": [
    {
      "known": "what is known before this step",
      "unknown": "what needs to be found",
      "query": "2-5 word search terms",
      "retrieved_fact_index": 0,
      "retrieved_text": "must exactly match facts[retrieved_fact_index].content",
      "evidence": "what the retrieved fact tells us about the question",
      "update": "how this evidence changes our understanding",
      "support": "strong_support"
    }
  ],
  "answer": "synthesized answer from all retrieved facts",
  "calibration": "certain",
  "is_unanswerable": false
}

Rules:
- facts: 3-7 simple declarative sentences. Mix relevant and irrelevant.
- question: must require exactly the specified number of retrieval hops. Use what/where/who/how, not yes/no.
- prior: an honest initial assessment before any retrieval. Describe what you know and don't know.
- steps: one step per hop. Each query is 2-5 words of natural search terms (not copying the fact).
- retrieved_text must EXACTLY match the content of facts[retrieved_fact_index].
- The first "known" is always "nothing".
- evidence: describe specifically what the retrieved fact tells us. Be concrete, not vague.
- update: explain how this evidence changes our understanding. Reference what was known before.
- support: categorical evidence strength. MUST be one of:
  - "strong_support" — directly and completely answers the question or sub-question
  - "weak_support" — partially relevant, helps narrow down but doesn't fully answer
  - "neutral" — neither helps nor hurts answering
  - "weak_against" — suggests a different answer than expected
  - "irrelevant" — not related to the question at all
  For single-hop answerable: the step should be "strong_support".
  For multi-hop: intermediate steps should be "weak_support" (partial info), final step "strong_support".
- answer: natural synthesis of all retrieved information.
- calibration: overall confidence in the answer. Must be consistent with the support sequence:
  - "certain" — all steps strong_support or weak_support, final is strong_support
  - "high" — final is strong_support but chain had irrelevant/neutral steps (e.g. recovery)
  - "moderate" — final is weak_support
  - "low" — final is neutral
  - "insufficient" — final is weak_against or irrelevant

For UNANSWERABLE examples (level 5):
- The question asks about something NOT covered by ANY of the facts.
- The model tries ONE query, retrieves the closest (but irrelevant) fact.
- is_unanswerable: true
- evidence: explain why the retrieved fact is NOT relevant to the question.
- update: explain that no useful information was gained.
- support: "irrelevant"
- calibration: "insufficient"
- answer: clearly states the facts do not contain the needed information."""

EXAMPLES = {
    1: {
        "facts": [
            {"content": "The capital of France is Paris."},
            {"content": "The Eiffel Tower is in Paris."},
            {"content": "The Louvre Museum is in Paris."},
        ],
        "question": "Where is the Eiffel Tower?",
        "prior": "No information yet about the Eiffel Tower's location.",
        "steps": [
            {
                "known": "nothing",
                "unknown": "Location of the Eiffel Tower.",
                "query": "Eiffel Tower location",
                "retrieved_fact_index": 1,
                "retrieved_text": "The Eiffel Tower is in Paris.",
                "evidence": "The fact directly states the Eiffel Tower is located in Paris.",
                "update": "Direct answer found. We now have a definitive location.",
                "support": "strong_support",
            }
        ],
        "answer": "The Eiffel Tower is in Paris.",
        "calibration": "certain",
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
        "prior": "Need to find which project Alice works on, then its deadline. Two unknowns.",
        "steps": [
            {
                "known": "nothing",
                "unknown": "Which project does Alice manage?",
                "query": "Alice project assignment",
                "retrieved_fact_index": 0,
                "retrieved_text": "Alice manages the Northside project.",
                "evidence": "Alice manages the Northside project. This identifies the project but not the deadline.",
                "update": "Found the project name but still missing the deadline. Partial progress.",
                "support": "weak_support",
            },
            {
                "known": "Alice manages the Northside project.",
                "unknown": "When is the Northside project deadline?",
                "query": "Northside project deadline",
                "retrieved_fact_index": 1,
                "retrieved_text": "The Northside project deadline is March 15.",
                "evidence": "The Northside project deadline is March 15. This directly answers our remaining question.",
                "update": "Both pieces of information now available: Alice's project and its deadline. Full chain complete.",
                "support": "strong_support",
            },
        ],
        "answer": "Alice's project deadline is March 15.",
        "calibration": "certain",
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
        "prior": "Need pricing information about a gym, which may not be in the available facts.",
        "steps": [
            {
                "known": "nothing",
                "unknown": "Cost of monthly gym membership.",
                "query": "gym membership price",
                "retrieved_fact_index": 3,
                "retrieved_text": "The park has a jogging trail that is 3 miles long.",
                "evidence": "The retrieved fact is about a jogging trail in a park, not gym membership pricing.",
                "update": "The closest available fact is about exercise but not about a gym or membership costs. No relevant information gained.",
                "support": "irrelevant",
            }
        ],
        "answer": "The available facts do not contain information about gym membership costs.",
        "calibration": "insufficient",
        "is_unanswerable": True,
    },
}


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
    fence_match = re.search(r"```(?:json)?\s*\n(.*?)\n```", text, re.DOTALL)
    if fence_match:
        return fence_match.group(1).strip()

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


def build_user_prompt(domain: str, level: int, seed_topic: str) -> str:
    example = EXAMPLES.get(level, EXAMPLES[1])
    if level == 5:
        # Vary the target support for unanswerable examples
        target_support = random.choice(["irrelevant", "weak_against"])
        support_guidance = {
            "irrelevant": 'The retrieved fact has NOTHING to do with the question. support must be "irrelevant".',
            "weak_against": 'The retrieved fact CONTRADICTS or suggests a different answer than expected. '
                           'For example, asking if a company is profitable but retrieving evidence of layoffs. support must be "weak_against".',
        }
        return (
            f"Generate one UNANSWERABLE training example.\n"
            f"- Domain: {domain}\n"
            f"- Level: 5 (unanswerable — the facts do NOT contain the answer)\n"
            f"- Number of facts: {random.randint(4, 7)}\n"
            f"- Seed topic for inspiration (be creative): {seed_topic}\n"
            f"- The question must ask about something the facts do NOT fully answer.\n"
            f"- The model tries exactly 1 query, retrieves the closest fact.\n"
            f"- {support_guidance[target_support]}\n"
            f"- is_unanswerable must be true, calibration must be \"insufficient\".\n"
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
        f"- The question MUST require chaining {level} queries where each answer informs the next query.\n"
        f"- For multi-hop: intermediate steps should be \"weak_support\", final step \"strong_support\".\n"
        f"- For single-hop: the step should be \"strong_support\".\n"
        f"- calibration must be consistent with the support sequence.\n\n"
        f"Here is an example of the expected output format for level {level}:\n"
        f"{json.dumps(example, indent=2)}\n\n"
        f"Now generate a NEW, different example."
    )


def generate_one(
    client: httpx.Client,
    api_url: str,
    model: str,
    domain: str,
    level: int,
    example_id: str,
    max_retries: int = 3,
    use_structured: bool = True,
) -> UnifiedExample | None:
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
        "max_tokens": 1536,
    }

    if use_structured:
        request_body["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "unified_example",
                "strict": True,
                "schema": UNIFIED_EXAMPLE_SCHEMA,
            },
        }

    for attempt in range(max_retries):
        try:
            resp = client.post(
                f"{api_url}/chat/completions",
                json=request_body,
                timeout=120,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]

            json_str = _extract_json(content)
            data = json.loads(json_str)

            data["id"] = example_id
            data["domain"] = domain
            data["level"] = level

            # Auto-fix: overwrite retrieved_text with actual fact content
            # (LLMs paraphrase instead of copying exactly)
            facts = data.get("facts", [])
            for step in data.get("steps", []):
                idx = step.get("retrieved_fact_index", -1)
                if 0 <= idx < len(facts):
                    step["retrieved_text"] = facts[idx]["content"]

            # Auto-fix calibration from support sequence (LLMs get it wrong)
            if data.get("steps"):
                supports = [s.get("support", "irrelevant") for s in data["steps"]]
                data["calibration"] = expected_calibration(supports)

            example = UnifiedExample.model_validate(data)

            # Level 5 (unanswerable): exactly 1 step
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
            example_id = f"uni_L{lvl}_{i:04d}"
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
    parser = argparse.ArgumentParser(
        description="Generate unified REASON + Bayesian training data"
    )
    parser.add_argument("--level", type=int, default=1, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--count", type=int, default=500)
    parser.add_argument("--output", default="data/unified/train.jsonl")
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
