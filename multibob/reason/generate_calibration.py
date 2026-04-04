"""LLM-based training data generation targeting calibration gaps.

Uses local LLM API (LM Studio, ollama, etc.) to generate examples that
address specific training data weaknesses:

1. **Trust**: direct-answer facts → strong_support (model currently under-trusts)
2. **Recovery**: early hops irrelevant, later hop finds answer → high calibration
3. **Partial**: only weak_support found → moderate calibration
4. **Dead-end**: nothing relevant → insufficient calibration
5. **Distractor**: same-domain facts that look similar → weak_against

Each type gets its own system prompt to guide the LLM toward the exact
support/calibration pattern needed.

Usage:
    cd multibob && python -m reason.generate_calibration \\
        --api-url http://localhost:1234/v1 \\
        --count 500 --output data/calibration_v1.jsonl
"""

from __future__ import annotations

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

# Reuse schema from generate_unified
from reason.generate_unified import (
    UNIFIED_EXAMPLE_SCHEMA, SEED_TOPICS, _extract_json,
)


# ---- Type-specific system prompts ----

BASE_RULES = """\
Output a single JSON object with this schema:
{
  "facts": [{"content": "simple declarative sentence"}],
  "question": "a question about the facts",
  "prior": "initial assessment before retrieval",
  "steps": [
    {
      "known": "what is known before this step",
      "unknown": "what needs to be found",
      "query": "2-5 word search terms",
      "retrieved_fact_index": 0,
      "retrieved_text": "must exactly match facts[retrieved_fact_index].content",
      "evidence": "what the retrieved fact tells us about the question",
      "update": "how this changes our understanding",
      "support": "strong_support"
    }
  ],
  "answer": "synthesized answer",
  "calibration": "certain",
  "is_unanswerable": false
}

Critical rules:
- facts: 4-7 simple declarative sentences. Mix relevant and irrelevant.
- retrieved_text MUST exactly match facts[retrieved_fact_index].content.
- First "known" is always "nothing".
- evidence: be SPECIFIC about what the fact tells us. Not generic.
- update: explain concretely how understanding changed.
- support levels: strong_support (directly answers), weak_support (partially helps),
  neutral (neither helps nor hurts), weak_against (contradicts), irrelevant (off-topic).
- VARY your phrasing. Don't use the same evidence/update wording across examples.\
"""

PROMPTS = {
    "trust": """\
You generate training data for a retrieval-augmented reasoning model.
The model has a trust problem: when a retrieved fact DIRECTLY ANSWERS the question,
the model often judges it as "weak_against" instead of "strong_support".

Generate examples where the retrieved fact IS the answer.

""" + BASE_RULES + """

Specific requirements for THIS type:
- The question asks for a specific piece of information (who/what/where/when/which).
- One of the facts DIRECTLY and COMPLETELY answers the question.
- The step retrieves this fact and support MUST be "strong_support".
- evidence should explicitly state that the fact answers the question. Be specific.
- calibration must be "certain".
- is_unanswerable must be false.
- Include 2-3 distractor facts that share vocabulary/topic with the answer fact.
  The model needs to learn that the RIGHT fact is strong_support even when
  similar-looking facts exist.

Example of good evidence (SPECIFIC, not generic):
  "The fact states MongoDB uses LFU for session storage, directly answering which cache policy MongoDB supports."
Example of bad evidence (TOO GENERIC — avoid this):
  "This fact directly answers the question."\
""",

    "recovery": """\
You generate training data for a retrieval-augmented reasoning model.
The model needs to learn the "recovery" pattern: early retrieval hops may
return irrelevant facts, but the model should keep searching and recognize
when it finally finds the answer.

""" + BASE_RULES + """

Specific requirements for THIS type:
- Generate a 2-3 step example.
- Step 1: retrieves an irrelevant or neutral fact. Evidence explains WHY it's not helpful.
  support is "irrelevant" or "neutral".
- Step 2 (or 3): retrieves the actual answer. support is "strong_support".
  evidence explains the answer clearly.
- calibration must be "high" (not "certain" — because the chain had noise).
- is_unanswerable must be false.
- The irrelevant fact should be from the SAME domain/topic to be realistic.
  E.g., if asking about a company's revenue, the irrelevant fact could be about
  a different company's revenue or the same company's founding year.

The model currently gives up after irrelevant results. These examples teach it to persist.\
""",

    "partial": """\
You generate training data for a retrieval-augmented reasoning model.
The model needs to learn what "partial evidence" looks like — when facts are
related but don't fully answer the question.

""" + BASE_RULES + """

Specific requirements for THIS type:
- The question asks for specific information.
- The available facts provide RELATED but INCOMPLETE information.
  E.g., asking "When did Company X relocate?" but only having "Company X
  opened a new branch in Austin" (doesn't say they relocated or when).
- Steps should retrieve 1-2 partially relevant facts.
- All support levels must be "weak_support" — helpful but not conclusive.
- evidence should explain WHAT the fact provides AND what's still missing.
- calibration must be "moderate".
- answer should synthesize the partial information honestly, noting gaps.
- is_unanswerable must be false (partial info is still info).

These examples teach the model the difference between "I found the answer"
(strong_support → certain) and "I found related info" (weak_support → moderate).\
""",

    "deadend": """\
You generate training data for a retrieval-augmented reasoning model.
The model needs to learn when to say "I don't know" — when retrieval produces
nothing useful and the answer simply isn't in the available facts.

""" + BASE_RULES + """

Specific requirements for THIS type:
- The question asks about something NOT covered by the facts.
- Include 4-7 facts about RELATED but DIFFERENT topics/entities.
- The model does 1 retrieval step, gets the closest (but unhelpful) fact.
- support must be "irrelevant" (completely off-topic) or "weak_against"
  (superficially similar but actually about something different).
- evidence should explain specifically WHY the fact doesn't help.
  Be concrete: "This fact is about Company X's founding, but the question
  asks about Company Y's revenue — different company, different metric."
- calibration must be "insufficient".
- answer should clearly state the information isn't available.
- is_unanswerable must be true.
- CRITICAL: vary the evidence and answer phrasing every time.
  Don't just say "The facts don't contain this information." Be specific about
  what WAS found and why it doesn't help.\
""",

    "distractor": """\
You generate training data for a retrieval-augmented reasoning model.
The model needs to learn to reject "near-miss" facts — facts that share
vocabulary and topic with the question but answer a DIFFERENT question.

""" + BASE_RULES + """

Specific requirements for THIS type:
- Generate a 2-step example.
- Step 1: retrieves a DISTRACTOR fact from the same domain. It looks relevant
  (shares entities/vocabulary) but answers a different question.
  support is "weak_against" — it's not irrelevant, it's actively misleading.
  evidence should explain the mismatch: same entity but different attribute,
  or same attribute but different entity.
- Step 2: retrieves the CORRECT answer fact. support is "strong_support".
- calibration must be "high" (chain had a weak_against step).
- is_unanswerable must be false.

Example:
  Q: "What is Redis's default eviction policy?"
  Step 1: "Memcached uses LRU by default." → weak_against (right topic, wrong system)
  Step 2: "Redis uses LRU as its default eviction strategy." → strong_support

These are harder than cross-domain distractors because the vocabulary overlaps.\
""",
}


def generate_one(
    client: httpx.Client,
    api_url: str,
    model: str,
    gen_type: str,
    domain: str,
    example_id: str,
    max_retries: int = 3,
    use_structured: bool = True,
) -> UnifiedExample | None:
    """Generate and validate a single example."""
    topics = SEED_TOPICS.get(domain, ["general topic"])
    seed_topic = random.choice(topics)

    system_prompt = PROMPTS[gen_type]

    user_prompt = (
        f"Generate one training example.\n"
        f"- Domain: {domain}\n"
        f"- Seed topic (be creative, don't copy literally): {seed_topic}\n"
        f"- Make the example realistic and domain-appropriate.\n"
        f"- IMPORTANT: Vary evidence/update phrasing. Be specific, not generic.\n"
    )

    # Type-specific hints
    expected_cal = {
        "trust": "certain",
        "recovery": "high",
        "partial": "moderate",
        "deadend": "insufficient",
        "distractor": "high",
    }
    level_hint = {
        "trust": 1,
        "recovery": 2,
        "partial": 1,
        "deadend": 5,
        "distractor": 2,
    }

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    request_body = {
        "model": model,
        "messages": messages,
        "temperature": 0.85,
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
            data["level"] = level_hint[gen_type]

            # Auto-fix: overwrite retrieved_text with actual fact content
            facts = data.get("facts", [])
            for step in data.get("steps", []):
                idx = step.get("retrieved_fact_index", -1)
                if 0 <= idx < len(facts):
                    step["retrieved_text"] = facts[idx]["content"]

            # Auto-fix calibration from support sequence
            if data.get("steps"):
                supports = [s.get("support", "irrelevant") for s in data["steps"]]
                data["calibration"] = expected_calibration(supports)

            # Auto-fix unanswerable flag
            if gen_type == "deadend":
                data["is_unanswerable"] = True
            elif gen_type in ("trust", "recovery", "distractor"):
                data["is_unanswerable"] = False

            example = UnifiedExample.model_validate(data)

            # Validate type-specific constraints
            cal = example.calibration
            exp = expected_cal[gen_type]
            if cal != exp:
                raise ValueError(
                    f"Expected calibration '{exp}' for type '{gen_type}', "
                    f"got '{cal}'"
                )

            return example

        except Exception as e:
            if attempt < max_retries - 1:
                seed_topic = random.choice(topics)
                messages[-1]["content"] = (
                    f"Generate one training example.\n"
                    f"- Domain: {domain}\n"
                    f"- Seed topic: {seed_topic}\n"
                    f"- IMPORTANT: Vary evidence/update phrasing.\n"
                )
                request_body["messages"] = messages
                time.sleep(1)
            else:
                print(f"  FAILED {example_id}: {e}", file=sys.stderr)
                return None


def generate_dataset(
    api_url: str,
    model: str,
    count: int,
    output_path: str,
    types: list[str] | None = None,
    no_structured: bool = False,
):
    """Generate calibration-focused training data."""
    if types is None:
        types = list(PROMPTS.keys())

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    # Distribute evenly across types and domains
    per_type = count // len(types)
    remainder = count % len(types)

    plan = []
    for i, gen_type in enumerate(types):
        n = per_type + (1 if i < remainder else 0)
        for j in range(n):
            domain = random.choice(VALID_DOMAINS)
            plan.append((gen_type, domain))
    random.shuffle(plan)

    generated = 0
    failed = 0
    type_counts = {t: 0 for t in types}

    with httpx.Client() as client, open(out, "a") as f:
        for i, (gen_type, domain) in enumerate(plan):
            example_id = f"cal_{gen_type}_{i:04d}"
            print(
                f"[{i+1}/{len(plan)}] {gen_type}/{domain} ({example_id})...",
                end=" ", flush=True,
            )

            example = generate_one(
                client, api_url, model, gen_type, domain, example_id,
                use_structured=not no_structured,
            )
            if example:
                f.write(example.model_dump_json() + "\n")
                f.flush()
                generated += 1
                type_counts[gen_type] += 1
                print(f"OK ({example.calibration})")
            else:
                failed += 1
                print("FAILED")

    print(f"\nGenerated: {generated}, Failed: {failed}")
    print(f"By type: {type_counts}")
    print(f"Output: {out}")


def main():
    parser = argparse.ArgumentParser(
        description="Generate calibration-focused training data via local LLM"
    )
    parser.add_argument("--count", type=int, default=500,
                        help="Total examples to generate")
    parser.add_argument("--output", default="data/calibration_v1.jsonl")
    parser.add_argument("--api-url", default="http://localhost:1234/v1")
    parser.add_argument("--model", default="local-model")
    # partial type excluded: schema requires strong_support ending for
    # answerable and forbids weak_support for unanswerable. Partial
    # calibration is handled by the rule-based adversarial generator.
    default_types = [t for t in PROMPTS if t != "partial"]
    parser.add_argument("--types", nargs="+",
                        choices=list(PROMPTS.keys()),
                        default=default_types,
                        help="Generate only these types (default: all except partial)")
    parser.add_argument("--no-structured", action="store_true",
                        help="Disable JSON schema structured output")
    args = parser.parse_args()

    generate_dataset(
        api_url=args.api_url,
        model=args.model,
        count=args.count,
        output_path=args.output,
        types=args.types,
        no_structured=args.no_structured,
    )


if __name__ == "__main__":
    main()
