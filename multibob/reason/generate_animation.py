"""Generate AnimationBob training data.

For each example: a user question + assistant response text, paired with
the appropriate Clippy animation state and zip choreography.

Uses LLM to generate diverse (question, response) pairs and label them.
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

import httpx

from reason.bob import VALID_ANIMATIONS, VALID_ZIP_TARGETS, VALID_ZIP_POSITIONS, VALID_ZIP_ACTIONS

# Animations grouped by semantic intent — helps the LLM pick correctly
ANIMATION_GUIDE = {
    "greeting": "First contact, hello, welcome back",
    "wave": "Casual hello, friendly acknowledgment",
    "goodbye": "User leaving, end of conversation",
    "explaining": "Giving a detailed answer, teaching",
    "thinking": "Pondering, working through a problem",
    "searching": "Looking something up, retrieving info",
    "writing": "Composing text, drafting something",
    "processing": "Computing, crunching numbers",
    "hearing": "Listening carefully, taking in input",
    "alert": "Warning, error, something went wrong",
    "congratulate": "Celebrating success, good job",
    "get_attention": "Trying to be noticed, important announcement",
    "get_artsy": "Creative topic, art, design, aesthetics",
    "get_techy": "Technical topic, code, engineering",
    "get_wizardy": "Magic, science, mind-blowing facts",
    "checking": "Verifying, double-checking facts",
    "print": "Outputting results, showing a document",
    "save": "Storing info, remembering something",
    "send_mail": "Communication, sending a message",
    "empty_trash": "Cleaning up, removing things, deleting",
    "gesture_right": "Pointing at the user's message",
    "gesture_left": "Pointing at own previous reply",
    "look_up": "Looking up in thought",
    "look_down": "Reading something below",
    "idle_rope_pile": "Bored, nothing happening, silly moment",
}

SCHEMA = {
    "type": "object",
    "properties": {
        "question": {"type": "string", "description": "A realistic user message or question"},
        "response": {"type": "string", "description": "Clippy's text reply (1-3 sentences, in character)"},
        "state": {
            "type": "string",
            "enum": list(ANIMATION_GUIDE.keys()),
            "description": "Primary animation state that best matches the response mood/content",
        },
        "zip_target": {
            "type": "string",
            "enum": VALID_ZIP_TARGETS,
            "description": "Which message to fly to: last_user, last_bot, or none",
        },
        "zip_position": {
            "type": "string",
            "enum": VALID_ZIP_POSITIONS,
            "description": "Where to position relative to target message",
        },
        "zip_action": {
            "type": "string",
            "enum": VALID_ZIP_ACTIONS,
            "description": "look (glance) or gesture (point at it)",
        },
    },
    "required": ["question", "response", "state", "zip_target", "zip_position", "zip_action"],
    "additionalProperties": False,
}

SYSTEM_PROMPT = f"""\
You are generating training data for an animation selection model.
The model controls Clippy (the animated paperclip) in a webchat.

Given a conversation context, pick the best animation and choreography.

Animation states and when to use them:
{json.dumps(ANIMATION_GUIDE, indent=2)}

Zip choreography:
- zip_target: "last_user" (fly to user's message), "last_bot" (fly to own reply), "none" (stay put)
- zip_position: where to hover relative to target
- zip_action: "look" (quick glance) or "gesture" (point at it emphatically)

Generate a realistic question+response pair and label the best animation choices."""

CATEGORY_PROMPTS = {
    "greeting": "Generate a greeting/welcome exchange. State should be greeting or wave.",
    "technical": "Generate a technical/coding question and answer. State should be get_techy or explaining.",
    "creative": "Generate a creative/artistic question and answer. State should be get_artsy.",
    "error": "Generate an exchange where Clippy can't help or something went wrong. State should be alert.",
    "celebration": "Generate an exchange where the user succeeded at something. State should be congratulate.",
    "farewell": "Generate a goodbye exchange. State should be goodbye.",
    "factual": "Generate a factual Q&A about science, history, or geography. State should be explaining or get_wizardy.",
    "search": "Generate a question that requires looking something up. State should be searching or checking.",
    "casual": "Generate casual small talk. Pick a natural animation.",
    "silly": "Generate a funny/playful exchange. Clippy should be in character. Pick a fun animation.",
    "learning": "Generate a 'teach me about X' exchange. State should be explaining.",
    "writing_help": "Generate a request for help writing something. State should be writing.",
    "memory": "Generate an exchange about remembering or saving information. State should be save.",
    "cleanup": "Generate a request to clean up, delete, or organize something. State should be empty_trash.",
    "rude": "Generate a rude user message and a snarky-but-helpful Clippy reply. Pick a fitting animation.",
}


def _extract_json(text: str) -> str:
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
    cat_prompt = CATEGORY_PROMPTS[category]
    seed = random.choice([
        "python debugging", "recipe for pasta", "quantum physics",
        "job interview tips", "cat behavior", "space exploration",
        "office supplies", "formatting a document", "saving a file",
        "email etiquette", "gardening", "chess strategy",
        "machine learning", "home renovation", "music theory",
    ])
    prompt = f"{cat_prompt}\nTopic seed: {seed}"

    for attempt in range(max_retries):
        try:
            resp = client.post(
                f"{api_url}/chat/completions",
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.9,
                    "max_tokens": 1024,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {
                            "name": "animation_label",
                            "strict": True,
                            "schema": SCHEMA,
                        },
                    },
                },
                timeout=120,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"]
            json_str = _extract_json(content)
            parsed = json.loads(json_str)

            # Validate
            if not parsed.get("question") or not parsed.get("response"):
                raise ValueError("Missing question or response")

            state = parsed.get("state", "explaining")
            if state not in ANIMATION_GUIDE:
                state = "explaining"

            return {
                "question": parsed["question"],
                "response": parsed["response"],
                "state": state,
                "zip_target": parsed.get("zip_target", "last_user"),
                "zip_position": parsed.get("zip_position", "right"),
                "zip_action": parsed.get("zip_action", "gesture"),
                "category": category,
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
    parser = argparse.ArgumentParser(description="Generate AnimationBob training data")
    parser.add_argument("--category", required=True,
                        choices=list(CATEGORY_PROMPTS.keys()))
    parser.add_argument("--count", type=int, default=100)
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
