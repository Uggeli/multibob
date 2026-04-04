"""AMR utilities for symbolic reasoning dialect.

Converts natural language facts/questions to AMR (Abstract Meaning Representation)
and provides linearized AMR format suitable for GPT-2 training.
"""

from __future__ import annotations

import re
from functools import lru_cache

import amrlib


_stog_model = None


def get_parser():
    """Lazy-load the AMR parser (BART-base, ~500MB)."""
    global _stog_model
    if _stog_model is None:
        _stog_model = amrlib.load_stog_model()
    return _stog_model


def parse_to_amr(sentences: list[str]) -> list[str]:
    """Parse sentences to AMR graphs (Penman notation)."""
    stog = get_parser()
    return stog.parse_sents(sentences)


def linearize_amr(penman_str: str) -> str:
    """Convert multi-line Penman AMR to compact single-line format.

    Strips comments, collapses whitespace. Result is a compact but readable
    AMR string suitable for tokenizer input.

    Example:
        (d / discover-01 :ARG0 (a / amr-unknown) :ARG1 (s / scroll :mod (f / fire)))
    """
    # Strip comment lines
    lines = [l.strip() for l in penman_str.strip().split("\n")
             if l.strip() and not l.strip().startswith("#")]
    # Join and collapse whitespace
    flat = " ".join(lines)
    flat = re.sub(r"\s+", " ", flat)
    return flat.strip()


def extract_slots(penman_str: str) -> dict[str, str]:
    """Extract top-level role slots from AMR.

    Returns dict like:
        {':ARG0': 'amr-unknown', ':ARG1': 'scroll', ':location': 'ruin', ':time': 'date-entity'}

    Only extracts roles of the root concept (depth 0).
    """
    linear = linearize_amr(penman_str)
    slots = {}
    # Match :ROLE (var / concept) patterns — capture concept after "/"
    # Walk the string tracking parenthesis depth to only get root-level roles
    depth = 0
    i = 0
    while i < len(linear):
        if linear[i] == '(':
            depth += 1
        elif linear[i] == ')':
            depth -= 1
        elif linear[i] == ':' and depth == 1:
            # Root-level role — extract role name and concept
            role_match = re.match(r'(:\S+)\s+\((\w+)\s*/\s*([\w-]+)', linear[i:])
            if role_match:
                role, _var, concept = role_match.groups()
                slots[role] = concept
        i += 1
    return slots


def find_missing_slot(question_amr: str, fact_amr: str) -> str | None:
    """Check if the fact fills the unknown slot from the question.

    Returns the missing role name if the fact doesn't fill it, None if it does.
    """
    q_slots = extract_slots(question_amr)
    f_slots = extract_slots(fact_amr)

    # Find which slot is amr-unknown in the question
    unknown_role = None
    for role, concept in q_slots.items():
        if concept == "amr-unknown" or "amr-unknown" in concept:
            unknown_role = role
            break

    if unknown_role is None:
        return None  # Not a wh-question or can't determine

    # Check if the fact has that role filled
    if unknown_role in f_slots:
        return None  # Fact fills the needed slot
    return unknown_role  # Fact is missing this slot


def extract_names(penman_str: str) -> list[str]:
    """Extract all named entities from AMR (strings in :opN fields)."""
    names = re.findall(r':op\d+\s+"([^"]+)"', penman_str)
    return names


def extract_known_entities(fact_amr: str) -> list[str]:
    """Extract key entities from a fact's AMR for query construction.

    Returns named entities + key concepts (location names, dates, etc.)
    """
    entities = extract_names(fact_amr)

    # Also grab year values
    years = re.findall(r':year\s+(\d{4})', fact_amr)
    entities.extend(years)

    return entities


ROLE_KEYWORDS = {
    ":ARG0": "who",
    ":ARG1": "what",
    ":ARG2": "to whom",
    ":location": "where",
    ":time": "when",
    ":manner": "how",
    ":purpose": "why",
    ":mod": "what type",
}


def build_followup_query(
    question_amr: str,
    known_entities: list[str],
    missing_role: str | None,
) -> str:
    """Build a follow-up FAISS query from AMR analysis.

    Combines known entities with the missing role keyword.
    E.g., missing :ARG0 + known ["Ashenvale", "1847"] → "who Ashenvale 1847"
    """
    role_word = ROLE_KEYWORDS.get(missing_role, "")
    parts = []
    if role_word:
        parts.append(role_word)
    parts.extend(known_entities)
    return " ".join(parts) if parts else ""
