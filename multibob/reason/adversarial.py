"""Generate adversarial training examples for AMR ReasonBob.

Five adversarial types:

1. **Cross-example distractors**: facts from OTHER examples that happen to share
   entities/topics with the current question. High FAISS score, but irrelevant.

2. **Wrong-slot fillers**: facts from the SAME example that fill a different
   semantic slot than what the question asks. Classified as weak_support only
   if the fact is about the same entity; irrelevant if about a different entity.

3. **Entity-swapped fakes**: take a correct fact and swap out the key entity
   to create a plausible but wrong answer. Full-name substitution (not just
   last-name) to be realistic.

4. **Direct-answer positives**: the retrieved fact IS the answer. The model
   must learn to trust retrieval and judge as strong_support.

5. **Same-topic distractors**: facts from the same domain but different
   example. High surface similarity but wrong answer → weak_against.

All types use varied evidence/update phrasing to prevent template memorization.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from reason.unified_schema import UnifiedExample
from reason.amr_utils import (
    parse_to_amr, linearize_amr, extract_slots,
    find_missing_slot, extract_names,
)
from reason.amr_reason_dataset import build_slot_analysis, render_evaluate


# ---- Evidence/update template pools ----

CROSS_EVIDENCE = [
    "The retrieved fact discusses {topic} which has no connection to the question about {q_topic}.",
    "This fact is about {topic}, unrelated to what was asked.",
    "No overlap between the question ({q_topic}) and the retrieved fact ({topic}).",
    "The retrieved information concerns {topic} and does not address the question.",
    "Completely off-topic — the fact covers {topic} while the question asks about {q_topic}.",
    "This fact does not contain any information relevant to the question.",
    "The retrieved fact is from a different context entirely and provides no useful signal.",
]

CROSS_UPDATE = [
    "No useful information gained. Still searching for {q_topic}.",
    "Nothing relevant retrieved. The question remains unanswered.",
    "No progress — need to find facts about {q_topic} specifically.",
    "This retrieval miss provides no new knowledge.",
    "Zero relevant information. Continue searching.",
]

WRONG_SLOT_EVIDENCE_SAME_ENTITY = [
    "This fact mentions {entity} but provides {provided} instead of the {needed} being asked about.",
    "Related to {entity} — gives {provided} information, but the question needs {needed}.",
    "About the right subject ({entity}) but answers a different question ({provided} vs {needed}).",
    "The fact covers {entity}'s {provided} but not their {needed}.",
    "Partially relevant: correct entity ({entity}), wrong information type ({provided} not {needed}).",
]

WRONG_SLOT_EVIDENCE_DIFF_ENTITY = [
    "This fact provides {provided} about a different subject, not the {needed} for {entity} being asked about.",
    "Wrong subject entirely — this is about something else, not {entity}.",
    "The fact answers a {provided} question about a different entity, not {needed} for {entity}.",
]

WRONG_SLOT_UPDATE = [
    "Partial information only. Still need {needed} for {entity}.",
    "Different aspect retrieved. The {needed} remains unknown.",
    "Got background info but not the {needed} that was asked.",
    "No progress toward answering the question. Need {needed}.",
]

SWAP_EVIDENCE = [
    "The fact describes {fake_entity} doing something similar, but the question asks about {real_entity}. Wrong entity.",
    "Entity mismatch: the fact is about {fake_entity}, not {real_entity}.",
    "This appears to answer the question but refers to {fake_entity} instead of {real_entity}.",
    "The information structure matches but the subject ({fake_entity}) is wrong — should be {real_entity}.",
    "Near-miss: correct type of information but wrong entity ({fake_entity} vs {real_entity}).",
    "Contradicts known facts — {fake_entity} is not the same as {real_entity}.",
]

SWAP_UPDATE = [
    "The entity does not match. This may be misleading — treat as unreliable.",
    "Wrong entity detected. Cannot trust this answer for {real_entity}.",
    "Entity confusion: {fake_entity} ≠ {real_entity}. Discard this evidence.",
    "Potential misinformation. The subject is wrong.",
]

DIRECT_EVIDENCE = [
    "The fact directly states the answer: {answer_detail}.",
    "Direct match. {answer_detail}",
    "This fact answers the question completely: {answer_detail}.",
    "Exact information found — {answer_detail}.",
    "{answer_detail} — this is what the question asks for.",
    "The retrieved fact provides the specific {slot} information needed: {answer_detail}.",
    "Retrieved fact matches the question precisely. {answer_detail}",
]

DIRECT_UPDATE = [
    "Question answered. {answer_detail}",
    "Found the answer: {answer_detail}. No further search needed.",
    "Direct evidence obtained. The answer is clear.",
    "Complete answer found from retrieval.",
    "{answer_detail} — high confidence, direct source.",
]

SAME_TOPIC_EVIDENCE = [
    "The fact discusses {other_topic} in the same domain but doesn't answer the question about {q_topic}.",
    "Same general area ({domain}) but this fact is about {other_topic}, not {q_topic}.",
    "Surface-level similarity — both involve {domain} topics, but {other_topic} ≠ {q_topic}.",
    "Related domain but different subject: {other_topic} vs the asked {q_topic}.",
    "This fact covers {other_topic} which shares vocabulary with {q_topic} but is a different question.",
]

SAME_TOPIC_UPDATE = [
    "Misleading retrieval — high similarity but wrong subject.",
    "Same domain, wrong fact. No progress on the actual question.",
    "Surface match only. The question about {q_topic} remains unanswered.",
    "Don't confuse {other_topic} with {q_topic}. Still searching.",
]


# Name pools for entity swapping
FAKE_PEOPLE = [
    "Dr. Marcus Webb", "Professor James Hunt", "Dr. Eleanor Price",
    "Captain Robert Vale", "Dr. Sarah Mitchell", "Professor Thomas Crane",
    "Dr. Alice Brennan", "Major Henry Collins", "Dr. Victoria Nash",
    "Professor Daniel Frost", "Dr. Maria Torres", "Captain William Shaw",
    "Admiral Chen Wei", "Dr. Amara Okafor", "Professor Yuki Tanaka",
    "Sir Edmund Blake", "Dr. Priya Sharma", "Colonel Frank Russo",
]

FAKE_ORGS = [
    "Nexus Technologies", "Apex Systems", "Vertex Corp",
    "Prism Solutions", "Quantum Dynamics", "Atlas Industries",
    "Meridian Holdings", "Cascade Software", "Pinnacle Group",
]

FAKE_LOCATIONS = [
    "northern Scotland", "eastern Siberia", "the Gobi Desert",
    "central Peru", "southern Crete", "the Ural Mountains",
    "western Tasmania", "the Azores", "northern Finland",
]


def _extract_question_topic(question: str) -> str:
    """Pull a short topic phrase from the question for templates."""
    # Strip question words
    q = question.rstrip("?").strip()
    for prefix in ("What ", "Where ", "Who ", "When ", "Which ", "How ",
                    "Why ", "What is ", "Where is ", "Who is "):
        if q.startswith(prefix):
            q = q[len(prefix):]
            break
    # Truncate
    if len(q) > 60:
        q = q[:57] + "..."
    return q


def _extract_fact_topic(fact: str) -> str:
    """Pull a short topic phrase from a fact for templates."""
    if len(fact) > 60:
        return fact[:57] + "..."
    return fact


def _shared_entities(q: str, f: str) -> bool:
    """Check if question and fact share any named entities (rough heuristic)."""
    q_words = set(w for w in q.split() if w[0].isupper() and len(w) > 2)
    f_words = set(w for w in f.split() if w[0].isupper() and len(w) > 2)
    # Filter common words
    common = {"The", "This", "What", "Where", "Who", "When", "Which", "How",
              "Why", "Does", "Did", "Was", "Were", "Are", "Has", "Have", "Can",
              "Could", "Would", "Should", "Will", "May", "Might"}
    q_words -= common
    f_words -= common
    return bool(q_words & f_words)


def generate_adversarial_examples(
    jsonl_path: str | Path,
    output_path: str | Path,
    cross_example_ratio: float = 0.4,
    wrong_slot_ratio: float = 0.5,
    entity_swap_ratio: float = 0.4,
    direct_answer_ratio: float = 0.8,
    same_topic_ratio: float = 0.4,
    seed: int = 42,
):
    """Generate adversarial training JSONL.

    Each line is a JSON dict with:
        question, known, retrieved, q_amr, f_amr, slots,
        evidence, update, support, type
    """
    random.seed(seed)

    unified: list[UnifiedExample] = []
    with open(jsonl_path) as f:
        for line in f:
            line = line.strip()
            if line:
                unified.append(UnifiedExample.model_validate_json(line))

    # Parse all questions and facts
    print("Parsing questions to AMR...")
    all_questions = list(set(ex.question for ex in unified))
    q_amrs = parse_to_amr(all_questions)
    q_amr_map = dict(zip(all_questions, q_amrs))

    all_fact_texts = set()
    for ex in unified:
        for f in ex.facts:
            all_fact_texts.add(f.content)
    all_fact_texts = list(all_fact_texts)
    print(f"Parsing {len(all_fact_texts)} facts to AMR...")
    f_amrs = parse_to_amr(all_fact_texts)
    f_amr_map = dict(zip(all_fact_texts, f_amrs))

    # Group examples by domain for same-topic sampling
    by_domain: dict[str, list[int]] = {}
    for i, ex in enumerate(unified):
        by_domain.setdefault(ex.domain, []).append(i)

    examples = []
    counts = {"cross_example": 0, "wrong_slot": 0, "entity_swap": 0,
              "direct_answer": 0, "same_topic": 0}

    for ex_idx, ex in enumerate(unified):
        if ex.is_unanswerable:
            continue

        q_amr_raw = q_amr_map[ex.question]
        q_amr_lin = linearize_amr(q_amr_raw)
        q_slots = extract_slots(q_amr_raw)
        q_topic = _extract_question_topic(ex.question)

        unknown_role = None
        for role, concept in q_slots.items():
            if "amr-unknown" in concept:
                unknown_role = role
                break

        correct_fact_indices = {s.retrieved_fact_index for s in ex.steps}

        # --- Type 1: Cross-example distractors ---
        if random.random() < cross_example_ratio:
            other_idx = random.choice([i for i in range(len(unified)) if i != ex_idx])
            other_ex = unified[other_idx]
            other_fact = random.choice(other_ex.facts).content
            f_amr_raw = f_amr_map.get(other_fact)
            if f_amr_raw:
                slot_analysis = build_slot_analysis(q_amr_raw, f_amr_raw)
                f_topic = _extract_fact_topic(other_fact)
                evidence = random.choice(CROSS_EVIDENCE).format(
                    topic=f_topic, q_topic=q_topic,
                )
                update = random.choice(CROSS_UPDATE).format(q_topic=q_topic)
                examples.append({
                    "question": ex.question,
                    "known": "nothing",
                    "retrieved": other_fact,
                    "q_amr": q_amr_lin,
                    "f_amr": linearize_amr(f_amr_raw),
                    "slots": slot_analysis,
                    "evidence": evidence,
                    "update": update,
                    "support": "irrelevant",
                    "type": "cross_example",
                })
                counts["cross_example"] += 1

        # --- Type 2: Wrong-slot fillers ---
        if unknown_role and random.random() < wrong_slot_ratio:
            for fi, fact in enumerate(ex.facts):
                if fi in correct_fact_indices:
                    continue
                f_amr_raw = f_amr_map.get(fact.content)
                if not f_amr_raw:
                    continue
                missing = find_missing_slot(q_amr_raw, f_amr_raw)
                if not missing:
                    continue

                slot_analysis = build_slot_analysis(q_amr_raw, f_amr_raw)
                f_slots = extract_slots(f_amr_raw)
                provided = ", ".join(f_slots.keys()) if f_slots else "background info"

                # Classify: same entity → weak_support, different → irrelevant
                same_entity = _shared_entities(ex.question, fact.content)
                entity_name = q_topic.split()[0] if q_topic else "the subject"

                if same_entity:
                    evidence = random.choice(WRONG_SLOT_EVIDENCE_SAME_ENTITY).format(
                        entity=entity_name, provided=provided, needed=missing,
                    )
                    support = "weak_support"
                else:
                    evidence = random.choice(WRONG_SLOT_EVIDENCE_DIFF_ENTITY).format(
                        entity=entity_name, provided=provided, needed=missing,
                    )
                    support = "irrelevant"

                update = random.choice(WRONG_SLOT_UPDATE).format(
                    needed=missing, entity=entity_name,
                )
                examples.append({
                    "question": ex.question,
                    "known": "nothing",
                    "retrieved": fact.content,
                    "q_amr": q_amr_lin,
                    "f_amr": linearize_amr(f_amr_raw),
                    "slots": slot_analysis,
                    "evidence": evidence,
                    "update": update,
                    "support": support,
                    "type": "wrong_slot",
                })
                counts["wrong_slot"] += 1
                break  # one per example

        # --- Type 3: Entity-swapped fakes ---
        if random.random() < entity_swap_ratio:
            for step in ex.steps:
                if step.support != "strong_support":
                    continue
                original = step.retrieved_text
                names = extract_names(f_amr_map.get(original, ""))
                if not names:
                    continue

                real_name = names[0]
                fake_name = random.choice(FAKE_PEOPLE)
                # Full-name replacement, not just last name
                swapped = original.replace(real_name, fake_name)
                if swapped == original:
                    # Try last-name only as fallback
                    swapped = original.replace(
                        real_name.split()[-1], fake_name.split()[-1],
                    )
                if swapped == original:
                    continue

                swapped_amr_list = parse_to_amr([swapped])
                if not swapped_amr_list or not swapped_amr_list[0]:
                    continue
                swapped_amr = swapped_amr_list[0]
                slot_analysis = build_slot_analysis(q_amr_raw, swapped_amr)

                evidence = random.choice(SWAP_EVIDENCE).format(
                    fake_entity=fake_name, real_entity=real_name,
                )
                update = random.choice(SWAP_UPDATE).format(
                    fake_entity=fake_name, real_entity=real_name,
                )
                examples.append({
                    "question": ex.question,
                    "known": "nothing",
                    "retrieved": swapped,
                    "q_amr": q_amr_lin,
                    "f_amr": linearize_amr(swapped_amr),
                    "slots": slot_analysis,
                    "evidence": evidence,
                    "update": update,
                    "support": "weak_against",
                    "type": "entity_swap",
                })
                counts["entity_swap"] += 1
                break

        # --- Type 4: Direct-answer positives ---
        if random.random() < direct_answer_ratio:
            for step in ex.steps:
                if step.support != "strong_support":
                    continue
                f_amr_raw = f_amr_map.get(step.retrieved_text)
                if not f_amr_raw:
                    continue
                f_amr_lin = linearize_amr(f_amr_raw)
                slot_analysis = build_slot_analysis(q_amr_raw, f_amr_raw)
                answer_detail = step.evidence or step.retrieved_text
                if len(answer_detail) > 100:
                    answer_detail = answer_detail[:97] + "..."
                slot_name = unknown_role or "answer"

                evidence = random.choice(DIRECT_EVIDENCE).format(
                    answer_detail=answer_detail, slot=slot_name,
                )
                update = random.choice(DIRECT_UPDATE).format(
                    answer_detail=answer_detail,
                )

                # Vary known field
                known_options = ["nothing"]
                if step.known and step.known != "nothing":
                    known_options.append(step.known)
                known = random.choice(known_options)

                examples.append({
                    "question": ex.question,
                    "known": known,
                    "retrieved": step.retrieved_text,
                    "q_amr": q_amr_lin,
                    "f_amr": f_amr_lin,
                    "slots": slot_analysis,
                    "evidence": evidence,
                    "update": update,
                    "support": "strong_support",
                    "type": "direct_answer",
                })
                counts["direct_answer"] += 1
                break  # one per example

        # --- Type 5: Same-topic distractors ---
        if random.random() < same_topic_ratio:
            domain_peers = by_domain.get(ex.domain, [])
            peers = [i for i in domain_peers if i != ex_idx]
            if peers:
                other_idx = random.choice(peers)
                other_ex = unified[other_idx]
                # Pick an answer-providing fact from the other example
                other_facts = [s.retrieved_text for s in other_ex.steps
                               if s.support == "strong_support"]
                if not other_facts:
                    other_facts = [f.content for f in other_ex.facts]
                distractor = random.choice(other_facts)
                f_amr_raw = f_amr_map.get(distractor)
                if f_amr_raw:
                    slot_analysis = build_slot_analysis(q_amr_raw, f_amr_raw)
                    other_topic = _extract_question_topic(other_ex.question)
                    evidence = random.choice(SAME_TOPIC_EVIDENCE).format(
                        other_topic=other_topic, q_topic=q_topic,
                        domain=ex.domain,
                    )
                    update = random.choice(SAME_TOPIC_UPDATE).format(
                        other_topic=other_topic, q_topic=q_topic,
                    )
                    examples.append({
                        "question": ex.question,
                        "known": "nothing",
                        "retrieved": distractor,
                        "q_amr": q_amr_lin,
                        "f_amr": linearize_amr(f_amr_raw),
                        "slots": slot_analysis,
                        "evidence": evidence,
                        "update": update,
                        "support": "weak_against",
                        "type": "same_topic",
                    })
                    counts["same_topic"] += 1

    # Shuffle to avoid type clustering
    random.shuffle(examples)

    print(f"Generated {len(examples)} adversarial examples:")
    for t, n in sorted(counts.items()):
        print(f"  {t}: {n}")

    # Support distribution
    from collections import Counter
    support_dist = Counter(ex["support"] for ex in examples)
    print(f"Support distribution: {dict(support_dist)}")

    with open(output_path, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    print(f"Written to {output_path}")
    return examples


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("input", help="Path to unified JSONL")
    parser.add_argument("--output", default="data/adversarial_v2.jsonl")
    parser.add_argument("--cross-ratio", type=float, default=0.4)
    parser.add_argument("--wrong-slot-ratio", type=float, default=0.5)
    parser.add_argument("--swap-ratio", type=float, default=0.4)
    parser.add_argument("--direct-ratio", type=float, default=0.8)
    parser.add_argument("--same-topic-ratio", type=float, default=0.4)
    args = parser.parse_args()
    generate_adversarial_examples(
        args.input, args.output,
        cross_example_ratio=args.cross_ratio,
        wrong_slot_ratio=args.wrong_slot_ratio,
        entity_swap_ratio=args.swap_ratio,
        direct_answer_ratio=args.direct_ratio,
        same_topic_ratio=args.same_topic_ratio,
    )
