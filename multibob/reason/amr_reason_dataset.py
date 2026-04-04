"""Dataset for AMR-augmented ReasonBob training.

Two discrete task types — each inference call does ONE thing:

1. **Evaluate**: (question, known, retrieved, AMR slots) → (evidence, update, support)
   The model assesses a single retrieved fact. The orchestrator decides what to do next.

2. **Answer**: (question, known, supports) → (answer, calibration)
   The model synthesizes a final answer from accumulated knowledge.

AMR additions to evaluate examples:
  - Q_AMR: linearized AMR of the question (shows what's unknown)
  - F_AMR: linearized AMR of the retrieved fact (shows what's provided)
  - Slots: explicit slot comparison (e.g., "need :ARG0, have :location :time -> missing :ARG0")
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import GPT2Tokenizer

from reason.unified_schema import UnifiedExample
from reason.tokens import setup_tokenizer
from reason.amr_utils import parse_to_amr, linearize_amr, extract_slots, find_missing_slot

SEPARATOR = "---"


def render_evaluate(
    question: str,
    known: str,
    retrieved: str,
    score: float | None,
    q_amr: str,
    f_amr: str,
    slot_analysis: str,
) -> str:
    """Evaluate prompt: assess one retrieved fact."""
    lines = [
        f"Question: {question}",
        f"Known: {known}",
        f"Retrieved: {retrieved}",
    ]
    if score is not None:
        lines.append(f"Score: {score:.3f}")
    lines.append(f"Q_AMR: {q_amr}")
    lines.append(f"F_AMR: {f_amr}")
    lines.append(f"Slots: {slot_analysis}")
    lines.append(SEPARATOR)
    return "\n".join(lines) + "\n"


def render_answer(
    question: str,
    known: str,
    supports: list[str],
) -> str:
    """Answer prompt: synthesize from accumulated knowledge."""
    lines = [
        f"Question: {question}",
        f"Known: {known}",
    ]
    for i, sup in enumerate(supports):
        lines.append(f"Step {i}: {sup}")
    lines.append(SEPARATOR)
    return "\n".join(lines) + "\n"


def build_slot_analysis(q_amr_str: str, f_amr_str: str) -> str:
    """Build human-readable slot comparison string.

    Examples:
        "need :ARG0 (who), have :ARG1 :location :time -> missing :ARG0"
        "need :ARG0 (who), have :ARG0 :ARG1 -> :ARG0 filled"
        "need type :mod, have :ARG1-of :mod -> :mod filled"
    """
    q_slots = extract_slots(q_amr_str)
    f_slots = extract_slots(f_amr_str)

    # Find the unknown slot
    unknown_role = None
    for role, concept in q_slots.items():
        if "amr-unknown" in concept:
            unknown_role = role
            break

    if unknown_role is None:
        return "no wh-question detected"

    role_desc = {
        ":ARG0": "who/agent",
        ":ARG1": "what/patient",
        ":ARG2": "to-whom/goal",
        ":location": "where",
        ":time": "when",
        ":manner": "how",
        ":purpose": "why",
        ":mod": "type/which",
    }
    need_desc = role_desc.get(unknown_role, unknown_role)
    have_roles = " ".join(sorted(f_slots.keys()))

    if unknown_role in f_slots:
        return f"need {unknown_role} ({need_desc}), have {have_roles} -> {unknown_role} filled"
    else:
        return f"need {unknown_role} ({need_desc}), have {have_roles} -> missing {unknown_role}"


def build_loss_mask(input_ids: list[int], tokenizer: GPT2Tokenizer) -> list[int]:
    """Mask everything before separator."""
    labels = list(input_ids)
    sep_tokens = tokenizer.encode(f"\n{SEPARATOR}\n")
    sep_len = len(sep_tokens)

    sep_end = 0
    for i in range(len(labels) - sep_len + 1):
        if input_ids[i:i + sep_len] == sep_tokens:
            sep_end = i + sep_len
            break

    for i in range(sep_end):
        labels[i] = -100

    return labels


class AMRReasonBobDataset(Dataset):
    """ReasonBob dataset with discrete evaluate/answer tasks.

    Evaluate examples: assess one fact with AMR slot analysis
    Answer examples: synthesize final answer from accumulated knowledge
    """

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer: GPT2Tokenizer,
        max_length: int = 512,
        embedder=None,
        adversarial_path: str | Path | None = None,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.token_ids = setup_tokenizer(tokenizer)

        self.examples: list[str] = []
        n_evaluate = 0
        n_answer = 0

        # Load unified examples
        unified: list[UnifiedExample] = []
        with open(jsonl_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    unified.append(UnifiedExample.model_validate_json(line))

        # Batch-parse all questions and facts to AMR
        print("  Parsing questions to AMR...")
        all_questions = list(set(ex.question for ex in unified))
        q_amrs = parse_to_amr(all_questions)
        q_amr_map = dict(zip(all_questions, q_amrs))

        all_facts = set()
        for ex in unified:
            for f in ex.facts:
                all_facts.add(f.content)
            for step in ex.steps:
                all_facts.add(step.retrieved_text)
        all_facts = list(all_facts)
        print(f"  Parsing {len(all_facts)} facts to AMR...")
        f_amrs = parse_to_amr(all_facts)
        f_amr_map = dict(zip(all_facts, f_amrs))

        # Compute FAISS scores if embedder provided
        scores: dict[tuple[str, str], float] = {}
        if embedder:
            scores = self._compute_scores(unified, embedder)

        # Build examples
        multihop_upsampled = 0
        for ex in unified:
            q_amr = linearize_amr(q_amr_map[ex.question])
            known_parts = []
            supports = []

            # Each step → one evaluate example
            for si, step in enumerate(ex.steps):
                known = "; ".join(known_parts) if known_parts else "nothing"
                f_text = step.retrieved_text
                f_amr = linearize_amr(f_amr_map[f_text])
                slot_analysis = build_slot_analysis(q_amr_map[ex.question], f_amr_map[f_text])
                score = scores.get((step.query, f_text))

                prompt = render_evaluate(
                    ex.question, known, f_text, score,
                    q_amr, f_amr, slot_analysis,
                )
                target = (
                    f"Evidence: {step.evidence}\n"
                    f"Update: {step.update}\n"
                    f"Support: {step.support}\n"
                )
                self.examples.append(prompt + target)
                n_evaluate += 1

                # Multi-hop upsampling: 2x for intermediate steps (step 1+)
                if si > 0:
                    self.examples.append(prompt + target)
                    multihop_upsampled += 1

                # Accumulate for next step
                if step.support in ("strong_support", "weak_support"):
                    known_parts.append(step.evidence)
                supports.append(step.support)

            # One answer example per unified source
            known = "; ".join(known_parts) if known_parts else "nothing"
            answer_prompt = render_answer(ex.question, known, supports)
            answer_target = (
                f"Answer: {ex.answer}\n"
                f"Calibration: {ex.calibration}\n"
            )
            self.examples.append(answer_prompt + answer_target)
            n_answer += 1

        # Load adversarial examples if provided
        n_adversarial = 0
        if adversarial_path and Path(adversarial_path).exists():
            with open(adversarial_path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    adv = json.loads(line)
                    prompt = render_evaluate(
                        adv["question"],
                        adv.get("known", "nothing"),
                        adv["retrieved"],
                        None,  # no FAISS score for adversarial
                        adv.get("q_amr", ""),
                        adv.get("f_amr", ""),
                        adv.get("slots", ""),
                    )
                    target = (
                        f"Evidence: {adv['evidence']}\n"
                        f"Update: {adv['update']}\n"
                        f"Support: {adv['support']}\n"
                    )
                    self.examples.append(prompt + target)
                    n_adversarial += 1

        # Calibration augmentation: synthesize answer examples for
        # underrepresented calibration levels from adversarial evaluate data.
        # Groups adversarial examples by support level and creates answer
        # chains that map to moderate/low/insufficient/high calibrations.
        n_cal_aug = 0
        if n_adversarial > 0:
            n_cal_aug = self._augment_calibration(unified, n_adversarial)

        print(f"AMRReasonBobDataset: {len(self.examples)} examples "
              f"({n_evaluate} evaluate, {n_answer} answer, "
              f"{n_adversarial} adversarial, {n_cal_aug} cal_augmented, "
              f"{multihop_upsampled} multi-hop upsampled, "
              f"{len(unified)} sources)")

    def _augment_calibration(
        self,
        unified: list[UnifiedExample],
        n_adversarial: int,
    ) -> int:
        """Synthesize answer-mode examples for underrepresented calibration levels.

        The main training data is ~100:1 certain:high. This creates answer
        examples with varied support chains to teach all 5 calibration levels.
        """
        import random as _rng

        # Collect evidence snippets and questions for synthesis
        evidence_pool = []
        questions = []
        for ex in unified:
            questions.append(ex.question)
            for step in ex.steps:
                if step.evidence:
                    evidence_pool.append(step.evidence)

        if not evidence_pool or not questions:
            return 0

        # Target: ~10% of adversarial count per calibration level
        target_per_cal = max(n_adversarial // 10, 20)
        count = 0

        # Support chains → calibration mapping
        chains = {
            "high": [
                ["irrelevant", "strong_support"],
                ["neutral", "strong_support"],
                ["weak_against", "strong_support"],
            ],
            "moderate": [
                ["weak_support"],
                ["weak_support", "weak_support"],
                ["irrelevant", "weak_support"],
            ],
            "low": [
                ["neutral"],
                ["neutral", "neutral"],
            ],
            "insufficient": [
                ["irrelevant"],
                ["weak_against"],
                ["irrelevant", "weak_against"],
            ],
        }

        dunno_answers = [
            "The available facts do not contain the information needed to answer this question.",
            "Unable to determine the answer from the retrieved evidence.",
            "No conclusive information found in the available data.",
            "The evidence does not support a definitive answer.",
        ]

        for calibration, patterns in chains.items():
            for _ in range(target_per_cal):
                pattern = _rng.choice(patterns)
                question = _rng.choice(questions)

                if calibration in ("certain", "high"):
                    known = _rng.choice(evidence_pool)
                elif calibration == "moderate":
                    known = _rng.choice(evidence_pool)[:60] + "..."
                else:
                    known = "nothing"

                if calibration == "insufficient":
                    answer = _rng.choice(dunno_answers)
                elif calibration == "low":
                    answer = f"Very limited evidence. Tentatively: {_rng.choice(evidence_pool)[:60]}..."
                elif calibration == "moderate":
                    answer = f"Partial evidence suggests: {_rng.choice(evidence_pool)[:80]}..."
                else:
                    # high: recovered after noise
                    ex = _rng.choice(unified)
                    answer = f"After filtering noise: {ex.answer}"

                prompt = render_answer(question, known, pattern)
                target = f"Answer: {answer}\nCalibration: {calibration}\n"
                self.examples.append(prompt + target)
                count += 1

        return count

    @staticmethod
    def _compute_scores(
        unified: list[UnifiedExample], embedder,
    ) -> dict[tuple[str, str], float]:
        """Batch-compute cosine similarity between queries and retrieved facts."""
        import numpy as np

        pairs: list[tuple[str, str]] = []
        for ex in unified:
            for step in ex.steps:
                pairs.append((step.query, step.retrieved_text))

        if not pairs:
            return {}

        queries, facts = zip(*pairs)
        q_embs = embedder.embed_texts(list(queries))
        f_embs = embedder.embed_texts(list(facts))

        q_norm = q_embs / (np.linalg.norm(q_embs, axis=1, keepdims=True) + 1e-8)
        f_norm = f_embs / (np.linalg.norm(f_embs, axis=1, keepdims=True) + 1e-8)
        sims = (q_norm * f_norm).sum(axis=1)

        scores = {}
        for (q, f), sim in zip(pairs, sims):
            scores[(q, f)] = float(sim)

        print(f"  Computing FAISS scores... {len(pairs)} pairs")
        return scores

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        text = self.examples[idx]

        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_tensors=None,
        )
        input_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]

        labels = build_loss_mask(input_ids, self.tokenizer)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }
