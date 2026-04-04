"""PyTorch Dataset for unified REASON + Bayesian training examples.

Supports:
- Unified examples (retrieval + Bayesian belief tracking)
- Pure Bayesian examples (probability calibration only)
- Failed search recovery augmentation (swap in wrong facts)
"""

import json
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import GPT2Tokenizer

from reason.unified_schema import UnifiedExample, expected_calibration
from reason.bayesian_schema import BayesianExample
from reason.tokens import setup_tokenizer


def render_unified_template(example: UnifiedExample) -> str:
    """Render a UnifiedExample into the training template text."""
    lines = ["<facts>"]
    for fact in example.facts:
        lines.append(f"- {fact.content}")
    lines.append("</facts>")

    lines.append("<reason>")
    lines.append(f"Question: {example.question}")
    lines.append(f"Prior: {example.prior}")

    for step in example.steps:
        lines.append(f"Known: {step.known}")
        lines.append(f"Unknown: {step.unknown}")
        lines.append(f"<query>{step.query}</query>")
        lines.append(f"Retrieved: {step.retrieved_text}")
        lines.append(f"Evidence: {step.evidence}")
        lines.append(f"Update: {step.update}")
        lines.append(f"Support: {step.support}")

    lines.append(f"Answer: {example.answer}")
    lines.append(f"Calibration: {example.calibration}")
    lines.append("</reason>")

    return "\n".join(lines)


def render_bayesian_template(example: BayesianExample) -> str:
    """Render a BayesianExample into training text (probability-only)."""
    lines = ["<reason>"]
    lines.append(f"Question: {example.question}")
    lines.append(f"Prior: {example.prior}")

    for step in example.steps:
        lines.append(f"Evidence: {step.evidence}")
        lines.append(f"Update: {step.update}")
        lines.append(f"Support: {step.support}")

    lines.append(f"Answer: {example.answer}")
    lines.append(f"Calibration: {example.calibration}")
    lines.append("</reason>")

    return "\n".join(lines)


_STOPWORDS = frozenset(
    "what which who where when how does did is are was were the a an of in on "
    "at to for and or but not this that with from by do can has have had be been "
    "its it i we they my about".split()
)


def _make_retry_query(original_query: str, question: str, unknown: str) -> str:
    """Build a different query for retry using words from question/unknown."""
    original_words = set(original_query.lower().split())

    # Extract content words from question + unknown that aren't in original query
    all_text = question + " " + unknown
    seen = set()
    candidates = []
    for w in all_text.split():
        w_clean = w.strip("?.,!:;'\"").lower()
        if w_clean.endswith("'s"):
            w_clean = w_clean[:-2]
        if (w_clean and w_clean not in _STOPWORDS
                and w_clean not in original_words and w_clean not in seen):
            candidates.append(w_clean)
            seen.add(w_clean)

    if not candidates:
        # Fallback: shuffle original words
        words = original_query.split()
        random.shuffle(words)
        return " ".join(words)

    # Mix: 1-2 new words + 1 original word
    new = random.sample(candidates, min(2, len(candidates)))
    orig_list = list(original_words - _STOPWORDS)
    if orig_list:
        new.append(random.choice(orig_list))
    random.shuffle(new)
    return " ".join(new[:4])


def augment_failed_search(example: UnifiedExample) -> str:
    """Render a unified example with a wrong fact injected at step 0.

    Picks a random irrelevant fact for the first retrieval. The model
    must recognize it's irrelevant and continue to a second step where
    it gets the correct fact with a DIFFERENT query.
    """
    step0 = example.steps[0]
    correct_idx = step0.retrieved_fact_index
    all_indices = list(range(len(example.facts)))
    wrong_indices = [i for i in all_indices if i != correct_idx]

    if not wrong_indices:
        return render_unified_template(example)

    wrong_idx = random.choice(wrong_indices)
    wrong_fact = example.facts[wrong_idx].content
    correct_fact = example.facts[correct_idx].content

    lines = ["<facts>"]
    for fact in example.facts:
        lines.append(f"- {fact.content}")
    lines.append("</facts>")

    lines.append("<reason>")
    lines.append(f"Question: {example.question}")
    lines.append(f"Prior: {example.prior}")

    # Step 0: wrong retrieval
    lines.append(f"Known: {step0.known}")
    lines.append(f"Unknown: {step0.unknown}")
    lines.append(f"<query>{step0.query}</query>")
    lines.append(f"Retrieved: {wrong_fact}")
    lines.append(f"Evidence: This fact is not relevant to the question.")
    lines.append(f"Update: Retrieved information does not help answer the question. Need to search with different terms.")
    lines.append(f"Support: irrelevant")

    # Step 1: recovery with correct fact and DIFFERENT query
    known_text = step0.known
    if len(example.steps) > 1:
        known_text = example.steps[1].known
    lines.append(f"Known: {known_text}")
    lines.append(f"Unknown: {step0.unknown}")

    retry_query = _make_retry_query(step0.query, example.question, step0.unknown)
    lines.append(f"<query>{retry_query}</query>")
    lines.append(f"Retrieved: {correct_fact}")
    lines.append(f"Evidence: {step0.evidence}")
    lines.append(f"Update: {step0.update}")
    lines.append(f"Support: {step0.support}")

    # Continue with remaining steps if multi-step
    for step in example.steps[1:]:
        lines.append(f"Known: {step.known}")
        lines.append(f"Unknown: {step.unknown}")
        lines.append(f"<query>{step.query}</query>")
        lines.append(f"Retrieved: {step.retrieved_text}")
        lines.append(f"Evidence: {step.evidence}")
        lines.append(f"Update: {step.update}")
        lines.append(f"Support: {step.support}")

    lines.append(f"Answer: {example.answer}")
    # Calibration from full support sequence (irrelevant + recovery + rest)
    all_supports = ["irrelevant", step0.support] + [s.support for s in example.steps[1:]]
    cal = expected_calibration(all_supports)
    lines.append(f"Calibration: {cal}")
    lines.append("</reason>")

    return "\n".join(lines)


def build_process_reward_weights(
    input_ids: list[int],
    labels: list[int],
    tokenizer: GPT2Tokenizer,
    calibration: str,
) -> list[float]:
    """Build per-token loss weights for Lightman-style process reward.

    - Support: lines get 2x weight (critical step-level judgment)
    - Answer: lines get 0.5x when calibration is "insufficient" (don't punish "I don't know")
    - Everything else gets 1x
    - Masked tokens (labels == -100) are irrelevant (already excluded from loss)
    """
    n = len(input_ids)
    weights = [1.0] * n

    # GPT-2 encodes "\n" as token 198
    newline_id = tokenizer.encode("\n")[0]

    # Split tokens into lines at newline boundaries
    line_start = 0
    for i in range(n):
        if input_ids[i] == newline_id or i == n - 1:
            # Line ends here (at newline) or at last token
            end = i if input_ids[i] == newline_id else i + 1
            if line_start < end:
                line_text = tokenizer.decode(input_ids[line_start:end]).strip()

                weight = 1.0
                if line_text.startswith("Support:"):
                    weight = 2.0
                elif line_text.startswith("Answer:") and calibration == "insufficient":
                    weight = 0.5

                for j in range(line_start, end):
                    if labels[j] != -100:
                        weights[j] = weight

            line_start = i + 1

    return weights


def build_unified_loss_mask(
    input_ids: list[int],
    tokenizer: GPT2Tokenizer,
    token_ids: dict[str, int],
    bob_role: str | None = None,
) -> list[int]:
    """Build labels with -100 for masked positions.

    Args:
        bob_role: None = train all (original behavior),
                  "reasoning" = train Known/Unknown/Query/Answer/Calibration only,
                  "bayesian" = train Evidence/Update/Support only.

    Always masked: <facts>...</facts> block.
    """
    labels = list(input_ids)
    n = len(labels)

    facts_start = token_ids["<facts>"]
    facts_end = token_ids["</facts>"]

    # Mask <facts>...</facts> block
    in_facts = False
    for i in range(n):
        if input_ids[i] == facts_start:
            in_facts = True
        if in_facts:
            labels[i] = -100
        if input_ids[i] == facts_end:
            in_facts = False

    if bob_role is None:
        return labels

    # Role-based masking: scan lines and mask based on prefix
    # Reasoning Bob learns: Question, Prior, Known, Unknown, <query>, Answer, Calibration
    # Bayesian Bob learns: Retrieved, Evidence, Update, Support
    reasoning_prefixes = ("Question:", "Prior:", "Known:", "Unknown:", "Answer:", "Calibration:")
    bayesian_prefixes = ("Retrieved:", "Evidence:", "Update:", "Support:")

    if bob_role == "reasoning":
        keep_prefixes = reasoning_prefixes
    elif bob_role == "bayesian":
        keep_prefixes = bayesian_prefixes
    else:
        return labels

    newline_id = tokenizer.encode("\n")[0]

    # Also keep <query>...</query> for reasoning bob, <reason>/</reason> for both
    query_start = token_ids["<query>"]
    query_end = token_ids["</query>"]

    # Scan lines: mask tokens on lines whose prefix doesn't match the role
    line_start = 0
    for i in range(n):
        if input_ids[i] == newline_id or i == n - 1:
            end = i if input_ids[i] == newline_id else i + 1
            if line_start < end:
                line_text = tokenizer.decode(input_ids[line_start:end]).strip()

                # Check if this line belongs to this bob's role
                is_mine = any(line_text.startswith(p) for p in keep_prefixes)

                # Reasoning bob also keeps <query> lines
                if bob_role == "reasoning" and (
                    query_start in input_ids[line_start:end]
                    or query_end in input_ids[line_start:end]
                ):
                    is_mine = True

                if not is_mine:
                    for j in range(line_start, end):
                        labels[j] = -100

            line_start = i + 1

    return labels


class UnifiedDataset(Dataset):
    """Dataset for unified REASON + Bayesian training examples.

    Args:
        jsonl_path: Path to unified JSONL data.
        tokenizer: GPT-2 tokenizer.
        max_length: Max sequence length.
        bayesian_path: Optional path to Bayesian JSONL for mixed training.
        augment_ratio: Fraction of unified examples to augment with failed search (0-1).
    """

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer: GPT2Tokenizer,
        max_length: int = 512,
        bayesian_path: str | Path | None = None,
        augment_ratio: float = 0.3,
        process_reward: bool = False,
        bob_role: str | None = None,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.token_ids = setup_tokenizer(tokenizer)
        self.augment_ratio = augment_ratio
        self.process_reward = process_reward
        self.bob_role = bob_role

        # Load unified examples
        self.unified: list[UnifiedExample] = []
        with open(jsonl_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    self.unified.append(
                        UnifiedExample.model_validate_json(line)
                    )

        # Load Bayesian examples (probability-only training)
        self.bayesian: list[BayesianExample] = []
        if bayesian_path and Path(bayesian_path).exists():
            with open(bayesian_path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        self.bayesian.append(
                            BayesianExample.model_validate_json(line)
                        )

        self._total = len(self.unified) + len(self.bayesian)

    def __len__(self) -> int:
        return self._total

    def __getitem__(self, idx: int) -> dict:
        if idx < len(self.unified):
            example = self.unified[idx]

            # Randomly augment with failed search recovery
            if (not example.is_unanswerable
                    and random.random() < self.augment_ratio):
                text = augment_failed_search(example)
                # Compute calibration for augmented version
                step0 = example.steps[0]
                all_supports = (
                    ["irrelevant", step0.support]
                    + [s.support for s in example.steps[1:]]
                )
                calibration = expected_calibration(all_supports)
            else:
                text = render_unified_template(example)
                calibration = example.calibration
        else:
            # Bayesian example (probability-only)
            bay_idx = idx - len(self.unified)
            text = render_bayesian_template(self.bayesian[bay_idx])
            calibration = self.bayesian[bay_idx].calibration

        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_tensors=None,
        )
        input_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]

        labels = build_unified_loss_mask(
            input_ids, self.tokenizer, self.token_ids,
            bob_role=self.bob_role,
        )

        result = {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }

        if self.process_reward:
            weights = build_process_reward_weights(
                input_ids, labels, self.tokenizer, calibration,
            )
            result["weights"] = torch.tensor(weights, dtype=torch.float)

        # Include fact_texts for unified examples only
        if idx < len(self.unified):
            result["fact_texts"] = [
                f.content for f in self.unified[idx].facts
            ]

        return result
