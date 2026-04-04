"""PyTorch Dataset for REASON training examples."""

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import GPT2Tokenizer

from reason.schema import ReasonExample
from reason.tokens import setup_tokenizer


def render_template(example: ReasonExample) -> str:
    """Render a ReasonExample into the training template text."""
    lines = ["<facts>"]
    for fact in example.facts:
        lines.append(f"- {fact.content}")
    lines.append("</facts>")

    lines.append("<reason>")
    lines.append(f"Question: {example.question}")

    for step in example.steps:
        lines.append(f"Known: {step.known}")
        lines.append(f"Unknown: {step.unknown}")
        lines.append(f"<query>{step.query}</query>")
        lines.append(f"Retrieved: {step.retrieved_text}")
        lines.append(f"Confidence: {step.confidence}")

    lines.append(f"Answer: {example.answer}")
    lines.append("</reason>")

    return "\n".join(lines)


def build_loss_mask(
    input_ids: list[int],
    tokenizer: GPT2Tokenizer,
    token_ids: dict[str, int],
) -> list[int]:
    """Build labels with -100 for positions where loss should not be computed.

    Masked regions:
    - <facts>...</facts> block (system-provided context)
    - Retrieved: ... lines up to the next Known:/Unknown:/Answer:/</reason> (system-injected)

    For causal LM, labels are shifted by 1 internally by the model, so we mask
    the same positions as input_ids and let HuggingFace handle the shift.
    """
    labels = list(input_ids)  # copy
    n = len(labels)

    facts_start = token_ids["<facts>"]
    facts_end = token_ids["</facts>"]

    # Mask <facts>...</facts> block (inclusive of both tags)
    in_facts = False
    for i in range(n):
        if input_ids[i] == facts_start:
            in_facts = True
        if in_facts:
            labels[i] = -100
        if input_ids[i] == facts_end:
            in_facts = False

    # Mask "Retrieved: ..." lines.
    # Find "Retrieved:" as a token sequence, mask until next "Known:"/"Unknown:"/"Answer:"/"</reason>"
    # We decode to find boundaries since tokenization of "Retrieved:" varies.
    retrieved_prefix = tokenizer.encode("\nRetrieved:", add_special_tokens=False)
    known_prefix = tokenizer.encode("\nKnown:", add_special_tokens=False)
    unknown_prefix = tokenizer.encode("\nUnknown:", add_special_tokens=False)
    answer_prefix = tokenizer.encode("\nAnswer:", add_special_tokens=False)

    confidence_prefix = tokenizer.encode("\nConfidence:", add_special_tokens=False)
    boundary_prefixes = [confidence_prefix, known_prefix, unknown_prefix, answer_prefix, [token_ids["</reason>"]]]

    def _matches_at(pos: int, prefix: list[int]) -> bool:
        if pos + len(prefix) > n:
            return False
        return input_ids[pos : pos + len(prefix)] == prefix

    i = 0
    while i < n:
        if _matches_at(i, retrieved_prefix):
            # Mask from here until a boundary prefix
            j = i + len(retrieved_prefix)
            while j < n:
                if any(_matches_at(j, bp) for bp in boundary_prefixes):
                    break
                j += 1
            for k in range(i, j):
                labels[k] = -100
            i = j
        else:
            i += 1

    return labels


class ReasonDataset(Dataset):
    """Dataset for REASON training examples."""

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer: GPT2Tokenizer,
        max_length: int = 512,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.token_ids = setup_tokenizer(tokenizer)

        self.examples: list[ReasonExample] = []
        with open(jsonl_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    self.examples.append(ReasonExample.model_validate_json(line))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        example = self.examples[idx]
        text = render_template(example)

        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_tensors=None,  # return plain lists
        )
        input_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]

        labels = build_loss_mask(input_ids, self.tokenizer, self.token_ids)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "fact_texts": [f.content for f in example.facts],
        }


def collate_fn(batch: list[dict], pad_token_id: int = 50256) -> dict:
    """Collate with left-padding for causal LM.

    pad_token_id defaults to GPT-2's eos_token_id (50256).
    """
    max_len = max(b["input_ids"].size(0) for b in batch)

    input_ids = []
    labels = []
    attention_mask = []
    weights = []
    fact_texts = []
    has_facts = any("fact_texts" in b for b in batch)
    has_weights = "weights" in batch[0]

    for b in batch:
        seq_len = b["input_ids"].size(0)
        pad_len = max_len - seq_len

        # Left-pad: pad on the left so the last token is always at the end
        input_ids.append(
            torch.cat([torch.full((pad_len,), pad_token_id, dtype=torch.long), b["input_ids"]])
        )
        labels.append(
            torch.cat([torch.full((pad_len,), -100, dtype=torch.long), b["labels"]])
        )
        attention_mask.append(
            torch.cat([torch.zeros(pad_len, dtype=torch.long), b["attention_mask"]])
        )
        if has_weights:
            weights.append(
                torch.cat([torch.zeros(pad_len, dtype=torch.float), b["weights"]])
            )
        if has_facts:
            fact_texts.append(b.get("fact_texts", []))

    result = {
        "input_ids": torch.stack(input_ids),
        "labels": torch.stack(labels),
        "attention_mask": torch.stack(attention_mask),
    }
    if has_weights:
        result["weights"] = torch.stack(weights)
    if has_facts:
        result["fact_texts"] = fact_texts
    return result
