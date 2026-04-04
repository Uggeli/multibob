"""PyTorch Dataset for Bayesian reasoning training examples."""

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import GPT2Tokenizer

from reason.bayesian_schema import BayesianExample
from reason.tokens import setup_tokenizer


def render_bayesian_template(example: BayesianExample) -> str:
    """Render a BayesianExample into training text."""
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


class BayesianDataset(Dataset):
    """Dataset for Bayesian reasoning training examples."""

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer: GPT2Tokenizer,
        max_length: int = 512,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.token_ids = setup_tokenizer(tokenizer)

        self.examples: list[BayesianExample] = []
        with open(jsonl_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    self.examples.append(BayesianExample.model_validate_json(line))

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> dict:
        example = self.examples[idx]
        text = render_bayesian_template(example)

        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_tensors=None,
        )
        input_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]

        # For Bayesian examples, no masking — model learns the full chain
        labels = list(input_ids)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }
