"""Dataset for IntentBob training — question → intent labels."""

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import GPT2Tokenizer


class IntentDataset(Dataset):
    """Loads intent-labeled examples and formats as IntentBob prompt/completion pairs.

    Input format (JSONL):
        {"question": "...", "type": "factual", "complexity": "multi_hop",
         "entities": "entity1, entity2", "plan": "First find X, then Y"}

    Tokenized format:
        Question: {question}
        ---
        Type: {type}
        Complexity: {complexity}
        Entities: {entities}
        Plan: {plan}

    Loss is masked on the prompt portion (before "---\\n").
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: GPT2Tokenizer,
        max_length: int = 256,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []

        with open(data_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    self.examples.append(json.loads(line))

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]

        prompt = f"Question: {ex['question']}\n---\n"
        completion = (
            f"Type: {ex['type']}\n"
            f"Complexity: {ex['complexity']}\n"
            f"Entities: {ex['entities']}\n"
            f"Plan: {ex['plan']}\n"
        )

        full_text = prompt + completion
        tokens = self.tokenizer.encode(full_text)

        # Find where prompt ends (after "---\n")
        prompt_tokens = self.tokenizer.encode(prompt)
        prompt_len = len(prompt_tokens)

        # Truncate
        if len(tokens) > self.max_length:
            tokens = tokens[: self.max_length]

        input_ids = torch.tensor(tokens, dtype=torch.long)
        labels = input_ids.clone()
        # Mask prompt portion
        labels[:prompt_len] = -100

        attention_mask = torch.ones_like(input_ids)

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
        }


def collate_fn(batch: list[dict]) -> dict:
    """Pad batch to uniform length."""
    max_len = max(b["input_ids"].size(0) for b in batch)
    pad_id = 0

    input_ids = []
    labels = []
    attention_mask = []

    for b in batch:
        pad_len = max_len - b["input_ids"].size(0)
        input_ids.append(
            torch.cat([b["input_ids"], torch.full((pad_len,), pad_id, dtype=torch.long)])
        )
        labels.append(
            torch.cat([b["labels"], torch.full((pad_len,), -100, dtype=torch.long)])
        )
        attention_mask.append(
            torch.cat([b["attention_mask"], torch.zeros(pad_len, dtype=torch.long)])
        )

    return {
        "input_ids": torch.stack(input_ids),
        "labels": torch.stack(labels),
        "attention_mask": torch.stack(attention_mask),
    }
