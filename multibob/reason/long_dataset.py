"""Dataset for long concatenated sequences — used for Context Bob training."""

import json
from pathlib import Path

import torch
from torch.utils.data import Dataset
from transformers import GPT2Tokenizer

from reason.tokens import setup_tokenizer


class LongSequenceDataset(Dataset):
    """Loads pre-concatenated text sequences for Context Bob training.

    Each line in the JSONL file has {"text": "..."}.
    No loss masking — model learns the full sequence.
    """

    def __init__(
        self,
        jsonl_path: str | Path,
        tokenizer: GPT2Tokenizer,
        max_length: int = 2048,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.token_ids = setup_tokenizer(tokenizer)

        self.texts: list[str] = []
        with open(jsonl_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    data = json.loads(line)
                    self.texts.append(data["text"])

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        text = self.texts[idx]

        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            return_tensors=None,
        )
        input_ids = encoding["input_ids"]
        attention_mask = encoding["attention_mask"]
        labels = list(input_ids)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }
