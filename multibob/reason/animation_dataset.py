"""Dataset for AnimationBob training — (question, response) → animation labels."""

import json

import torch
from torch.utils.data import Dataset
from transformers import GPT2Tokenizer


class AnimationDataset(Dataset):
    """Loads animation-labeled examples and formats as AnimationBob prompt/completion pairs.

    Input format (JSONL):
        {"question": "...", "response": "...", "state": "explaining",
         "zip_target": "last_user", "zip_position": "right", "zip_action": "gesture"}

    Tokenized format:
        Question: {question}
        Response: {response}
        ---
        State: {state}
        Zip: {zip_target} {zip_position} {zip_action}

    Loss is masked on the prompt portion (before "---\\n").
    """

    def __init__(
        self,
        data_path: str,
        tokenizer: GPT2Tokenizer,
        max_length: int = 384,
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.examples = []

        with open(data_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        self.examples.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        ex = self.examples[idx]

        prompt = (
            f"Question: {ex['question']}\n"
            f"Response: {ex['response']}\n"
            "---\n"
        )
        completion = (
            f"State: {ex['state']}\n"
            f"Zip: {ex['zip_target']} {ex['zip_position']} {ex['zip_action']}\n"
        )

        full_text = prompt + completion
        tokens = self.tokenizer.encode(full_text)

        prompt_tokens = self.tokenizer.encode(prompt)
        prompt_len = len(prompt_tokens)

        if len(tokens) > self.max_length:
            tokens = tokens[: self.max_length]

        input_ids = torch.tensor(tokens, dtype=torch.long)
        labels = input_ids.clone()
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
