"""Fact embedders: text -> dense vectors for FAISS retrieval."""

import numpy as np
import torch
import httpx
from transformers import GPT2LMHeadModel, GPT2Tokenizer


class FactEmbedder:
    """Embed fact strings into dense vectors using frozen GPT-2 Medium mid-layer hidden states."""

    def __init__(self, model: GPT2LMHeadModel, tokenizer: GPT2Tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self.dim = model.config.n_embd

    @torch.no_grad()
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed a list of text strings into (n, embed_dim) numpy array.

        Uses layer 12 hidden states (middle of 24 layers), mean-pooled across tokens.
        """
        embeddings = []
        for text in texts:
            tokens = self.tokenizer(
                text, return_tensors="pt", truncation=True, max_length=128
            ).to(self.device)

            outputs = self.model.transformer(
                **tokens, output_hidden_states=True
            )
            mid = len(outputs.hidden_states) // 2
            hidden = outputs.hidden_states[mid]  # (1, seq_len, embed_dim)

            # Mean-pool across token positions
            mask = tokens["attention_mask"].unsqueeze(-1)  # (1, seq_len, 1)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)  # (1, embed_dim)
            embeddings.append(pooled.squeeze(0).cpu().numpy())

        return np.stack(embeddings)  # (n, embed_dim)


class APIEmbedder:
    """Embed texts via an OpenAI-compatible embeddings API (LM Studio, etc.)."""

    def __init__(self, model: str, api_url: str = "http://localhost:1234/v1"):
        self.model_name = model
        self.api_url = api_url
        self.dim = self._detect_dim()

    def _detect_dim(self) -> int:
        """Detect embedding dimension with a probe call."""
        emb = self.embed_texts(["test"])
        return emb.shape[1]

    def embed_texts(self, texts: list[str]) -> np.ndarray:
        """Embed a list of text strings into (n, embed_dim) numpy array."""
        with httpx.Client() as client:
            resp = client.post(
                f"{self.api_url}/embeddings",
                json={"model": self.model_name, "input": texts},
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()["data"]
            # Sort by index to preserve order
            data.sort(key=lambda d: d["index"])
            return np.array([d["embedding"] for d in data], dtype=np.float32)
