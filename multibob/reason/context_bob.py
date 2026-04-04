"""Context Bob — learned context compression for growing reasoning chains.

Combines importance scoring (Filter pattern) with slot-attention compression
(RetrieverBuilder pattern) to compress long context into a fixed token budget.
"""

import math

import torch
import torch.nn as nn


class ContextBob(nn.Module):
    """Scores token importance and compresses context via slot attention.

    Args:
        embed_dim: model embedding dimension (1024 for GPT-2 Medium)
        num_compress_tokens: number of output context tokens (budget)
        num_importance_queries: learned queries for scoring importance
        num_heads: attention heads for importance scoring
    """

    def __init__(
        self,
        embed_dim: int = 1024,
        num_compress_tokens: int = 64,
        num_importance_queries: int = 8,
        num_heads: int = 4,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_compress_tokens = num_compress_tokens
        self.num_importance_queries = num_importance_queries
        self.num_heads = num_heads

        # --- Importance scoring (Filter pattern) ---
        self.importance_queries = nn.Parameter(
            torch.randn(num_importance_queries, embed_dim) * 0.02
        )
        self.key_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.score_head = nn.Linear(num_importance_queries, 1, bias=False)

        # --- Slot attention compression (RetrieverBuilder pattern) ---
        self.compress_queries = nn.Parameter(
            torch.randn(num_compress_tokens, embed_dim) * 0.02
        )
        self.compress_k = nn.Linear(embed_dim, embed_dim, bias=False)
        self.compress_v = nn.Linear(embed_dim, embed_dim, bias=False)

    def score_importance(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Score importance of each token position.

        Args:
            embeddings: (B, T, D) token embeddings
        Returns:
            scores: (B, T) importance in [0, 1]
        """
        B, T, D = embeddings.shape

        # Learned queries attend over token keys
        keys = self.key_proj(embeddings)  # (B, T, D)
        queries = self.importance_queries.unsqueeze(0).expand(B, -1, -1)  # (B, Q, D)

        # (B, Q, T)
        attn = torch.bmm(queries, keys.transpose(1, 2)) / math.sqrt(D)
        attn = torch.softmax(attn, dim=-1)

        # Compress Q attention values per token into single score
        # attn: (B, Q, T) -> transpose to (B, T, Q) -> score_head -> (B, T, 1)
        scores = self.score_head(attn.transpose(1, 2)).squeeze(-1)  # (B, T)
        scores = torch.sigmoid(scores)

        return scores

    def compress(
        self, embeddings: torch.Tensor, scores: torch.Tensor
    ) -> torch.Tensor:
        """Compress scored embeddings into fixed-width context via slot attention.

        Attention logits are biased by log(scores) so low-importance tokens
        get near-zero attention weight. Fully differentiable.

        Args:
            embeddings: (B, T, D)
            scores: (B, T) importance weights in [0, 1]
        Returns:
            compressed: (B, num_compress_tokens, D)
        """
        B, T, D = embeddings.shape

        # Slot attention: compress_queries attend over embeddings
        cq = self.compress_queries.unsqueeze(0).expand(B, -1, -1)  # (B, C, D)
        ck = self.compress_k(embeddings)  # (B, T, D)
        cv = self.compress_v(embeddings)  # (B, T, D)

        # (B, C, T)
        attn_logits = torch.bmm(cq, ck.transpose(1, 2)) / math.sqrt(D)

        # Bias by log(scores) — suppresses low-importance tokens
        score_bias = torch.log(scores + 1e-8).unsqueeze(1)  # (B, 1, T)
        attn_logits = attn_logits + score_bias

        attn = torch.softmax(attn_logits, dim=-1)  # (B, C, T)
        compressed = torch.bmm(attn, cv)  # (B, C, D)

        return compressed

    def forward(
        self, embeddings: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score importance then compress.

        Args:
            embeddings: (B, T, D) token embeddings from reasoning chain
        Returns:
            compressed: (B, num_compress_tokens, D)
            scores: (B, T) importance scores for diagnostics
        """
        scores = self.score_importance(embeddings)
        compressed = self.compress(embeddings, scores)
        return compressed, scores
