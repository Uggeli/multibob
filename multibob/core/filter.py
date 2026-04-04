"""
Filter: Scores token importance via attention, writes high-signal embeddings to store.

Uses learned query vectors that attend over input tokens.
Attention weights = importance scores. High-scoring embeddings get stored.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class Filter(nn.Module):
    """
    Attention-based importance filter.
    
    Learned queries attend over input embeddings to produce importance scores.
    Acts as the write gate for the vector store.
    """

    def __init__(self, embed_dim: int, num_queries: int = 4, threshold: float = 0.3):
        super().__init__()
        self.embed_dim = embed_dim
        self.threshold = threshold

        # Learned importance queries - "what's worth remembering?"
        self.queries = nn.Parameter(torch.randn(num_queries, embed_dim) * 0.02)

        # Project input to keys
        self.key_proj = nn.Linear(embed_dim, embed_dim, bias=False)

        # Compress multiple query scores into single importance score per token
        self.score_head = nn.Linear(num_queries, 1, bias=False)

    def forward(self, embeddings: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Score token importance.
        
        Args:
            embeddings: (batch, seq_len, embed_dim)
            
        Returns:
            scores: (batch, seq_len) importance scores in [0, 1]
            embeddings: pass-through for convenience
        """
        B, T, D = embeddings.shape

        keys = self.key_proj(embeddings)  # (B, T, D)
        queries = self.queries.unsqueeze(0).expand(B, -1, -1)  # (B, Q, D)

        # Attention: queries attend over tokens
        attn = torch.bmm(queries, keys.transpose(1, 2)) / math.sqrt(D)  # (B, Q, T)
        attn = F.softmax(attn, dim=-1)  # (B, Q, T)

        # Compress Q attention scores per token into single importance score
        scores = attn.permute(0, 2, 1)  # (B, T, Q)
        scores = self.score_head(scores).squeeze(-1)  # (B, T)
        scores = torch.sigmoid(scores)

        return scores, embeddings

    def get_important(
        self, scores: torch.Tensor, embeddings: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Select embeddings above importance threshold.
        Uses straight-through estimator for gradient flow.
        
        Returns:
            selected: (total_selected, embed_dim)
            selected_scores: (total_selected,)
        """
        # Soft mask for gradient flow, hard mask for selection
        mask = (scores > self.threshold).float()
        # Straight-through estimator: forward uses hard mask, backward uses soft scores
        gated = mask - scores.detach() + scores

        # Flatten and select
        flat_mask = mask.reshape(-1).bool()
        flat_emb = embeddings.reshape(-1, self.embed_dim)
        flat_scores = gated.reshape(-1)

        selected = flat_emb[flat_mask]
        selected_scores = flat_scores[flat_mask]

        return selected, selected_scores
