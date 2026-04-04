"""
Retriever/Builder: Queries the store, compresses into context tokens.

Single FAISS retrieval, cross-attention from input to retrieved memories.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class RetrieverBuilder(nn.Module):
    """
    Retrieves from vector store and compresses into context tokens.

    Input embeddings query over retrieved memories via cross-attention.
    No learned slots, no residual — context tokens must come from
    retrieved content, modulated by the current input.
    """

    def __init__(
        self,
        embed_dim: int,
        reasoner_dim: int,
        num_context_tokens: int = 16,
        top_k: int = 32,
        **kwargs,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.reasoner_dim = reasoner_dim
        self.num_context_tokens = num_context_tokens
        self.top_k = top_k

        # Cross-attention: input queries attend over retrieved memories
        self.attn_q = nn.Linear(embed_dim, embed_dim, bias=False)
        self.attn_k = nn.Linear(embed_dim, embed_dim, bias=False)
        self.attn_v = nn.Linear(embed_dim, embed_dim, bias=False)

        # Learned compression queries: attend over the cross-attention output
        # to produce fixed-size context (input-dependent because the values are)
        self.compress_queries = nn.Parameter(
            torch.randn(num_context_tokens, embed_dim) * 0.02
        )
        self.compress_k = nn.Linear(embed_dim, embed_dim, bias=False)

        # Project to reasoner space
        self.output_proj = nn.Linear(embed_dim, reasoner_dim)

    def build_context(
        self,
        query_embeddings: torch.Tensor,
        retrieved: torch.Tensor,
        filter_scores: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Cross-attend from input to retrieved memories, compress to context tokens.

        Args:
            query_embeddings: (batch, seq_len, embed_dim) current input
            retrieved: (batch, k, embed_dim) from store
            filter_scores: (batch, k) pre-softmax attention bias

        Returns:
            context_tokens: (batch, num_context_tokens, reasoner_dim)
        """
        B = retrieved.shape[0]

        if retrieved.shape[1] == 0:
            return torch.zeros(
                B, self.num_context_tokens, self.reasoner_dim,
                device=query_embeddings.device,
            )

        # Cross-attention: input queries over retrieved keys/values
        q = self.attn_q(query_embeddings)  # (B, T, D)
        k = self.attn_k(retrieved)          # (B, K, D)
        v = self.attn_v(retrieved)          # (B, K, D)

        attn = torch.bmm(q, k.transpose(1, 2)) / (self.embed_dim ** 0.5)  # (B, T, K)

        if filter_scores is not None:
            attn = attn * filter_scores.unsqueeze(1)  # (B, T, K) * (B, 1, K)

        attn = F.softmax(attn, dim=-1)

        # Each input position gets a weighted sum of retrieved values
        attended = torch.bmm(attn, v)  # (B, T, D)

        # Compress T positions to num_context_tokens via learned queries
        # These queries are fixed but the values they attend over are input-dependent
        cq = self.compress_queries.unsqueeze(0).expand(B, -1, -1)  # (B, N, D)
        ck = self.compress_k(attended)  # (B, T, D)

        c_attn = torch.bmm(cq, ck.transpose(1, 2)) / (self.embed_dim ** 0.5)  # (B, N, T)
        c_attn = F.softmax(c_attn, dim=-1)
        compressed = torch.bmm(c_attn, attended)  # (B, N, D)

        return self.output_proj(compressed)  # (B, N, reasoner_dim)

    def forward(
        self,
        query_embeddings: torch.Tensor,
        store,
        filter_module=None,
    ) -> torch.Tensor:
        """
        Single retrieval pass, input-dependent cross-attention.

        Args:
            query_embeddings: (batch, seq_len, embed_dim)
            store: VectorStore instance
            filter_module: Filter instance (scores retrieved vectors for attention bias)

        Returns:
            context_tokens: (batch, num_context_tokens, reasoner_dim)
        """
        B, T, D = query_embeddings.shape

        # Pool for FAISS query
        query = query_embeddings.mean(dim=1)  # (B, D)

        # Single FAISS retrieval
        q_np = query.detach().cpu().numpy()
        sims, indices, retrieved_np = store.query(q_np, k=self.top_k)
        retrieved = torch.from_numpy(retrieved_np).to(query.device)  # (B, K, D)

        # Score retrieved embeddings with filter
        filter_scores = None
        if filter_module is not None and retrieved.shape[1] > 0:
            filter_scores, _ = filter_module(retrieved)  # (B, K)

        return self.build_context(query_embeddings, retrieved, filter_scores=filter_scores)
