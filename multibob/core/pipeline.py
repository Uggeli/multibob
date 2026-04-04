"""
Pipeline: Wires store, filter, retriever, and reasoner into a single forward pass.

Store everything -> Retrieve with FAISS -> Filter-biased slot attention -> Reason

Training signal flows from reasoner loss through slot attention through filter scores.
Reasoner stays frozen.
"""

import torch
import torch.nn as nn
from .store import VectorStore
from .filter import Filter
from .retriever import RetrieverBuilder
from .reasoner import Reasoner


class MultiBobPipeline(nn.Module):
    """
    The full pipeline.

    1. Ingest: embed context tokens, store all in FAISS
    2. Retrieve: query store with current input
    3. Filter: score retrieved vectors (attention bias for slot attention)
    4. Compress: slot attention builds curated context tokens
    5. Reason: frozen GPT-2 sees context prefix + input
    """

    def __init__(
        self,
        model_name: str = "gpt2",
        num_context_tokens: int = 16,
        num_filter_queries: int = 4,
        filter_threshold: float = 0.3,
        retriever_top_k: int = 32,
        **kwargs,  # absorb old args for compat
    ):
        super().__init__()

        self.reasoner = Reasoner(model_name)
        embed_dim = self.reasoner.embed_dim

        self.filter = Filter(
            embed_dim=embed_dim,
            num_queries=num_filter_queries,
            threshold=filter_threshold,
        )

        self.retriever = RetrieverBuilder(
            embed_dim=embed_dim,
            reasoner_dim=embed_dim,
            num_context_tokens=num_context_tokens,
            top_k=retriever_top_k,
        )

        self.store = VectorStore(dim=embed_dim)

    def process_context(self, context_ids: torch.Tensor) -> None:
        """
        Embed context tokens and store all in FAISS.
        Filtering happens at retrieval time, not here.

        Args:
            context_ids: (batch, context_len) token ids to ingest
        """
        with torch.no_grad():
            embeddings = self.reasoner.get_contextual_embeddings(context_ids)

        B, T, D = embeddings.shape
        flat = embeddings.reshape(-1, D).detach().cpu().numpy()
        self.store.write(flat)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict:
        """
        Full pipeline forward.

        1. Embed input
        2. Retrieve from store, score with filter, compress via slot attention
        3. Reason with context prefix

        Returns:
            dict with 'loss', 'logits'
        """
        with torch.no_grad():
            query_embeddings = self.reasoner.get_contextual_embeddings(input_ids)

        # Retrieve + filter-biased compression
        context_tokens = self.retriever(
            query_embeddings, self.store, filter_module=self.filter
        )

        # Reason with curated context
        result = self.reasoner(input_ids, context_tokens=context_tokens, labels=labels)
        return result

    def ingest_and_predict(
        self,
        context_ids: torch.Tensor,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
    ) -> dict:
        """Convenience: process context, then predict."""
        self.process_context(context_ids)
        return self.forward(input_ids, labels=labels)

    def reset_store(self):
        """Clear the vector store. Call between unrelated sequences."""
        self.store.clear()

    def trainable_parameters(self):
        """Only filter and retriever parameters - reasoner is frozen."""
        yield from self.filter.parameters()
        yield from self.retriever.parameters()
