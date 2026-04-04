"""
Reasoner: Frozen GPT-2 that consumes curated context as a soft token prefix.

The reasoner never changes. All learning happens in the filter and retriever.
Context tokens are prepended to the input embeddings before feeding into GPT-2.
"""

import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel, GPT2Tokenizer


class Reasoner(nn.Module):
    """
    Frozen GPT-2 with soft prefix injection.
    
    Context tokens from the retriever/builder are prepended to input embeddings,
    giving GPT-2 "memories" without modifying its weights.
    """

    def __init__(self, model_name: str = "gpt2"):
        super().__init__()
        self.model = GPT2LMHeadModel.from_pretrained(model_name)
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name)
        self.embed_dim = self.model.config.n_embd

        # Freeze everything
        for param in self.model.parameters():
            param.requires_grad = False

    @property
    def device(self):
        return next(self.model.parameters()).device

    def get_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Get token embeddings from GPT-2's embedding layer (for reasoner input)."""
        return self.model.transformer.wte(input_ids)

    def get_contextual_embeddings(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Get contextual embeddings from frozen GPT-2 (for store/retrieval)."""
        outputs = self.model.transformer(input_ids, output_hidden_states=True)
        mid = len(outputs.hidden_states) // 2
        return outputs.hidden_states[mid]

    def forward(
        self,
        input_ids: torch.Tensor,
        context_tokens: torch.Tensor | None = None,
        labels: torch.Tensor | None = None,
    ) -> dict:
        """
        Forward pass with optional context prefix.
        
        Args:
            input_ids: (batch, seq_len) token ids
            context_tokens: (batch, num_context, embed_dim) soft prefix from retriever
            labels: (batch, seq_len) for loss computation
            
        Returns:
            dict with 'loss', 'logits'
        """
        input_embeds = self.get_embeddings(input_ids)  # (B, T, D)

        if context_tokens is not None:
            # Prepend context tokens to input embeddings
            input_embeds = torch.cat([context_tokens, input_embeds], dim=1)  # (B, N+T, D)

            # Extend position ids
            B, total_len, _ = input_embeds.shape
            position_ids = torch.arange(total_len, device=input_embeds.device)
            position_ids = position_ids.unsqueeze(0).expand(B, -1)

            # Extend attention mask
            attention_mask = torch.ones(B, total_len, device=input_embeds.device)

            # Extend labels: -100 for context tokens (don't compute loss on them)
            if labels is not None:
                context_labels = torch.full(
                    (B, context_tokens.shape[1]),
                    -100,
                    device=labels.device,
                    dtype=labels.dtype,
                )
                labels = torch.cat([context_labels, labels], dim=1)

            outputs = self.model(
                inputs_embeds=input_embeds,
                position_ids=position_ids,
                attention_mask=attention_mask,
                labels=labels,
            )
        else:
            outputs = self.model(input_ids=input_ids, labels=labels)

        return {"loss": outputs.loss, "logits": outputs.logits}
