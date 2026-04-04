"""Attention Residuals — learned softmax attention over depth.

Replaces fixed cumulative residual connections (h = h + f(h)) with learned,
input-dependent depth-wise attention. Each layer selectively composes its
input from all previous layer outputs via a single learned pseudo-query vector.

Based on: "Attention Residuals" (Kimi Team, 2025)
https://github.com/MoonshotAI/Attention-Residuals

Key design choices (validated by ablation):
- One learned d-dim pseudo-query per layer (no multi-head, no Q/K/V projections)
- RMSNorm on keys (prevents magnitude domination across layers)
- softmax over depth (competitive normalization > sigmoid)
- Zero-init queries → uniform weights at start = standard residual behavior

Retrofit note: when applied to a pretrained model (vs training from scratch),
a learnable per-layer gain compensates for the magnitude difference between
cumulative residual (sum, magnitude ~L) and AttnRes (weighted average, magnitude ~1).
"""

from __future__ import annotations

from functools import partial

import torch
import torch.nn as nn


class AttnRes(nn.Module):
    """Full Attention Residuals for GPT-2 scale models.

    For each layer l, computes:
        h_l = Σ_{i=0}^{l-1} α_{i→l} · v_i
    where:
        α_{i→l} = softmax_i(w_l^T · RMSNorm(v_i))
        w_l is a learned pseudo-query vector (one per layer)
        v_0 = embedding, v_i = f_i(h_i) = output of block i

    Args:
        embed_dim: model hidden dimension (1024 for GPT-2 Medium)
        num_layers: number of transformer blocks (24 for GPT-2 Medium)
    """

    def __init__(self, embed_dim: int = 1024, num_layers: int = 24, retrofit: bool = False):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_layers = num_layers
        self.retrofit = retrofit

        # One pseudo-query per layer, zero-initialized.
        # Zero init → uniform softmax → equal weighting = standard residual.
        self.queries = nn.Parameter(torch.zeros(num_layers, embed_dim))

        if retrofit:
            # Learnable per-layer blend: mixes AttnRes output with the most
            # recent layer output (= what standard residual would pass forward).
            # sigmoid(-5) ≈ 0.007 → starts as nearly pure standard residual.
            # The model learns to increase blend where depth attention helps.
            self.blend = nn.Parameter(torch.full((num_layers,), -5.0))

    @staticmethod
    def rms_norm(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        """Non-parametric RMSNorm. Prevents layers with larger outputs
        from dominating the softmax attention weights."""
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)

    def forward(self, layer_bank: list[torch.Tensor], layer_idx: int) -> torch.Tensor:
        """Compose input for layer_idx via softmax attention over depth.

        Args:
            layer_bank: list of (B, T, D) tensors — previous layer outputs.
                        layer_bank[0] = embedding, layer_bank[i] = block i-1 output.
            layer_idx: which layer is about to receive this composed input.

        Returns:
            h: (B, T, D) — attended combination of all entries in layer_bank.
        """
        V = torch.stack(layer_bank, dim=0)          # (L, B, T, D)
        K = self.rms_norm(V)                         # (L, B, T, D)
        w = self.queries[layer_idx]                  # (D,)

        logits = torch.einsum("d, lbtd -> lbt", w, K)  # (L, B, T)
        weights = torch.softmax(logits, dim=0)          # (L, B, T)

        h = torch.einsum("lbt, lbtd -> btd", weights, V)  # (B, T, D)

        if self.retrofit:
            # Blend: (1-α) * standard + α * AttnRes
            # layer_bank[-1] is the most recent layer output = standard residual path
            alpha = torch.sigmoid(self.blend[layer_idx])
            h = (1 - alpha) * layer_bank[-1] + alpha * h

        return h


def attach_attn_res(model: nn.Module, attn_res: AttnRes) -> list:
    """Register forward hooks on each GPT-2 block to apply AttnRes.

    Pre-hook: replaces block input with AttnRes-composed hidden states.
    Post-hook: stores block output in the layer bank.

    The bank auto-clears at block 0's pre-hook, so no manual reset is needed.

    Args:
        model: PEFT-wrapped GPT-2 model (model.base_model.model is GPT2LMHeadModel).
        attn_res: AttnRes module.

    Returns:
        List of hook handles (for removal if needed).
    """
    base = model.base_model.model
    bank: list[torch.Tensor] = []

    def _pre_hook(module, args, layer_idx: int):
        hidden = args[0]
        if layer_idx == 0:
            bank.clear()
            bank.append(hidden)  # v_0 = embedding (post wte + wpe)
        new_hidden = attn_res(bank, layer_idx)
        return (new_hidden,) + args[1:]

    def _post_hook(module, args, output):
        # transformers may return a Tensor directly or a tuple
        hidden = output if isinstance(output, torch.Tensor) else output[0]
        bank.append(hidden)  # v_i = block i output
        return output

    hooks = []
    for i, block in enumerate(base.transformer.h):
        hooks.append(
            block.register_forward_pre_hook(partial(_pre_hook, layer_idx=i))
        )
        hooks.append(block.register_forward_hook(_post_hook))
    return hooks


def get_depth_weights(attn_res: AttnRes, layer_bank: list[torch.Tensor]) -> torch.Tensor:
    """Diagnostic: compute the full L×L attention weight matrix.

    Returns:
        weights: (num_layers, L_bank) where weights[l, i] = α_{i→l},
                 averaged over batch and sequence positions.
    """
    V = torch.stack(layer_bank, dim=0)   # (L, B, T, D)
    K = AttnRes.rms_norm(V)              # (L, B, T, D)
    L_bank = V.shape[0]

    all_weights = []
    with torch.no_grad():
        for l in range(attn_res.num_layers):
            if l >= L_bank:
                break
            w = attn_res.queries[l]
            logits = torch.einsum("d, lbtd -> lbt", w, K[:l + 1])
            weights = torch.softmax(logits, dim=0)  # (l+1, B, T)
            # Average over batch and sequence, pad to full width
            avg = weights.mean(dim=(1, 2))  # (l+1,)
            padded = torch.zeros(L_bank, device=avg.device)
            padded[: l + 1] = avg
            all_weights.append(padded)

    return torch.stack(all_weights)  # (num_layers, L_bank)
