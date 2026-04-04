"""GPT-2 Medium + LoRA wrapper for REASON training."""

import torch
import torch.nn as nn
from transformers import GPT2LMHeadModel, GPT2Tokenizer
from peft import LoraConfig, get_peft_model

from reason.tokens import setup_tokenizer, setup_model_embeddings
from reason.context_bob import ContextBob
from reason.attn_res import AttnRes, attach_attn_res

NUM_SPECIAL_TOKENS = 6


class SpecialTokenEmbeddings(nn.Module):
    """Learnable embeddings for the 6 special tokens.

    Registered as a submodule so PEFT sees them as trainable.
    A forward hook on the base wte layer swaps in these embeddings
    for the new token rows, keeping the base embedding frozen.
    """

    def __init__(self, embed_dim: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(NUM_SPECIAL_TOKENS, embed_dim) * 0.02)


def extend_positions(model: GPT2LMHeadModel, target_length: int = 4096) -> None:
    """Extend position embeddings from 1024 to target_length via Position Interpolation.

    Maps each new position to a fractional index in the original embedding table
    and linearly interpolates between the two nearest original embeddings.
    """
    old_wpe = model.transformer.wpe.weight.data  # (1024, 1024)
    old_len = old_wpe.shape[0]
    embed_dim = old_wpe.shape[1]

    if target_length <= old_len:
        return

    # Fractional indices into original embedding table
    indices = torch.linspace(0, old_len - 1, target_length)  # (target_length,)
    low = indices.long().clamp(max=old_len - 2)
    high = (low + 1).clamp(max=old_len - 1)
    alpha = (indices - low.float()).unsqueeze(1)  # (target_length, 1)

    new_wpe_data = (1 - alpha) * old_wpe[low] + alpha * old_wpe[high]

    new_wpe = nn.Embedding(target_length, embed_dim)
    new_wpe.weight.data.copy_(new_wpe_data)
    model.transformer.wpe = new_wpe
    model.config.n_positions = target_length
    model.config.max_position_embeddings = target_length


def create_reason_model(
    model_name: str = "gpt2-medium",
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    max_context_length: int = 1024,
    enable_context_bob: bool = False,
    num_compress_tokens: int = 64,
    enable_attn_res: bool = False,
) -> tuple[nn.Module, GPT2Tokenizer, dict[str, int]]:
    """Create GPT-2 Medium with LoRA and special tokens.

    Returns (model, tokenizer, token_ids).

    Setup order matters:
    1. Load base model
    2. Extend positions if max_context_length > 1024
    3. Add special tokens + resize embeddings
    4. Apply LoRA
    5. Mark position embeddings trainable (if extended)
    6. Attach learnable special token embeddings
    7. Attach Context Bob (if enabled)
    8. Attach Attention Residuals (if enabled)
    """
    tokenizer = GPT2Tokenizer.from_pretrained(model_name)
    model = GPT2LMHeadModel.from_pretrained(model_name)

    # Step 2: Extend positions if needed
    if max_context_length > 1024:
        extend_positions(model, max_context_length)

    # Step 3: Add special tokens and resize
    token_ids = setup_tokenizer(tokenizer)
    setup_model_embeddings(model, tokenizer)

    # Step 4: Apply LoRA
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["c_attn", "c_proj"],
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)

    # Step 5: Mark position embeddings trainable if extended
    if max_context_length > 1024:
        model.base_model.model.transformer.wpe.weight.requires_grad_(True)

    # Step 6: Attach learnable special token embeddings
    _attach_special_embeddings(model)

    # Step 7: Attach Context Bob if enabled
    if enable_context_bob:
        embed_dim = model.base_model.model.config.n_embd
        model.context_bob = ContextBob(
            embed_dim=embed_dim,
            num_compress_tokens=num_compress_tokens,
        )

    # Step 8: Attach Attention Residuals if enabled
    #   retrofit=True adds a learnable per-layer gain to compensate for
    #   the sum→mean magnitude shift when applied to a pretrained model.
    if enable_attn_res:
        embed_dim = model.base_model.model.config.n_embd
        num_layers = model.base_model.model.config.n_layer
        model.attn_res = AttnRes(embed_dim=embed_dim, num_layers=num_layers, retrofit=True)
        model._attn_res_hooks = attach_attn_res(model, model.attn_res)

    return model, tokenizer, token_ids


def _attach_special_embeddings(model: nn.Module) -> None:
    """Add a SpecialTokenEmbeddings module and hook it into both input and output.

    GPT-2 ties wte and lm_head weights. Since wte is frozen by PEFT, the model
    can't learn to predict new tokens (the output logits for new token IDs use
    frozen random projections). We fix this with two hooks:

    1. wte hook: replaces input embeddings for special tokens with learnable ones
    2. lm_head hook: replaces output logits for special tokens using learnable embeddings
    """
    base_model = model.base_model.model
    embed_dim = base_model.config.n_embd

    special_emb = SpecialTokenEmbeddings(embed_dim)
    # Copy the initialized values from the resized embedding
    with torch.no_grad():
        special_emb.weight.copy_(base_model.transformer.wte.weight.data[-NUM_SPECIAL_TOKENS:])

    # Register as a submodule so it appears in parameters()
    model.special_token_embeddings = special_emb

    first_special_id = base_model.transformer.wte.weight.shape[0] - NUM_SPECIAL_TOKENS

    # Hook 1: Input embeddings — replace frozen rows with learnable ones
    def _inject_input(module, args, output):
        input_ids = args[0]
        for i in range(NUM_SPECIAL_TOKENS):
            mask = (input_ids == first_special_id + i)
            if mask.any():
                output[mask] = special_emb.weight[i]
        return output

    base_model.transformer.wte.register_forward_hook(_inject_input)

    # Hook 2: Output logits — recompute logits for special token IDs
    # using the learnable embeddings instead of frozen lm_head weights.
    # GPT-2 computes logits as: hidden_states @ wte.weight.T
    # We patch lm_head.forward to replace the 6 special token columns
    # with hidden_states @ special_emb.weight.T

    original_forward = base_model.lm_head.forward

    def _patched_lm_head(hidden_states):
        logits = original_forward(hidden_states)
        # Recompute logits for special token positions using learnable embeddings
        # logits[..., first_special_id:] = hidden_states @ special_emb.weight.T
        special_logits = torch.matmul(hidden_states, special_emb.weight.T)
        logits[..., first_special_id:first_special_id + NUM_SPECIAL_TOKENS] = special_logits
        return logits

    base_model.lm_head.forward = _patched_lm_head


def get_base_model(model: nn.Module) -> GPT2LMHeadModel:
    """Unwrap PEFT to get the base GPT2LMHeadModel (for fact embedding)."""
    return model.base_model.model


def save_checkpoint(model: nn.Module, tokenizer: GPT2Tokenizer, path: str) -> None:
    """Save LoRA adapter weights + special token embeddings + position embeddings."""
    base_model = model.base_model.model
    ckpt = {
        "lora_state_dict": {
            k: v for k, v in model.state_dict().items()
            if "lora_" in k
        },
        "special_embeddings": model.special_token_embeddings.weight.data.clone(),
        "max_context_length": base_model.config.n_positions,
    }
    # Save position embeddings if extended beyond default 1024
    if base_model.config.n_positions > 1024:
        ckpt["position_embeddings"] = base_model.transformer.wpe.weight.data.clone()
    # Save Context Bob if present
    if hasattr(model, "context_bob") and model.context_bob is not None:
        ckpt["context_bob_state_dict"] = model.context_bob.state_dict()
    # Save Attention Residuals if present
    if hasattr(model, "attn_res") and model.attn_res is not None:
        ckpt["attn_res_state_dict"] = model.attn_res.state_dict()
    torch.save(ckpt, path)


def load_checkpoint(model: nn.Module, path: str, map_location=None) -> None:
    """Load LoRA adapter weights + special token embeddings + position embeddings."""
    ckpt = torch.load(path, weights_only=True, map_location=map_location)

    # Load LoRA weights
    current = model.state_dict()
    lora_keys = {k: v for k, v in ckpt["lora_state_dict"].items() if k in current}
    current.update(lora_keys)
    model.load_state_dict(current)

    # Load special embeddings
    model.special_token_embeddings.weight.data.copy_(ckpt["special_embeddings"])

    # Load position embeddings if present
    if "position_embeddings" in ckpt:
        model.base_model.model.transformer.wpe.weight.data.copy_(ckpt["position_embeddings"])

    # Load Context Bob if present
    if "context_bob_state_dict" in ckpt and hasattr(model, "context_bob"):
        model.context_bob.load_state_dict(ckpt["context_bob_state_dict"])

    # Load Attention Residuals if present
    if "attn_res_state_dict" in ckpt and hasattr(model, "attn_res"):
        model.attn_res.load_state_dict(ckpt["attn_res_state_dict"])
