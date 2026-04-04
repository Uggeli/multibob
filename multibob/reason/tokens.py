"""Special token definitions and tokenizer/model setup for REASON training."""

from transformers import GPT2Tokenizer, GPT2LMHeadModel

SPECIAL_TOKENS = [
    "<facts>", "</facts>",
    "<reason>", "</reason>",
    "<query>", "</query>",
]


def setup_tokenizer(tokenizer: GPT2Tokenizer) -> dict[str, int]:
    """Add special tokens to the tokenizer and set pad token.

    Returns a mapping of token string -> token ID.
    """
    tokenizer.add_special_tokens({"additional_special_tokens": SPECIAL_TOKENS})
    tokenizer.pad_token = tokenizer.eos_token

    return {tok: tokenizer.convert_tokens_to_ids(tok) for tok in SPECIAL_TOKENS}


def setup_model_embeddings(model: GPT2LMHeadModel, tokenizer: GPT2Tokenizer) -> None:
    """Resize model embeddings to match tokenizer after adding special tokens."""
    model.resize_token_embeddings(len(tokenizer))
