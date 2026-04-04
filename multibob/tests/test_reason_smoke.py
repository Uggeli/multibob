"""Smoke tests for MultiBob Phase 2: REASON components.

Run from repo root:
    cd multibob && python -m pytest tests/test_reason_smoke.py -v
    # or:
    cd multibob && python tests/test_reason_smoke.py
"""

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, ".")

import torch
import numpy as np


def test_tokens():
    """Special tokens are added with correct IDs."""
    from transformers import GPT2Tokenizer
    from reason.tokens import setup_tokenizer, SPECIAL_TOKENS

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2-medium")
    original_size = len(tokenizer)

    token_ids = setup_tokenizer(tokenizer)

    assert len(tokenizer) == original_size + len(SPECIAL_TOKENS)
    assert token_ids["<facts>"] == 50257
    assert token_ids["</facts>"] == 50258
    assert token_ids["<reason>"] == 50259
    assert token_ids["</reason>"] == 50260
    assert token_ids["<query>"] == 50261
    assert token_ids["</query>"] == 50262
    assert tokenizer.pad_token == tokenizer.eos_token

    # Round-trip: encode then decode special tokens
    text = "<facts>\n- hello\n</facts>\n<reason>\n<query>test query</query>\n</reason>"
    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)
    assert "<facts>" in decoded
    assert "</facts>" in decoded
    assert "<query>" in decoded
    assert "</query>" in decoded

    print("  PASS test_tokens")


def test_schema():
    """Schema validation accepts good examples and rejects bad ones."""
    from reason.schema import ReasonExample

    # Valid example
    data = {
        "id": "test_001",
        "domain": "science",
        "level": 1,
        "facts": [
            {"content": "Water boils at 100C."},
            {"content": "Ice melts at 0C."},
            {"content": "Steam is water vapor."},
        ],
        "question": "At what temperature does water boil?",
        "steps": [{
            "known": "nothing",
            "unknown": "Boiling point of water.",
            "query": "water boiling temperature",
            "retrieved_fact_index": 0,
            "retrieved_text": "Water boils at 100C.",
            "confidence": "sufficient — the fact directly answers the question.",
        }],
        "answer": "Water boils at 100C.",
        "is_unanswerable": False,
    }
    ex = ReasonExample.model_validate(data)
    assert ex.id == "test_001"
    assert len(ex.facts) == 3

    # Invalid: query too long
    bad = data.copy()
    bad["steps"] = [{
        "known": "nothing",
        "unknown": "test",
        "query": "this query has way too many words in it",
        "retrieved_fact_index": 0,
        "retrieved_text": "Water boils at 100C.",
        "confidence": "sufficient — test.",
    }]
    try:
        ReasonExample.model_validate(bad)
        assert False, "Should have raised"
    except Exception:
        pass

    # Invalid: retrieved_text mismatch
    bad2 = data.copy()
    bad2["steps"] = [{
        "known": "nothing",
        "unknown": "test",
        "query": "water boiling",
        "retrieved_fact_index": 0,
        "retrieved_text": "WRONG TEXT",
        "confidence": "sufficient — test.",
    }]
    try:
        ReasonExample.model_validate(bad2)
        assert False, "Should have raised"
    except Exception:
        pass

    print("  PASS test_schema")


def test_schema_from_seed_file():
    """All seed examples validate against the schema."""
    from reason.schema import ReasonExample

    seed_path = Path(__file__).parent.parent / "data" / "seed_examples.jsonl"
    count = 0
    with open(seed_path) as f:
        for line in f:
            line = line.strip()
            if line:
                ex = ReasonExample.model_validate_json(line)
                assert ex.level == 1
                assert len(ex.steps) == 1
                count += 1

    assert count == 10, f"Expected 10 seed examples, got {count}"
    print("  PASS test_schema_from_seed_file")


def test_embedder():
    """FactEmbedder produces correct shapes and meaningful similarity."""
    from transformers import GPT2LMHeadModel, GPT2Tokenizer
    from reason.embedder import FactEmbedder

    model = GPT2LMHeadModel.from_pretrained("gpt2-medium")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2-medium")
    embedder = FactEmbedder(model, tokenizer)

    texts = [
        "The Eiffel Tower is in Paris.",
        "Paris is the capital of France.",
        "Quantum computing uses qubits.",
    ]
    embs = embedder.embed_texts(texts)

    assert embs.shape == (3, 1024), f"Expected (3, 1024), got {embs.shape}"

    # Paris-related facts should be more similar than unrelated
    def cosine(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    sim_related = cosine(embs[0], embs[1])
    sim_unrelated = cosine(embs[0], embs[2])
    assert sim_related > sim_unrelated, (
        f"Related sim {sim_related:.3f} should be > unrelated {sim_unrelated:.3f}"
    )

    print(f"  PASS test_embedder (related={sim_related:.3f}, unrelated={sim_unrelated:.3f})")


def test_dataset():
    """Dataset loads seed examples, tokenizes them, and produces correct loss masks."""
    from transformers import GPT2Tokenizer
    from reason.dataset import ReasonDataset

    seed_path = Path(__file__).parent.parent / "data" / "seed_examples.jsonl"
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2-medium")

    ds = ReasonDataset(seed_path, tokenizer, max_length=512)
    assert len(ds) == 10

    item = ds[0]
    assert "input_ids" in item
    assert "labels" in item
    assert "attention_mask" in item
    assert "fact_texts" in item

    input_ids = item["input_ids"]
    labels = item["labels"]

    assert input_ids.shape == labels.shape
    assert input_ids.dtype == torch.long

    # Some positions should be masked (-100)
    masked = (labels == -100).sum().item()
    unmasked = (labels != -100).sum().item()
    assert masked > 0, "Expected some masked positions (facts block + retrieved lines)"
    assert unmasked > 0, "Expected some unmasked positions (model-generated tokens)"

    # fact_texts should match the example
    assert len(item["fact_texts"]) == 3  # seed_001 has 3 facts

    print(f"  PASS test_dataset (seq_len={input_ids.shape[0]}, masked={masked}, unmasked={unmasked})")


def test_model():
    """Model creates correctly, forward pass works, gradients flow to LoRA only."""
    from reason.model import create_reason_model, get_base_model

    model, tokenizer, token_ids = create_reason_model(
        model_name="gpt2-medium", lora_r=4  # small rank for speed
    )

    # Check trainable params exist
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    assert trainable > 0, "No trainable parameters"
    assert trainable < total, "All parameters are trainable (LoRA should freeze base)"
    print(f"  Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    # Forward pass
    text = "<facts>\n- Test fact.\n</facts>\n<reason>\nQuestion: Test?\nKnown: nothing\n"
    encoding = tokenizer(text, return_tensors="pt")
    labels = encoding["input_ids"].clone()

    outputs = model(**encoding, labels=labels)
    assert outputs.loss is not None
    assert outputs.loss.item() > 0

    # Backward pass
    outputs.loss.backward()

    # Check gradients: LoRA params should have gradients
    lora_grads = 0
    special_emb_grads = 0
    for name, param in model.named_parameters():
        if param.grad is not None:
            if "lora_" in name:
                lora_grads += 1
            elif "special_token_embeddings" in name:
                special_emb_grads += 1

    assert lora_grads > 0, "No LoRA parameters received gradients"
    assert special_emb_grads > 0, "Special token embeddings did not receive gradients"

    # Base wte should remain frozen
    base_model = get_base_model(model)
    assert not base_model.transformer.wte.weight.requires_grad, "Base wte should be frozen"

    print(f"  PASS test_model (lora_grads={lora_grads}, special_emb_grads={special_emb_grads})")


def test_checkpoint_roundtrip():
    """Save and load checkpoint preserves weights."""
    from reason.model import create_reason_model, save_checkpoint, load_checkpoint, get_base_model

    model1, tokenizer, token_ids = create_reason_model(model_name="gpt2-medium", lora_r=4)

    # Modify a LoRA weight and special embeddings so we can verify they're saved
    for name, param in model1.named_parameters():
        if "lora_A" in name:
            param.data.fill_(0.42)
            break
    model1.special_token_embeddings.weight.data.fill_(0.99)

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as f:
        path = f.name

    save_checkpoint(model1, tokenizer, path)

    # Create a fresh model and load
    model2, _, _ = create_reason_model(model_name="gpt2-medium", lora_r=4)
    load_checkpoint(model2, path)

    # Verify the LoRA weight matches
    for name, param in model2.named_parameters():
        if "lora_A" in name:
            assert torch.allclose(param.data, torch.full_like(param.data, 0.42)), (
                "Checkpoint load did not restore LoRA weights"
            )
            break

    # Verify special embeddings match
    assert torch.allclose(
        model2.special_token_embeddings.weight.data,
        torch.full_like(model2.special_token_embeddings.weight.data, 0.99),
    ), "Checkpoint load did not restore special token embeddings"

    Path(path).unlink()
    print("  PASS test_checkpoint_roundtrip")


def test_position_interpolation():
    """Position interpolation extends wpe to 4096 with correct values."""
    from reason.model import create_reason_model, get_base_model
    from transformers import GPT2LMHeadModel

    model, tokenizer, token_ids = create_reason_model(
        model_name="gpt2-medium", lora_r=4, max_context_length=4096
    )
    base = get_base_model(model)

    # Check shape
    assert base.transformer.wpe.weight.shape == (4096, 1024), "wpe should be (4096, 1024)"
    assert base.config.n_positions == 4096
    assert base.transformer.wpe.weight.requires_grad, "Extended wpe should be trainable"

    # Check interpolation: endpoints should match original
    orig = GPT2LMHeadModel.from_pretrained("gpt2-medium")
    orig_wpe = orig.transformer.wpe.weight.data
    pi_wpe = base.transformer.wpe.weight.data.cpu()

    assert torch.allclose(pi_wpe[0], orig_wpe[0], atol=1e-6), "Position 0 should match"
    assert torch.allclose(pi_wpe[4095], orig_wpe[1023], atol=1e-6), "Position 4095 should match last"

    # Forward pass at 2048 tokens should work
    model.to("cuda") if torch.cuda.is_available() else None
    device = next(model.parameters()).device
    ids = torch.randint(0, 50257, (1, 2048)).to(device)
    with torch.no_grad():
        out = model(input_ids=ids)
    assert out.logits.shape[1] == 2048

    print("  PASS test_position_interpolation")


def test_context_bob():
    """Context Bob compresses embeddings and gradients flow."""
    from reason.context_bob import ContextBob

    bob = ContextBob(embed_dim=1024, num_compress_tokens=64, num_importance_queries=8)

    # Forward pass
    x = torch.randn(1, 512, 1024)
    compressed, scores = bob(x)

    assert compressed.shape == (1, 64, 1024), f"Expected (1, 64, 1024), got {compressed.shape}"
    assert scores.shape == (1, 512), f"Expected (1, 512), got {scores.shape}"
    assert (scores >= 0).all() and (scores <= 1).all(), "Scores should be in [0, 1]"

    # Gradient flow
    compressed.sum().backward()
    assert bob.importance_queries.grad is not None, "importance_queries should have gradient"
    assert bob.compress_queries.grad is not None, "compress_queries should have gradient"
    assert bob.importance_queries.grad.abs().sum() > 0, "Gradient should be non-zero"

    # Different input lengths produce same output shape
    for T in [128, 1024, 2048]:
        c, s = bob(torch.randn(1, T, 1024))
        assert c.shape == (1, 64, 1024), f"T={T}: expected (1, 64, 1024), got {c.shape}"

    print("  PASS test_context_bob")


def test_attn_res():
    """Attention Residuals: forward pass works, gradients flow to pseudo-queries."""
    from reason.attn_res import AttnRes

    attn_res = AttnRes(embed_dim=1024, num_layers=24)

    # Verify zero initialization
    assert (attn_res.queries == 0).all(), "Queries should be zero-initialized"

    # Build a fake layer bank (embedding + a few block outputs)
    bank = [torch.randn(1, 32, 1024, requires_grad=True) for _ in range(5)]

    # Forward for layer 4 (should attend over 5 bank entries)
    h = attn_res(bank, layer_idx=4)
    assert h.shape == (1, 32, 1024), f"Expected (1, 32, 1024), got {h.shape}"

    # At zero-init, all weights should be uniform (1/5 each)
    V = torch.stack(bank, dim=0)
    expected = V.mean(dim=0)  # Uniform weighting = mean
    assert torch.allclose(h, expected, atol=1e-5), (
        "Zero-init queries should produce uniform (mean) weighting"
    )

    # Gradient flow
    h.sum().backward()
    assert attn_res.queries.grad is not None, "Pseudo-queries should receive gradients"
    # Layer 4 query should have grad, others should be zero
    assert attn_res.queries.grad[4].abs().sum() > 0, "Active layer query should have non-zero grad"
    assert attn_res.queries.grad[0].abs().sum() == 0, "Unused layer query should have zero grad"

    print("  PASS test_attn_res")


def test_attn_res_model_integration():
    """AttnRes hooks work end-to-end with the model."""
    from reason.model import create_reason_model

    model, tokenizer, token_ids = create_reason_model(
        model_name="gpt2-medium", lora_r=4, enable_attn_res=True,
    )

    assert hasattr(model, "attn_res"), "Model should have attn_res attribute"
    assert model.attn_res.num_layers == 24, "GPT-2 Medium has 24 layers"

    # Forward pass
    text = "<facts>\n- Test.\n</facts>\n<reason>\nKnown: nothing\n"
    encoding = tokenizer(text, return_tensors="pt")
    labels = encoding["input_ids"].clone()

    outputs = model(**encoding, labels=labels)
    assert outputs.loss is not None

    # Backward — verify AttnRes queries get gradients
    outputs.loss.backward()
    grad = model.attn_res.queries.grad
    assert grad is not None, "AttnRes queries should receive gradients"
    assert grad.abs().sum() > 0, "At least some queries should have non-zero gradients"

    # Count how many layers got gradient signal
    layers_with_grad = (grad.abs().sum(dim=1) > 0).sum().item()
    assert layers_with_grad > 0, "At least one layer should have gradient"

    print(f"  PASS test_attn_res_model_integration (layers_with_grad={layers_with_grad}/24)")


def test_context_bob_training():
    """Context Bob integrates into training forward pass."""
    from reason.model import create_reason_model
    from reason.train import forward_with_context_bob

    model, tokenizer, token_ids = create_reason_model(
        model_name="gpt2-medium", lora_r=4,
        max_context_length=4096,
        enable_context_bob=True,
        num_compress_tokens=64,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    # Long sequence triggers compression
    ids = torch.randint(0, 50257, (1, 1024)).to(device)
    labels = ids.clone()
    mask = torch.ones_like(ids)

    out = forward_with_context_bob(model, model.context_bob, ids, labels, mask, compress_threshold=512)
    assert out.loss is not None
    assert out.loss.item() > 0

    # Gradient flows to Context Bob
    out.loss.backward()
    has_grad = model.context_bob.importance_queries.grad is not None
    assert has_grad, "Context Bob should receive gradients through training"

    print("  PASS test_context_bob_training")


if __name__ == "__main__":
    print("MultiBob Phase 2: REASON smoke tests")
    print("=" * 50)

    tests = [
        test_tokens,
        test_schema,
        test_schema_from_seed_file,
        test_embedder,
        test_dataset,
        test_model,
        test_checkpoint_roundtrip,
        test_position_interpolation,
        test_context_bob,
        test_context_bob_training,
        test_attn_res,
        test_attn_res_model_integration,
    ]

    passed = 0
    failed = 0
    for test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"  FAIL {test_fn.__name__}: {e}")
            failed += 1

    print("=" * 50)
    print(f"Results: {passed} passed, {failed} failed")
    sys.exit(0 if failed == 0 else 1)
