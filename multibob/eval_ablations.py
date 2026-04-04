"""
Ablation study: What's actually driving the improvement?

Tests:
1. Baseline: bare GPT-2, no pipeline
2. Full pipeline: real context in store
3. Empty store: pipeline runs but store is empty (tests if learned slots = soft prompt)
4. Random store: store filled with random vectors (tests if retrieval content matters)
5. Wrong store: store filled with unrelated text (tests if relevance matters)
6. Context token variance: do context tokens change per-input or are they fixed?
"""

import torch
import numpy as np
import json
import argparse
from pathlib import Path
from core import MultiBobPipeline


def load_text(path):
    return Path(path).read_text(encoding="utf-8")


def chunk_text(text, tokenizer, chunk_size=128, max_chunks=1000):
    tokens = tokenizer.encode(text)
    chunks = []
    for i in range(0, len(tokens), chunk_size):
        chunk = tokens[i : i + chunk_size]
        if len(chunk) == chunk_size:
            chunks.append(chunk)
        if len(chunks) >= max_chunks:
            break
    return chunks


def eval_loss(pipeline, chunks, device):
    """Evaluate pipeline loss with accumulated context."""
    pipeline.eval()
    pipeline.reset_store()
    total_loss = 0.0
    count = 0

    with torch.no_grad():
        for chunk in chunks:
            ids = torch.tensor([chunk], device=device)
            labels = ids.clone()
            out = pipeline(ids, labels=labels)
            total_loss += out["loss"].item()
            count += 1
            pipeline.process_context(ids)

    return total_loss / max(count, 1)


def eval_baseline(pipeline, chunks, device):
    """Bare GPT-2 loss."""
    pipeline.eval()
    total_loss = 0.0
    count = 0

    with torch.no_grad():
        for chunk in chunks:
            ids = torch.tensor([chunk], device=device)
            labels = ids.clone()
            out = pipeline.reasoner(input_ids=ids, labels=labels)
            total_loss += out["loss"].item()
            count += 1

    return total_loss / max(count, 1)


def eval_empty_store(pipeline, chunks, device):
    """Pipeline runs but store stays empty. Tests learned soft prompt effect."""
    pipeline.eval()
    pipeline.reset_store()
    total_loss = 0.0
    count = 0

    with torch.no_grad():
        for chunk in chunks:
            ids = torch.tensor([chunk], device=device)
            labels = ids.clone()
            # Forward WITHOUT ingesting context — store stays empty
            out = pipeline(ids, labels=labels)
            total_loss += out["loss"].item()
            count += 1

    return total_loss / max(count, 1)


def eval_random_store(pipeline, chunks, device, num_random=500):
    """Store filled with random vectors. Tests if retrieval content matters."""
    pipeline.eval()
    pipeline.reset_store()

    # Fill with random embeddings
    random_vecs = np.random.randn(num_random, pipeline.store.dim).astype(np.float32)
    pipeline.store.write(random_vecs)

    total_loss = 0.0
    count = 0

    with torch.no_grad():
        for chunk in chunks:
            ids = torch.tensor([chunk], device=device)
            labels = ids.clone()
            out = pipeline(ids, labels=labels)
            total_loss += out["loss"].item()
            count += 1

    return total_loss / max(count, 1)


def eval_wrong_context(pipeline, eval_chunks, wrong_chunks, device):
    """Store filled with unrelated text. Tests if relevance matters."""
    pipeline.eval()
    pipeline.reset_store()

    # Ingest wrong context
    with torch.no_grad():
        for chunk in wrong_chunks:
            ids = torch.tensor([chunk], device=device)
            pipeline.process_context(ids)

    total_loss = 0.0
    count = 0

    with torch.no_grad():
        for chunk in eval_chunks:
            ids = torch.tensor([chunk], device=device)
            labels = ids.clone()
            out = pipeline(ids, labels=labels)
            total_loss += out["loss"].item()
            count += 1

    return total_loss / max(count, 1)


def measure_context_token_variance(pipeline, chunks, device, num_samples=20):
    """Do context tokens change per-input or are they a fixed learned prefix?"""
    pipeline.eval()
    pipeline.reset_store()

    # Build up some store
    with torch.no_grad():
        for chunk in chunks[:30]:
            ids = torch.tensor([chunk], device=device)
            pipeline.process_context(ids)

    # Collect context tokens for different inputs
    all_ctx = []
    with torch.no_grad():
        for chunk in chunks[30 : 30 + num_samples]:
            ids = torch.tensor([chunk], device=device)
            query_emb = pipeline.reasoner.get_contextual_embeddings(ids)
            ctx = pipeline.retriever(query_emb, pipeline.store, filter_module=pipeline.filter)
            all_ctx.append(ctx.cpu())

    stacked = torch.stack(all_ctx)  # (num_samples, 1, num_ctx_tokens, dim)
    stacked = stacked.squeeze(1)  # (num_samples, num_ctx_tokens, dim)

    # Per-slot variance across inputs
    per_slot_var = stacked.var(dim=0).mean(dim=-1)  # (num_ctx_tokens,)

    # Overall: how different are context tokens between inputs?
    # Compare each pair
    flat = stacked.reshape(len(all_ctx), -1)  # (num_samples, num_ctx_tokens * dim)
    norms = flat.norm(dim=-1, keepdim=True)
    normed = flat / norms.clamp(min=1e-8)
    sim_matrix = normed @ normed.T
    mask = ~torch.eye(len(all_ctx), dtype=torch.bool)
    pairwise_sims = sim_matrix[mask]

    return {
        "per_slot_variance": per_slot_var.tolist(),
        "mean_slot_variance": float(per_slot_var.mean()),
        "mean_pairwise_sim": float(pairwise_sims.mean()),
        "std_pairwise_sim": float(pairwise_sims.std()),
        "min_pairwise_sim": float(pairwise_sims.min()),
        "max_pairwise_sim": float(pairwise_sims.max()),
        "interpretation": "high sim = fixed prefix, low sim = input-dependent context",
    }


def main():
    parser = argparse.ArgumentParser(description="MultiBob ablation study")
    parser.add_argument("text_path", help="Input text file")
    parser.add_argument("--weights", required=True, help="Trained weights (.pt)")
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--max-chunks", type=int, default=1000)
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    pipeline = MultiBobPipeline(model_name=args.model).to(device)
    state = torch.load(args.weights, map_location=device, weights_only=True)
    pipeline.filter.load_state_dict(state["filter"])
    pipeline.retriever.load_state_dict(state["retriever"])
    print(f"Loaded weights from {args.weights}")

    text = load_text(args.text_path)
    chunks = chunk_text(text, pipeline.reasoner.tokenizer, args.chunk_size, args.max_chunks)

    split = int(len(chunks) * 0.8)
    train_chunks = chunks[:split]
    eval_chunks = chunks[split:]
    print(f"Eval chunks: {len(eval_chunks)}\n")

    # Use first 50 eval chunks for speed (still meaningful)
    eval_subset = eval_chunks[:50]

    # 1. Baseline
    print("1. Baseline (bare GPT-2)...")
    baseline = eval_baseline(pipeline, eval_subset, device)
    print(f"   Loss: {baseline:.4f}\n")

    # 2. Full pipeline
    print("2. Full pipeline (real context)...")
    full = eval_loss(pipeline, eval_subset, device)
    print(f"   Loss: {full:.4f}  Delta: {full - baseline:+.4f}\n")

    # 3. Empty store
    print("3. Empty store (learned soft prompt only)...")
    empty = eval_empty_store(pipeline, eval_subset, device)
    print(f"   Loss: {empty:.4f}  Delta: {empty - baseline:+.4f}\n")

    # 4. Random store
    print("4. Random vectors in store...")
    rand = eval_random_store(pipeline, eval_subset, device)
    print(f"   Loss: {rand:.4f}  Delta: {rand - baseline:+.4f}\n")

    # 5. Wrong context (use training chunks as "wrong" context for eval)
    print("5. Wrong context (unrelated text in store)...")
    # Use chunks from the opposite end of the novel
    wrong_chunks = train_chunks[:50]
    wrong = eval_wrong_context(pipeline, eval_subset, wrong_chunks, device)
    print(f"   Loss: {wrong:.4f}  Delta: {wrong - baseline:+.4f}\n")

    # 6. Context token variance
    print("6. Context token variance...")
    variance = measure_context_token_variance(pipeline, eval_chunks, device)
    print(f"   Mean pairwise similarity: {variance['mean_pairwise_sim']:.4f}")
    print(f"   (1.0 = fixed prefix, 0.0 = fully input-dependent)")
    print(f"   Mean slot variance: {variance['mean_slot_variance']:.6f}\n")

    # Summary
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'Condition':<30} {'Loss':>8} {'Delta':>8} {'vs Full':>8}")
    print("-" * 60)
    print(f"{'Baseline (no pipeline)':<30} {baseline:>8.4f} {'---':>8} {'---':>8}")
    print(f"{'Full pipeline':<30} {full:>8.4f} {full-baseline:>+8.4f} {'---':>8}")
    print(f"{'Empty store (soft prompt)':<30} {empty:>8.4f} {empty-baseline:>+8.4f} {empty-full:>+8.4f}")
    print(f"{'Random store':<30} {rand:>8.4f} {rand-baseline:>+8.4f} {rand-full:>+8.4f}")
    print(f"{'Wrong context':<30} {wrong:>8.4f} {wrong-baseline:>+8.4f} {wrong-full:>+8.4f}")
    print()
    print(f"Context token pairwise similarity: {variance['mean_pairwise_sim']:.4f}")

    if full < empty and full < rand:
        retrieval_contribution = empty - full
        prompt_contribution = baseline - empty
        print(f"\nRetrieval contribution: {retrieval_contribution:.4f}")
        print(f"Soft prompt contribution: {prompt_contribution:.4f}")

    results = {
        "baseline": baseline,
        "full_pipeline": full,
        "empty_store": empty,
        "random_store": rand,
        "wrong_context": wrong,
        "context_token_variance": variance,
    }

    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=2))
        print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
