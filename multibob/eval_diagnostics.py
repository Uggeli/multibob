"""
Diagnostic evaluation: measure filter, store, and retriever quality independently.

Runs the pipeline on eval chunks and collects per-component metrics
instead of just end-to-end loss.
"""

import torch
import numpy as np
import json
import argparse
from pathlib import Path
from core import MultiBobPipeline


def load_text(path: str) -> str:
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


def diagnose_filter(pipeline, chunks, device, num_chunks=50):
    """Measure what the filter is doing with importance scores."""
    pipeline.eval()
    all_scores = []
    pass_rates = []
    total_tokens = 0
    total_stored = 0

    with torch.no_grad():
        for chunk in chunks[:num_chunks]:
            ids = torch.tensor([chunk], device=device)
            embeddings = pipeline.reasoner.get_contextual_embeddings(ids)
            scores, embeddings = pipeline.filter(embeddings)

            scores_np = scores.cpu().numpy().flatten()
            all_scores.extend(scores_np)

            mask = scores_np > pipeline.filter.threshold
            pass_rates.append(mask.mean())
            total_tokens += len(scores_np)
            total_stored += mask.sum()

    all_scores = np.array(all_scores)
    return {
        "mean_score": float(all_scores.mean()),
        "std_score": float(all_scores.std()),
        "min_score": float(all_scores.min()),
        "max_score": float(all_scores.max()),
        "median_score": float(np.median(all_scores)),
        "pass_rate": float(np.mean(pass_rates)),
        "threshold": pipeline.filter.threshold,
        "total_tokens_seen": total_tokens,
        "total_stored": int(total_stored),
        "score_histogram": {
            f"{lo:.1f}-{lo+0.1:.1f}": int(((all_scores >= lo) & (all_scores < lo + 0.1)).sum())
            for lo in np.arange(0, 1.0, 0.1)
        },
    }


def diagnose_retriever(pipeline, chunks, device, context_window=16, num_samples=50):
    """Measure retrieval quality: similarity and context token statistics."""
    pipeline.eval()
    similarities = []
    store_sizes = []
    context_norms = []

    with torch.no_grad():
        pipeline.reset_store()

        for i in range(min(context_window + num_samples, len(chunks))):
            if i < context_window:
                pipeline.process_context(torch.tensor([chunks[i]], device=device))
                continue

            store_sizes.append(pipeline.store.size)

            # Get contextual query embeddings (same as pipeline.forward uses)
            query_emb = pipeline.reasoner.get_contextual_embeddings(
                torch.tensor([chunks[i]], device=device)
            )
            query = query_emb.mean(dim=1)  # (1, D)
            q_np = query.cpu().numpy()

            # Check what FAISS returns
            if pipeline.store.size > 0:
                k = min(pipeline.retriever.top_k, pipeline.store.size)
                sims, indices, retrieved_np = pipeline.store.query(q_np, k=k)
                similarities.extend(sims.flatten().tolist())

            # Run full retriever to measure context token norms
            ctx = pipeline.retriever(query_emb, pipeline.store, filter_module=pipeline.filter)
            context_norms.append(ctx.norm(dim=-1).mean().item())

            # Ingest this chunk for future queries
            pipeline.process_context(torch.tensor([chunks[i]], device=device))

    sims_arr = np.array(similarities) if similarities else np.array([0.0])
    norms_arr = np.array(context_norms) if context_norms else np.array([0.0])

    return {
        "mean_similarity": float(sims_arr.mean()),
        "std_similarity": float(sims_arr.std()),
        "min_similarity": float(sims_arr.min()),
        "max_similarity": float(sims_arr.max()),
        "mean_context_norm": float(norms_arr.mean()),
        "std_context_norm": float(norms_arr.std()),
        "store_sizes": {
            "min": int(min(store_sizes)) if store_sizes else 0,
            "max": int(max(store_sizes)) if store_sizes else 0,
            "mean": float(np.mean(store_sizes)) if store_sizes else 0,
        },
    }


def diagnose_store(pipeline, chunks, device, num_chunks=50):
    """Measure store diversity: how spread out are stored embeddings?"""
    pipeline.eval()
    pipeline.reset_store()

    with torch.no_grad():
        for chunk in chunks[:num_chunks]:
            ids = torch.tensor([chunk], device=device)
            pipeline.process_context(ids)

    if pipeline.store.size < 2:
        return {"size": pipeline.store.size, "note": "too few embeddings to analyze"}

    embs = np.array(pipeline.store.embeddings)

    # Pairwise cosine similarity (sample if too large)
    if len(embs) > 500:
        idx = np.random.choice(len(embs), 500, replace=False)
        sample = embs[idx]
    else:
        sample = embs

    # Already normalized, so dot product = cosine sim
    sim_matrix = sample @ sample.T
    # Exclude diagonal
    mask = ~np.eye(len(sample), dtype=bool)
    pairwise_sims = sim_matrix[mask]

    return {
        "size": pipeline.store.size,
        "embedding_dim": int(embs.shape[1]),
        "mean_pairwise_sim": float(pairwise_sims.mean()),
        "std_pairwise_sim": float(pairwise_sims.std()),
        "min_pairwise_sim": float(pairwise_sims.min()),
        "max_pairwise_sim": float(pairwise_sims.max()),
        "median_pairwise_sim": float(np.median(pairwise_sims)),
        "high_sim_pairs_pct": float((pairwise_sims > 0.9).mean()),
        "low_sim_pairs_pct": float((pairwise_sims < 0.1).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description="MultiBob component diagnostics")
    parser.add_argument("text_path", help="Input text file")
    parser.add_argument("--weights", default=None, help="Path to trained weights (.pt)")
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--context-window", type=int, default=16)
    parser.add_argument("--max-chunks", type=int, default=1000)
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--output", default=None, help="Save results to JSON")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    pipeline = MultiBobPipeline(model_name=args.model).to(device)

    if args.weights:
        state = torch.load(args.weights, map_location=device, weights_only=True)
        pipeline.filter.load_state_dict(state["filter"])
        pipeline.retriever.load_state_dict(state["retriever"])
        print(f"Loaded weights from {args.weights}")
    else:
        print("Running with untrained weights (random init)")

    text = load_text(args.text_path)
    chunks = chunk_text(text, pipeline.reasoner.tokenizer, args.chunk_size, args.max_chunks)

    # Use last 20% as eval, same as training
    split = int(len(chunks) * 0.8)
    eval_chunks = chunks[split:]
    print(f"Eval chunks: {len(eval_chunks)}")

    print("\n=== FILTER ===")
    filter_stats = diagnose_filter(pipeline, eval_chunks, device)
    for k, v in filter_stats.items():
        if k != "score_histogram":
            print(f"  {k}: {v}")
    print("  score_histogram:")
    for bucket, count in filter_stats["score_histogram"].items():
        bar = "#" * (count // max(filter_stats["total_tokens_seen"] // 200, 1))
        print(f"    {bucket}: {count:5d} {bar}")

    print("\n=== STORE ===")
    store_stats = diagnose_store(pipeline, eval_chunks, device)
    for k, v in store_stats.items():
        print(f"  {k}: {v}")

    print("\n=== RETRIEVER ===")
    retriever_stats = diagnose_retriever(pipeline, eval_chunks, device, args.context_window)
    for k, v in retriever_stats.items():
        print(f"  {k}: {v}")

    results = {
        "filter": filter_stats,
        "store": store_stats,
        "retriever": retriever_stats,
    }

    if args.output:
        Path(args.output).write_text(json.dumps(results, indent=2))
        print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
