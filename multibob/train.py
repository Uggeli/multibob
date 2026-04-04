"""
Train MultiBob and compare against baseline GPT-2.

Thesis: A small model with curated context outperforms the same model without it.

Protocol:
1. Take a long text, split into chunks
2. For each chunk: ingest previous chunks as context, predict current chunk
3. Train filter + retriever to minimize reasoner's prediction loss
4. Compare against bare GPT-2 on same chunks
"""

import torch
import torch.optim as optim
import argparse
import json
import math
import random
from pathlib import Path
from core import MultiBobPipeline


def load_text(path: str) -> str:
    """Load text from file."""
    return Path(path).read_text(encoding="utf-8")


def chunk_text(text: str, tokenizer, chunk_size: int = 128, max_chunks: int = 1000):
    """Split text into token chunks."""
    tokens = tokenizer.encode(text)
    chunks = []
    for i in range(0, len(tokens), chunk_size):
        chunk = tokens[i : i + chunk_size]
        if len(chunk) == chunk_size:
            chunks.append(chunk)
        if len(chunks) >= max_chunks:
            break
    return chunks


def evaluate_baseline(model, chunks, device):
    """Evaluate bare GPT-2 without context pipeline."""
    model.eval()
    total_loss = 0.0
    count = 0

    with torch.no_grad():
        for chunk in chunks:
            ids = torch.tensor([chunk], device=device)
            labels = ids.clone()
            out = model(input_ids=ids, labels=labels)
            total_loss += out["loss"].item()
            count += 1

    return total_loss / max(count, 1)


def evaluate_pipeline(pipeline, chunks, device):
    """Evaluate MultiBob with accumulated context."""
    pipeline.eval()
    pipeline.reset_store()
    total_loss = 0.0
    count = 0

    with torch.no_grad():
        for i, chunk in enumerate(chunks):
            ids = torch.tensor([chunk], device=device)
            labels = ids.clone()

            # Forward with whatever context has been accumulated
            out = pipeline(ids, labels=labels)
            total_loss += out["loss"].item()
            count += 1

            # Ingest this chunk into store for future predictions
            pipeline.process_context(ids)

    return total_loss / max(count, 1)


def train_step(pipeline, context_chunks, target_chunk, device, accum_scale=1.0):
    """Single training step: ingest context, predict target. Returns scaled loss for accumulation."""
    pipeline.train()
    pipeline.reset_store()

    # Ingest context chunks
    for chunk in context_chunks:
        ids = torch.tensor([chunk], device=device)
        pipeline.process_context(ids)

    # Predict target
    target_ids = torch.tensor([target_chunk], device=device)
    labels = target_ids.clone()

    out = pipeline(target_ids, labels=labels)
    loss = out["loss"] * accum_scale
    loss.backward()

    return out["loss"].item()


def train(
    text_path: str,
    output_dir: str = "runs",
    chunk_size: int = 128,
    context_window: int = 8,  # number of past chunks as context
    num_epochs: int = 5,
    lr: float = 1e-3,
    weight_decay: float = 0.01,
    warmup_steps: int = 50,
    accum_steps: int = 4,
    model_name: str = "gpt2",
    max_chunks: int = 1000,
    dupe_ratio: float = 0.0,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Initialize
    pipeline = MultiBobPipeline(model_name=model_name).to(device)
    optimizer = optim.AdamW(pipeline.trainable_parameters(), lr=lr, weight_decay=weight_decay)

    # Load and chunk text
    text = load_text(text_path)
    chunks = chunk_text(text, pipeline.reasoner.tokenizer, chunk_size=chunk_size, max_chunks=max_chunks)
    print(f"Loaded {len(chunks)} chunks of {chunk_size} tokens")

    if len(chunks) < context_window + 2:
        raise ValueError(f"Need at least {context_window + 2} chunks, got {len(chunks)}")

    # Split: 80% train, 20% eval
    split = int(len(chunks) * 0.8)
    train_chunks = chunks[:split]
    eval_chunks = chunks[split:]

    steps_per_epoch = len(train_chunks) - context_window
    total_steps = steps_per_epoch * num_epochs

    print(f"Train: {len(train_chunks)} chunks, Eval: {len(eval_chunks)} chunks")
    print(f"Steps/epoch: {steps_per_epoch}, Total steps: {total_steps}")
    print(f"Optimizer: AdamW (wd={weight_decay}), LR: {lr} with cosine schedule (warmup={warmup_steps})")
    print(f"Gradient accumulation: {accum_steps} steps")
    if dupe_ratio > 0:
        print(f"Duplicate chunk ratio: {dupe_ratio:.0%}")

    # Cosine schedule with linear warmup
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Baseline evaluation
    print("\n--- Baseline GPT-2 (no context pipeline) ---")
    baseline_loss = evaluate_baseline(pipeline.reasoner, eval_chunks, device)
    print(f"Baseline loss: {baseline_loss:.4f}")

    # Training loop
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    results = {"baseline_loss": baseline_loss, "epochs": []}
    global_step = 0
    best_delta = float("inf")

    for epoch in range(num_epochs):
        epoch_losses = []
        optimizer.zero_grad()

        # Shuffle training order + jitter context window to prevent memorizing chunk adjacency
        train_indices = list(range(context_window, len(train_chunks)))
        random.shuffle(train_indices)

        for step_idx, i in enumerate(train_indices):
            # Jitter context window size: use between half and full window
            actual_window = random.randint(max(context_window // 2, 1), context_window)
            context = list(train_chunks[i - actual_window : i])
            target = train_chunks[i]

            # Pad context with duplicate chunks to create filtering signal
            if dupe_ratio > 0 and len(context) > 1:
                num_dupes = max(1, int(len(context) * dupe_ratio))
                dupes = [random.choice(context) for _ in range(num_dupes)]
                context = context + dupes
                random.shuffle(context)
            loss = train_step(pipeline, context, target, device, accum_scale=1.0 / accum_steps)
            epoch_losses.append(loss)

            # Accumulate gradients, step every accum_steps
            if (step_idx + 1) % accum_steps == 0 or step_idx == len(train_indices) - 1:
                torch.nn.utils.clip_grad_norm_(pipeline.trainable_parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

        avg_train_loss = sum(epoch_losses) / len(epoch_losses)

        # Evaluate
        pipeline_loss = evaluate_pipeline(pipeline, eval_chunks, device)
        delta = pipeline_loss - baseline_loss

        print(
            f"Epoch {epoch+1}/{num_epochs} | "
            f"Train: {avg_train_loss:.4f} | "
            f"Eval (pipeline): {pipeline_loss:.4f} | "
            f"Eval (baseline): {baseline_loss:.4f} | "
            f"Delta: {delta:+.4f} | "
            f"LR: {scheduler.get_last_lr()[0]:.2e}"
        )

        # Save best weights
        if delta < best_delta:
            best_delta = delta
            torch.save(
                {
                    "filter": pipeline.filter.state_dict(),
                    "retriever": pipeline.retriever.state_dict(),
                },
                out_path / "best_weights.pt",
            )

        results["epochs"].append({
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "pipeline_loss": pipeline_loss,
            "delta": delta,
            "lr": scheduler.get_last_lr()[0],
        })

    # Save results
    results_path = out_path / "results.json"
    results_path.write_text(json.dumps(results, indent=2))

    # Save trained filter + retriever
    torch.save(
        {
            "filter": pipeline.filter.state_dict(),
            "retriever": pipeline.retriever.state_dict(),
        },
        out_path / "pipeline_weights.pt",
    )

    print(f"\nResults saved to {results_path}")
    print(f"Weights saved to {out_path / 'pipeline_weights.pt'}")
    print(f"Best weights saved to {out_path / 'best_weights.pt'} (delta: {best_delta:+.4f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MultiBob")
    parser.add_argument("text_path", help="Path to input text file")
    parser.add_argument("--output-dir", default="runs", help="Output directory")
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--context-window", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--accum-steps", type=int, default=4)
    parser.add_argument("--model", default="gpt2", help="GPT-2 variant")
    parser.add_argument("--max-chunks", type=int, default=1000, help="Max chunks from input text")
    parser.add_argument("--dupe-ratio", type=float, default=0.0, help="Fraction of context to fill with duplicate chunks (0-1)")
    args = parser.parse_args()

    train(
        text_path=args.text_path,
        output_dir=args.output_dir,
        chunk_size=args.chunk_size,
        context_window=args.context_window,
        num_epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        accum_steps=args.accum_steps,
        model_name=args.model,
        max_chunks=args.max_chunks,
        dupe_ratio=args.dupe_ratio,
    )
