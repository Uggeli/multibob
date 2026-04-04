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
import argparse
import json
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


def train_step(pipeline, context_chunks, target_chunk, optimizer, device):
    """Single training step: ingest context, predict target."""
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
    loss = out["loss"]

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(pipeline.trainable_parameters(), max_norm=1.0)
    optimizer.step()

    return loss.item()


def train(
    text_path: str,
    output_dir: str = "runs",
    chunk_size: int = 128,
    context_window: int = 8,  # number of past chunks as context
    num_epochs: int = 5,
    lr: float = 1e-3,
    model_name: str = "gpt2",
    max_chunks: int = 1000,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Initialize
    pipeline = MultiBobPipeline(model_name=model_name).to(device)
    optimizer = torch.optim.Adam(pipeline.trainable_parameters(), lr=lr)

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

    print(f"Train: {len(train_chunks)} chunks, Eval: {len(eval_chunks)} chunks")

    # Baseline evaluation
    print("\n--- Baseline GPT-2 (no context pipeline) ---")
    baseline_loss = evaluate_baseline(pipeline.reasoner, eval_chunks, device)
    print(f"Baseline loss: {baseline_loss:.4f}")

    # Training loop
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    results = {"baseline_loss": baseline_loss, "epochs": []}

    for epoch in range(num_epochs):
        epoch_losses = []

        for i in range(context_window, len(train_chunks)):
            context = train_chunks[max(0, i - context_window) : i]
            target = train_chunks[i]
            loss = train_step(pipeline, context, target, optimizer, device)
            epoch_losses.append(loss)

        avg_train_loss = sum(epoch_losses) / len(epoch_losses)

        # Evaluate
        pipeline_loss = evaluate_pipeline(pipeline, eval_chunks, device)

        print(
            f"Epoch {epoch+1}/{num_epochs} | "
            f"Train: {avg_train_loss:.4f} | "
            f"Eval (pipeline): {pipeline_loss:.4f} | "
            f"Eval (baseline): {baseline_loss:.4f} | "
            f"Delta: {pipeline_loss - baseline_loss:+.4f}"
        )

        results["epochs"].append({
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "pipeline_loss": pipeline_loss,
            "delta": pipeline_loss - baseline_loss,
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MultiBob")
    parser.add_argument("text_path", help="Path to input text file")
    parser.add_argument("--output-dir", default="runs", help="Output directory")
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--context-window", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--model", default="gpt2", help="GPT-2 variant")
    parser.add_argument("--max-chunks", type=int, default=1000, help="Max chunks from input text")
    args = parser.parse_args()

    train(
        text_path=args.text_path,
        output_dir=args.output_dir,
        chunk_size=args.chunk_size,
        context_window=args.context_window,
        num_epochs=args.epochs,
        lr=args.lr,
        model_name=args.model,
        max_chunks=args.max_chunks,
    )
