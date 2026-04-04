"""
Prompt tuning baseline: learned prefix tokens with NO retrieval.

This is the control experiment. If a simple nn.Parameter prefix matches
the MultiBob pipeline's delta, then retrieval adds zero value.

Same training setup (AdamW, cosine LR, warmup, grad accumulation) but
the only trainable parameters are the prefix embeddings themselves.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import argparse
import json
import math
import random
from pathlib import Path
from core.reasoner import Reasoner


class PromptTuningBaseline(nn.Module):
    """Learned soft prefix prepended to frozen GPT-2. No retrieval."""

    def __init__(self, model_name: str = "gpt2", num_prefix_tokens: int = 16):
        super().__init__()
        self.reasoner = Reasoner(model_name)
        embed_dim = self.reasoner.embed_dim

        # The only trainable parameter: soft prefix tokens
        self.prefix = nn.Parameter(torch.randn(1, num_prefix_tokens, embed_dim) * 0.02)
        self.num_prefix_tokens = num_prefix_tokens

    def forward(self, input_ids, labels=None):
        B = input_ids.shape[0]
        prefix = self.prefix.expand(B, -1, -1)  # (B, N, D)
        return self.reasoner(input_ids, context_tokens=prefix, labels=labels)

    def trainable_parameters(self):
        yield self.prefix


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


def evaluate_baseline(model, chunks, device):
    """Bare GPT-2, no prefix."""
    model.eval()
    total_loss = 0.0
    count = 0
    with torch.no_grad():
        for chunk in chunks:
            ids = torch.tensor([chunk], device=device)
            out = model(input_ids=ids, labels=ids.clone())
            total_loss += out["loss"].item()
            count += 1
    return total_loss / max(count, 1)


def evaluate_prompt_tuning(pt_model, chunks, device):
    """Prompt tuning model on eval chunks."""
    pt_model.eval()
    total_loss = 0.0
    count = 0
    with torch.no_grad():
        for chunk in chunks:
            ids = torch.tensor([chunk], device=device)
            out = pt_model(ids, labels=ids.clone())
            total_loss += out["loss"].item()
            count += 1
    return total_loss / max(count, 1)


def train(
    text_path: str,
    output_dir: str = "runs_prompt_baseline",
    chunk_size: int = 128,
    num_prefix_tokens: int = 16,
    num_epochs: int = 20,
    lr: float = 3e-4,
    weight_decay: float = 0.01,
    warmup_steps: int = 50,
    accum_steps: int = 4,
    model_name: str = "gpt2",
    max_chunks: int = 1000,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model = PromptTuningBaseline(model_name, num_prefix_tokens).to(device)
    optimizer = optim.AdamW(model.trainable_parameters(), lr=lr, weight_decay=weight_decay)

    # Count params
    num_params = sum(p.numel() for p in model.trainable_parameters())
    print(f"Trainable parameters: {num_params:,} (prefix only)")

    text = load_text(text_path)
    chunks = chunk_text(text, model.reasoner.tokenizer, chunk_size=chunk_size, max_chunks=max_chunks)
    print(f"Loaded {len(chunks)} chunks of {chunk_size} tokens")

    split = int(len(chunks) * 0.8)
    train_chunks = chunks[:split]
    eval_chunks = chunks[split:]

    total_steps = len(train_chunks) * num_epochs // accum_steps
    print(f"Train: {len(train_chunks)} chunks, Eval: {len(eval_chunks)} chunks")
    print(f"Total steps: {total_steps}")
    print(f"Optimizer: AdamW (wd={weight_decay}), LR: {lr} with cosine schedule (warmup={warmup_steps})")
    print(f"Gradient accumulation: {accum_steps} steps")

    # Cosine schedule with linear warmup
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # Baseline
    print("\n--- Baseline GPT-2 (no prefix) ---")
    baseline_loss = evaluate_baseline(model.reasoner, eval_chunks, device)
    print(f"Baseline loss: {baseline_loss:.4f}")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    results = {"baseline_loss": baseline_loss, "num_prefix_tokens": num_prefix_tokens, "epochs": []}
    best_delta = float("inf")

    for epoch in range(num_epochs):
        model.train()
        epoch_losses = []
        optimizer.zero_grad()

        indices = list(range(len(train_chunks)))
        random.shuffle(indices)

        for step_idx, i in enumerate(indices):
            ids = torch.tensor([train_chunks[i]], device=device)
            out = model(ids, labels=ids.clone())
            loss = out["loss"] / accum_steps
            loss.backward()
            epoch_losses.append(out["loss"].item())

            if (step_idx + 1) % accum_steps == 0 or step_idx == len(indices) - 1:
                torch.nn.utils.clip_grad_norm_([model.prefix], max_norm=1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

        avg_train = sum(epoch_losses) / len(epoch_losses)
        pt_loss = evaluate_prompt_tuning(model, eval_chunks, device)
        delta = pt_loss - baseline_loss

        print(
            f"Epoch {epoch+1}/{num_epochs} | "
            f"Train: {avg_train:.4f} | "
            f"Eval (prompt): {pt_loss:.4f} | "
            f"Eval (baseline): {baseline_loss:.4f} | "
            f"Delta: {delta:+.4f} | "
            f"LR: {scheduler.get_last_lr()[0]:.2e}"
        )

        if delta < best_delta:
            best_delta = delta
            torch.save({"prefix": model.prefix.data}, out_path / "best_prefix.pt")

        results["epochs"].append({
            "epoch": epoch + 1,
            "train_loss": avg_train,
            "prompt_loss": pt_loss,
            "delta": delta,
            "lr": scheduler.get_last_lr()[0],
        })

    # Save
    results_path = out_path / "results.json"
    results_path.write_text(json.dumps(results, indent=2))
    torch.save({"prefix": model.prefix.data}, out_path / "prefix_weights.pt")

    print(f"\nResults saved to {results_path}")
    print(f"Best delta: {best_delta:+.4f}")

    # Compare
    print(f"\n--- Comparison ---")
    print(f"Prompt tuning best delta: {best_delta:+.4f}")
    print(f"MultiBob pipeline best delta: -0.1965 (run v4b)")
    if best_delta <= -0.19:
        print("VERDICT: Prompt tuning matches pipeline. Retrieval adds zero value.")
    elif best_delta <= -0.10:
        print("VERDICT: Prompt tuning captures most of the delta. Retrieval value is marginal.")
    else:
        print("VERDICT: Prompt tuning underperforms pipeline. Retrieval may add real value.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prompt tuning baseline (no retrieval)")
    parser.add_argument("text_path", help="Path to input text file")
    parser.add_argument("--output-dir", default="runs_prompt_baseline")
    parser.add_argument("--chunk-size", type=int, default=128)
    parser.add_argument("--num-prefix-tokens", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--accum-steps", type=int, default=4)
    parser.add_argument("--model", default="gpt2")
    parser.add_argument("--max-chunks", type=int, default=1000)
    args = parser.parse_args()

    train(
        text_path=args.text_path,
        output_dir=args.output_dir,
        chunk_size=args.chunk_size,
        num_prefix_tokens=args.num_prefix_tokens,
        num_epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        accum_steps=args.accum_steps,
        model_name=args.model,
        max_chunks=args.max_chunks,
    )
