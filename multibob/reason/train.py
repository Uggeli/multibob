"""Training loop for REASON: teacher-forced causal LM fine-tuning with loss masking."""

import argparse
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.utils.data import DataLoader, random_split

from reason.dataset import ReasonDataset, collate_fn
from reason.bayesian_dataset import BayesianDataset
from reason.long_dataset import LongSequenceDataset
from reason.unified_dataset import UnifiedDataset
from reason.amr_reason_dataset import AMRReasonBobDataset
from reason.intent_dataset import IntentDataset
from reason.intent_dataset import collate_fn as intent_collate_fn
from reason.animation_dataset import AnimationDataset
from reason.animation_dataset import collate_fn as animation_collate_fn
from reason.model import create_reason_model, save_checkpoint, load_checkpoint


def cosine_schedule(step: int, warmup: int, total: int, lr: float) -> float:
    if step < warmup:
        return lr * step / max(warmup, 1)
    progress = (step - warmup) / max(total - warmup, 1)
    return lr * 0.5 * (1 + math.cos(math.pi * progress))


def forward_with_context_bob(model, context_bob, input_ids, labels, attention_mask,
                              compress_threshold=1024):
    """Forward pass that compresses prefix when sequence exceeds threshold.

    If seq_len > compress_threshold:
      - Split at midpoint
      - Compress first half with Context Bob
      - Concatenate compressed + second half
      - Forward through model with inputs_embeds
    """
    B, T = input_ids.shape
    device = input_ids.device

    if T <= compress_threshold:
        return model(input_ids=input_ids, labels=labels, attention_mask=attention_mask)

    # Split at midpoint
    split = T // 2
    prefix_ids = input_ids[:, :split]
    suffix_ids = input_ids[:, split:]

    base_model = model.base_model.model

    # Embed prefix and compress
    with torch.no_grad():
        prefix_embeds = base_model.transformer.wte(prefix_ids)
    compressed, scores = context_bob(prefix_embeds)  # (B, C, D)
    C = compressed.shape[1]

    # Embed suffix (through wte with hooks for special tokens)
    suffix_embeds = base_model.transformer.wte(suffix_ids)

    # Concatenate: compressed + suffix
    combined_embeds = torch.cat([compressed, suffix_embeds], dim=1)

    # Position IDs: continuous from 0
    total_len = C + suffix_ids.shape[1]
    position_ids = torch.arange(total_len, device=device).unsqueeze(0).expand(B, -1)

    # Attention mask: all ones (compressed tokens are always attended to)
    combined_mask = torch.ones(B, total_len, device=device, dtype=attention_mask.dtype)

    # Labels: -100 for compressed, original labels for suffix
    compressed_labels = torch.full((B, C), -100, device=device, dtype=labels.dtype)
    suffix_labels = labels[:, split:]
    combined_labels = torch.cat([compressed_labels, suffix_labels], dim=1)

    return model(
        inputs_embeds=combined_embeds,
        labels=combined_labels,
        attention_mask=combined_mask,
        position_ids=position_ids,
    )


def train(
    data_path: str,
    output_dir: str = "runs_reason",
    model_name: str = "gpt2-medium",
    epochs: int = 10,
    lr: float = 2e-4,
    weight_decay: float = 0.01,
    warmup_steps: int = 100,
    accum_steps: int = 4,
    max_grad_norm: float = 1.0,
    max_length: int = 512,
    val_split: float = 0.1,
    batch_size: int = 1,
    lora_r: int = 16,
    dataset_type: str = "reason",
    max_context_length: int = 1024,
    enable_context_bob: bool = False,
    num_compress_tokens: int = 64,
    compress_threshold: int = 1024,
    enable_attn_res: bool = False,
    freeze_lm: str | None = None,
    bayesian_path: str | None = None,
    augment_ratio: float = 0.3,
    process_reward: bool = False,
    bob_role: str | None = None,
    embed_model: str | None = None,
    adversarial_path: str | None = None,
    resume: str | None = None,
):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Model
    model, tokenizer, token_ids = create_reason_model(
        model_name=model_name, lora_r=lora_r,
        max_context_length=max_context_length,
        enable_context_bob=enable_context_bob,
        num_compress_tokens=num_compress_tokens,
        enable_attn_res=enable_attn_res,
    )
    # Resume from checkpoint (all weights loaded, all params stay trainable)
    if resume:
        load_checkpoint(model, resume)
        print(f"Resumed from {resume}")

    # Load pretrained LM weights and freeze everything except Context Bob
    if freeze_lm:
        load_checkpoint(model, freeze_lm)
        print(f"Loaded LM weights from {freeze_lm}")
        # Freeze all LM params (LoRA, special embeddings, position embeddings)
        for name, param in model.named_parameters():
            if "context_bob" not in name:
                param.requires_grad_(False)
        print("Froze all LM params — only Context Bob is trainable")

    model.to(device)
    context_bob = getattr(model, "context_bob", None)
    if context_bob is not None:
        context_bob.to(device)
        print(f"Context Bob enabled: {num_compress_tokens} compress tokens, threshold={compress_threshold}")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable: {trainable:,} / {total:,} ({100*trainable/total:.2f}%)")

    # Dataset
    if dataset_type == "bayesian":
        full_ds = BayesianDataset(data_path, tokenizer, max_length=max_length)
    elif dataset_type == "long":
        full_ds = LongSequenceDataset(data_path, tokenizer, max_length=max_length)
    elif dataset_type == "unified":
        full_ds = UnifiedDataset(
            data_path, tokenizer, max_length=max_length,
            bayesian_path=bayesian_path, augment_ratio=augment_ratio,
            process_reward=process_reward, bob_role=bob_role,
        )
    elif dataset_type == "intent":
        full_ds = IntentDataset(data_path, tokenizer, max_length=max_length)
    elif dataset_type == "animation":
        full_ds = AnimationDataset(data_path, tokenizer, max_length=max_length)
    elif dataset_type == "amr_reason_bob":
        embedder = None
        if embed_model:
            from reason.embedder import APIEmbedder
            embedder = APIEmbedder(model=embed_model)
            print(f"Embedder: {embed_model} (dim={embedder.dim})")
        full_ds = AMRReasonBobDataset(
            data_path, tokenizer, max_length=max_length,
            embedder=embedder,
            adversarial_path=adversarial_path,
        )
    else:
        full_ds = ReasonDataset(data_path, tokenizer, max_length=max_length)
    val_size = max(1, int(len(full_ds) * val_split))
    train_size = len(full_ds) - val_size
    train_ds, val_ds = random_split(
        full_ds, [train_size, val_size],
        generator=torch.Generator().manual_seed(42),
    )
    print(f"Train: {train_size}, Val: {val_size}")

    if dataset_type == "intent":
        cfn = intent_collate_fn
    elif dataset_type == "animation":
        cfn = animation_collate_fn
    else:
        cfn = collate_fn
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, collate_fn=cfn,
        num_workers=2, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, collate_fn=cfn,
        num_workers=2, pin_memory=True,
    )

    # Optimizer
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=lr,
        weight_decay=weight_decay,
    )

    total_steps = (len(train_loader) // accum_steps) * epochs
    step = 0
    best_val_loss = float("inf")
    results = []

    for epoch in range(1, epochs + 1):
        # Train
        model.train()
        train_loss_sum = 0.0
        train_tokens = 0
        optimizer.zero_grad()

        for i, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            if context_bob is not None:
                outputs = forward_with_context_bob(
                    model, context_bob, input_ids, labels, attention_mask,
                    compress_threshold=compress_threshold,
                )
            else:
                outputs = model(
                    input_ids=input_ids,
                    labels=labels,
                    attention_mask=attention_mask,
                )

            # Process reward: weighted per-token loss
            if process_reward and "weights" in batch:
                logits = outputs.logits
                shift_logits = logits[:, :-1, :].contiguous()
                shift_labels = labels[:, 1:].contiguous()
                shift_weights = batch["weights"].to(device)[:, 1:]

                per_token_loss = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)),
                    shift_labels.view(-1),
                    reduction="none",
                    ignore_index=-100,
                )
                weighted = per_token_loss * shift_weights.contiguous().view(-1)
                mask = shift_labels.view(-1) != -100
                loss = weighted[mask].mean()
            else:
                loss = outputs.loss

            # Score diversity loss: encourage Context Bob to spread scores
            if context_bob is not None and input_ids.shape[1] > compress_threshold:
                with torch.no_grad():
                    prefix_embeds = model.base_model.model.transformer.wte(
                        input_ids[:, :input_ids.shape[1] // 2]
                    )
                scores = context_bob.score_importance(prefix_embeds)
                # Maximize variance: penalize low std (uniform scores are useless)
                score_diversity = -scores.std() * 0.1
                loss = loss + score_diversity
            loss = loss / accum_steps
            loss.backward()

            n_tokens = (labels != -100).sum().item()
            train_loss_sum += loss.item() * accum_steps * n_tokens
            train_tokens += n_tokens

            if (i + 1) % accum_steps == 0 or (i + 1) == len(train_loader):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    max_grad_norm,
                )
                # LR schedule
                current_lr = cosine_schedule(step, warmup_steps, total_steps, lr)
                for pg in optimizer.param_groups:
                    pg["lr"] = current_lr

                optimizer.step()
                optimizer.zero_grad()
                step += 1

        avg_train_loss = train_loss_sum / max(train_tokens, 1)

        # Validate
        model.eval()
        val_loss_sum = 0.0
        val_tokens = 0
        with torch.no_grad():
            for batch in val_loader:
                input_ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)
                attention_mask = batch["attention_mask"].to(device)

                if context_bob is not None:
                    outputs = forward_with_context_bob(
                        model, context_bob, input_ids, labels, attention_mask,
                        compress_threshold=compress_threshold,
                    )
                else:
                    outputs = model(
                        input_ids=input_ids,
                        labels=labels,
                        attention_mask=attention_mask,
                    )
                n_tokens = (labels != -100).sum().item()
                val_loss_sum += outputs.loss.item() * n_tokens
                val_tokens += n_tokens

        avg_val_loss = val_loss_sum / max(val_tokens, 1)

        epoch_result = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(avg_val_loss, 4),
            "lr": round(current_lr, 6),
            "step": step,
        }
        results.append(epoch_result)
        print(
            f"Epoch {epoch}/{epochs} | "
            f"train_loss={avg_train_loss:.4f} | "
            f"val_loss={avg_val_loss:.4f} | "
            f"lr={current_lr:.6f}"
        )

        # Checkpoint best
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            save_checkpoint(model, tokenizer, str(out / "best_weights.pt"))
            print(f"  -> New best val_loss: {best_val_loss:.4f}")

    # Save final
    save_checkpoint(model, tokenizer, str(out / "final_weights.pt"))
    with open(out / "results.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nDone. Results in {out}/")
    return results


def main():
    parser = argparse.ArgumentParser(description="Train REASON model")
    parser.add_argument("data_path", help="Path to JSONL training data")
    parser.add_argument("--output-dir", default="runs_reason")
    parser.add_argument("--model-name", default="gpt2-medium")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--accum-steps", type=int, default=4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--dataset-type", default="reason",
                        choices=["reason", "bayesian", "long", "unified",
                                 "amr_reason_bob", "intent", "animation"],
                        help="Dataset format")
    parser.add_argument("--max-context-length", type=int, default=1024,
                        help="Position embedding length (1024=default, 4096=extended via PI)")
    parser.add_argument("--enable-context-bob", action="store_true",
                        help="Enable Context Bob context compression")
    parser.add_argument("--num-compress-tokens", type=int, default=64,
                        help="Number of compressed context tokens (Context Bob budget)")
    parser.add_argument("--compress-threshold", type=int, default=1024,
                        help="Sequence length threshold to trigger Context Bob compression")
    parser.add_argument("--enable-attn-res", action="store_true",
                        help="Enable Attention Residuals (learned softmax attention over depth)")
    parser.add_argument("--freeze-lm", default=None,
                        help="Path to pretrained LM checkpoint — freeze LM, train only Context Bob")
    parser.add_argument("--bayesian-path", default=None,
                        help="Path to Bayesian JSONL for mixed probability training")
    parser.add_argument("--augment-ratio", type=float, default=0.3,
                        help="Fraction of examples to augment with failed search recovery")
    parser.add_argument("--process-reward", action="store_true",
                        help="Lightman-style process reward: 2x weight on Support lines, "
                             "0.5x on Answer when calibration=insufficient")
    parser.add_argument("--bob-role", default=None, choices=["reasoning", "bayesian"],
                        help="Train a specialized Bob: 'reasoning' (query/answer) or "
                             "'bayesian' (evidence/support). Omit for combined training.")
    parser.add_argument("--embed-model", default=None,
                        help="Embedding model for FAISS score computation (bayesian_bob only). "
                             "E.g. 'nomic-embed-text-v1.5'")
    parser.add_argument("--adversarial-path", default=None,
                        help="Path to adversarial JSONL (amr_reason_bob only)")
    parser.add_argument("--resume", default=None,
                        help="Path to checkpoint to resume training from")

    args = parser.parse_args()
    train(**vars(args))


if __name__ == "__main__":
    main()
