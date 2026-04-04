"""Evaluation suite for AMR ReasonBob — per-level success metrics.

Supports two evaluation modes:
- Orchestrator mode (default): Uses DualModelOrchestrator with AMR ReasonBob
- Legacy mode (--legacy): Uses ReasonInference with old schema
"""

import argparse
import json
import random
from pathlib import Path

import torch
from transformers import GPT2Tokenizer

from core.store import VectorStore
from reason.embedder import FactEmbedder, APIEmbedder
from reason.bob import DualModelOrchestrator, AMRReasonBob, BobTrace
from reason.unified_schema import UnifiedExample, VALID_SUPPORT


def check_support_accuracy(trace: BobTrace, example: UnifiedExample) -> dict:
    """Check if the orchestrator's support judgments match ground truth."""
    if not trace.steps or not example.steps:
        return {"correct": 0, "total": 0}

    correct = 0
    total = min(len(trace.steps), len(example.steps))
    for i in range(total):
        predicted = trace.steps[i].get("support", "")
        expected = example.steps[i].support
        if predicted == expected:
            correct += 1

    return {"correct": correct, "total": total}


def check_retrieval_accuracy(
    trace: BobTrace,
    example: UnifiedExample,
    embedder,
) -> list[bool]:
    """For each step, check if the orchestrator retrieved the correct fact."""
    if not trace.steps:
        return []

    facts = [f.content for f in example.facts]
    store = VectorStore(dim=embedder.dim)
    fact_embeddings = embedder.embed_texts(facts)
    store.write(fact_embeddings)

    results = []
    for i, step in enumerate(trace.steps):
        if i >= len(example.steps):
            results.append(False)
            continue

        retrieved_text = step.get("retrieved", "")
        expected_idx = example.steps[i].retrieved_fact_index
        expected_text = example.facts[expected_idx].content

        # Exact match against expected fact
        results.append(retrieved_text == expected_text)

    return results


def check_termination(trace: BobTrace, example: UnifiedExample) -> bool:
    """Check if the orchestrator correctly identified answerable/unanswerable."""
    if example.is_unanswerable:
        # Should have calibration=insufficient or no strong support
        return trace.calibration in ("insufficient", "low")
    else:
        # Should have a non-empty answer
        return bool(trace.answer.strip())


def check_answer_quality(trace: BobTrace, example: UnifiedExample) -> float:
    """Simple word overlap score between predicted and expected answer."""
    if not trace.answer or not example.answer:
        return 0.0
    pred_words = set(trace.answer.lower().split())
    gold_words = set(example.answer.lower().split())
    if not gold_words:
        return 0.0
    overlap = len(pred_words & gold_words)
    return overlap / len(gold_words)


def evaluate_dataset(
    orchestrator: DualModelOrchestrator,
    embedder,
    examples: list[UnifiedExample],
) -> tuple[dict, list[BobTrace]]:
    """Run evaluation using the DualModelOrchestrator."""
    traces = []

    termination_correct = 0
    total_retrieval_checks = 0
    correct_retrievals = 0
    support_correct = 0
    support_total = 0
    answer_scores = []
    step_counts = []

    # Per-level tracking
    per_level: dict[int, dict] = {}

    for i, example in enumerate(examples):
        facts = [f.content for f in example.facts]

        trace = orchestrator.run(example.question, facts=facts)
        traces.append(trace)

        # Termination
        term_ok = check_termination(trace, example)
        if term_ok:
            termination_correct += 1

        # Retrieval accuracy
        retrieval_results = check_retrieval_accuracy(trace, example, embedder)
        total_retrieval_checks += len(retrieval_results)
        correct_retrievals += sum(retrieval_results)

        # Support accuracy
        sup = check_support_accuracy(trace, example)
        support_correct += sup["correct"]
        support_total += sup["total"]

        # Answer quality
        answer_score = check_answer_quality(trace, example)
        answer_scores.append(answer_score)

        # Step count
        step_counts.append(len(trace.steps))

        # Per-level
        lvl = example.level
        if lvl not in per_level:
            per_level[lvl] = {"n": 0, "term": 0, "retrieval": [], "support": [], "answer": []}
        per_level[lvl]["n"] += 1
        per_level[lvl]["term"] += int(term_ok)
        per_level[lvl]["retrieval"].extend(retrieval_results)
        per_level[lvl]["support"].append(sup)
        per_level[lvl]["answer"].append(answer_score)

        print(
            f"  [{i+1}/{len(examples)}] L{lvl} "
            f"steps={len(trace.steps)}/{len(example.steps)} "
            f"retrieval={retrieval_results} "
            f"answer={answer_score:.2f} "
            f"cal={trace.calibration}"
        )

    n = len(examples)
    metrics = {
        "n_examples": n,
        "termination_accuracy": round(termination_correct / n, 4) if n else 0,
        "retrieval_accuracy": (
            round(correct_retrievals / total_retrieval_checks, 4)
            if total_retrieval_checks else 0
        ),
        "support_accuracy": (
            round(support_correct / support_total, 4) if support_total else 0
        ),
        "mean_answer_overlap": round(sum(answer_scores) / n, 4) if n else 0,
        "mean_steps": round(sum(step_counts) / n, 2) if n else 0,
        "total_retrieval_checks": total_retrieval_checks,
    }

    # Per-level breakdown
    for lvl in sorted(per_level):
        d = per_level[lvl]
        ln = d["n"]
        metrics[f"L{lvl}_n"] = ln
        metrics[f"L{lvl}_termination"] = round(d["term"] / ln, 4) if ln else 0
        metrics[f"L{lvl}_retrieval"] = (
            round(sum(d["retrieval"]) / len(d["retrieval"]), 4)
            if d["retrieval"] else 0
        )
        metrics[f"L{lvl}_answer_overlap"] = (
            round(sum(d["answer"]) / ln, 4) if ln else 0
        )

    return metrics, traces


def main():
    parser = argparse.ArgumentParser(description="Evaluate AMR ReasonBob")
    parser.add_argument("data_path", help="Path to unified JSONL test data")
    parser.add_argument("checkpoint", help="Path to checkpoint .pt file")
    parser.add_argument("--output", default="eval_results.json")
    parser.add_argument("--model-name", default="gpt2-medium")
    parser.add_argument("--embedder-api", default=None,
                        help="API embedder model name (e.g. nomic-embed-text-v1.5)")
    parser.add_argument("--embedder-url", default="http://localhost:1234/v1",
                        help="API base URL for embedder")
    parser.add_argument("--max-examples", type=int, default=None)
    parser.add_argument("--level", type=int, default=None,
                        help="Filter examples by level")
    parser.add_argument("--max-context-length", type=int, default=1024)
    parser.add_argument("--lora-r", type=int, default=16)

    args = parser.parse_args()

    from reason.model import create_reason_model, load_checkpoint

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    model, tokenizer, token_ids = create_reason_model(
        model_name=args.model_name,
        lora_r=args.lora_r,
        max_context_length=args.max_context_length,
    )
    load_checkpoint(model, args.checkpoint, map_location=device)
    model.to(device)
    model.eval()

    if args.embedder_api:
        embedder = APIEmbedder(model=args.embedder_api, api_url=args.embedder_url)
        print(f"Using API embedder: {args.embedder_api} (dim={embedder.dim})")
    else:
        from reason.model import get_base_model
        base_model = get_base_model(model)
        embedder = FactEmbedder(base_model, tokenizer)
        print(f"Using GPT-2 embedder (dim={embedder.dim})")

    # Load examples
    examples = []
    with open(args.data_path) as f:
        for line in f:
            line = line.strip()
            if line:
                ex = UnifiedExample.model_validate_json(line)
                if args.level is not None and ex.level != args.level:
                    continue
                examples.append(ex)

    if args.max_examples and len(examples) > args.max_examples:
        random.seed(42)
        examples = random.sample(examples, args.max_examples)

    print(f"Evaluating {len(examples)} examples...")

    # Set up orchestrator
    orchestrator = DualModelOrchestrator(embedder)
    orchestrator.register_bob("reason", AMRReasonBob(), model, tokenizer)

    metrics, traces = evaluate_dataset(orchestrator, embedder, examples)

    print(f"\n--- Results ---")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    with open(args.output, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
