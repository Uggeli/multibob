"""Side-by-side inference comparison: AMR+AttnRes vs baseline AMR Bob."""

import json
import random
import torch
from pathlib import Path

from reason.model import create_reason_model, load_checkpoint
from reason.embedder import FactEmbedder, APIEmbedder
from reason.bob import AMRReasonBob, DualModelOrchestrator
from reason.unified_schema import UnifiedExample


def load_model(ckpt_path: str, enable_attn_res: bool = False):
    """Load a model with optional AttnRes and checkpoint weights."""
    model, tokenizer, token_ids = create_reason_model(
        enable_attn_res=enable_attn_res,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    load_checkpoint(model, ckpt_path, map_location=device)
    model.eval()
    return model, tokenizer, token_ids


def run_comparison(
    attnres_ckpt: str = "runs_amr_attnres/best_weights.pt",
    baseline_ckpt: str = "runs_amr_reason_bob_v3/best_weights.pt",
    data_path: str = "data/unified/combined_v1.jsonl",
    seed: int = 42,
):
    random.seed(seed)

    # Load test examples
    examples = []
    with open(data_path) as f:
        for line in f:
            examples.append(UnifiedExample.model_validate_json(line))

    by_level = {}
    for ex in examples:
        by_level.setdefault(ex.level, []).append(ex)

    test_examples = []
    for level, count in [(1, 2), (2, 2), (5, 1)]:
        pool = by_level.get(level, [])
        if pool:
            test_examples.extend(random.sample(pool, min(count, len(pool))))

    embedder = APIEmbedder(
        model="text-embedding-nomic-embed-text-v1.5",
        api_url="http://localhost:1234/v1",
    )

    # === AMR + AttnRes ===
    print("=" * 70)
    print("Loading AMR + AttnRes model...")
    model, tokenizer, token_ids = load_model(attnres_ckpt, enable_attn_res=True)

    orch = DualModelOrchestrator(embedder=embedder)
    orch.register_bob("reason", AMRReasonBob(), model, tokenizer)

    attnres_traces = []
    for ex in test_examples:
        facts = [f.content for f in ex.facts]
        trace = orch.run(ex.question, facts=facts)
        attnres_traces.append(trace)

    # === Baseline AMR Bob (no AttnRes) — need fresh model without AttnRes hooks ===
    print("Loading baseline AMR Bob...")
    # Free old model
    del model, orch
    torch.cuda.empty_cache()

    model, tokenizer, token_ids = load_model(baseline_ckpt, enable_attn_res=False)

    orch = DualModelOrchestrator(embedder=embedder)
    orch.register_bob("reason", AMRReasonBob(), model, tokenizer)

    baseline_traces = []
    for ex in test_examples:
        facts = [f.content for f in ex.facts]
        trace = orch.run(ex.question, facts=facts)
        baseline_traces.append(trace)

    # Print side by side
    print("\n" + "=" * 70)
    for i, (ex, ar, bl) in enumerate(zip(test_examples, attnres_traces, baseline_traces)):
        print(f"\n{'='*70}")
        print(f"EXAMPLE {i+1} | Level {ex.level} | Domain: {ex.domain}")
        print(f"Question: {ex.question}")
        print(f"Expected calibration: {ex.calibration}")
        print(f"{'─'*70}")

        ar_queries = [s.get("query", "") for s in ar.steps]
        ar_supports = [s.get("support", "") for s in ar.steps]
        bl_queries = [s.get("query", "") for s in bl.steps]
        bl_supports = [s.get("support", "") for s in bl.steps]

        print(f"\n[AMR + AttnRes]")
        print(f"  Steps: {len(ar.steps)}")
        print(f"  Supports: {ar_supports}")
        print(f"  Evidence: {[s.get('evidence','')[:80] for s in ar.steps]}")
        print(f"  Calibration: {ar.calibration}")

        print(f"\n[Baseline AMR Bob]")
        print(f"  Steps: {len(bl.steps)}")
        print(f"  Supports: {bl_supports}")
        print(f"  Evidence: {[s.get('evidence','')[:80] for s in bl.steps]}")
        print(f"  Calibration: {bl.calibration}")

        if i < 2:
            print(f"\n  {'─'*30} DETAIL {'─'*30}")
            for label, traces in [("AttnRes", ar), ("Baseline", bl)]:
                print(f"\n  [{label}]")
                for j, step in enumerate(traces.steps):
                    print(f"    Step {j}: query={step.get('query','')}")
                    print(f"      retrieved: {step.get('retrieved','')[:80]}")
                    print(f"      evidence: {step.get('evidence','')[:100]}")
                    print(f"      support: {step.get('support','')}")

    print(f"\n{'='*70}")


if __name__ == "__main__":
    run_comparison()
