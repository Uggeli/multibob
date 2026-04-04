"""Prototype: subconscious (GPT-2 Bobs) → conscious (Qwen 4B via API)."""

import random
import torch

from reason.model import create_reason_model, load_checkpoint
from reason.embedder import APIEmbedder
from reason.bob import AMRReasonBob, DualModelOrchestrator
from reason.conscious import build_brief, ask_conscious
from reason.unified_schema import UnifiedExample


def main(
    ckpt: str = "runs_amr_attnres/best_weights.pt",
    data_path: str = "data/unified/combined_v1.jsonl",
    conscious_model: str = "qwen/qwen3-4b-2507",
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

    # Subconscious: GPT-2 + AttnRes + AMR Bob
    print("Loading subconscious (GPT-2 + AttnRes)...")
    model, tokenizer, token_ids = create_reason_model(enable_attn_res=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    load_checkpoint(model, ckpt, map_location=device)
    model.eval()

    embedder = APIEmbedder(
        model="text-embedding-nomic-embed-text-v1.5",
        api_url="http://localhost:1234/v1",
    )

    orch = DualModelOrchestrator(embedder=embedder)
    orch.register_bob("reason", AMRReasonBob(), model, tokenizer)

    for i, ex in enumerate(test_examples):
        facts = [f.content for f in ex.facts]

        print(f"\n{'='*70}")
        print(f"EXAMPLE {i+1} | Level {ex.level} | Domain: {ex.domain}")
        print(f"Question: {ex.question}")
        print(f"Expected: {ex.answer}")
        print(f"Expected calibration: {ex.calibration}")

        # Phase 1: Subconscious retrieves and evaluates
        trace = orch.run(ex.question, facts=facts)

        print(f"\n--- Subconscious Brief ---")
        brief = build_brief(trace)
        print(brief)

        # Phase 2: Conscious reasons over the brief
        print(f"\n--- Conscious Response ---")
        response = ask_conscious(trace, model=conscious_model, question=ex.question)
        print(response)

    print(f"\n{'='*70}")


if __name__ == "__main__":
    main()
