"""Run the full MultiBob pipeline: ingest → query → answer."""

import random
from reason.pipeline import MultiBobPipelineV2
from reason.unified_schema import UnifiedExample


def main():
    random.seed(42)

    print("Initializing pipeline...")
    pipe = MultiBobPipelineV2(
        intent_ckpt="runs_intent_bob_v2/best_weights.pt",
        reason_ckpt="runs_amr_attnres/best_weights.pt",
    )

    # Load test examples
    examples = []
    with open("data/unified/combined_v1.jsonl") as f:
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

    # Ingest all facts from all test examples into the triple store
    all_facts = []
    for ex in test_examples:
        all_facts.extend(f.content for f in ex.facts)

    print(f"\nIngesting {len(all_facts)} facts...")
    ingested = pipe.ingest(all_facts)
    print(f"Ingested: {ingested}")
    print(f"Store: {pipe.knowledge_size}")

    # Query — no facts needed, retrieval comes from the store
    for i, ex in enumerate(test_examples):
        print(f"\n{'='*70}")
        print(f"EXAMPLE {i+1} | Level {ex.level} | Domain: {ex.domain}")
        print(f"Question: {ex.question}")
        print(f"Expected: {ex.answer}")

        result = pipe.run(ex.question)

        print(f"\n  Intent: type={result.intent['type']}, "
              f"complexity={result.intent['complexity']}")
        print(f"  Entities: {result.intent['entities']}")

        print(f"\n  Retrieval steps: {len(result.trace.steps)}")
        for j, step in enumerate(result.trace.steps):
            print(f"    [{j+1}] q: {step.get('query','')[:50]}")
            print(f"        → {step.get('retrieved','')[:60]}")
            print(f"        source: {step.get('source','')}")

        print(f"\n  Store after query: {pipe.knowledge_size}")
        print(f"\n  Answer: {result.answer}")

    print(f"\n{'='*70}")
    print(f"\nFinal store: {pipe.knowledge_size}")


if __name__ == "__main__":
    main()
