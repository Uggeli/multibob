"""Debug runner — full pipeline trace with verbose output.

Shows every step of the reasoning pipeline:
  1. Question decomposition (AMR-based)
  2. Triple store seeding (facts → AMR → triples + embeddings)
  3. Each reasoning hop: query → retrieval → Bob prompt → raw output → decision
  4. Evidence delta storage back to triple store
  5. Final answer synthesis

Usage:
    cd multibob && python -m reason.debug_run [checkpoint] [--question "..."]
"""

import argparse
import json

import torch

from reason.model import create_reason_model, load_checkpoint, get_base_model
from reason.bob import DualModelOrchestrator, AMRReasonBob, BobTrace
from reason.embedder import FactEmbedder
from reason.decompose import decompose
from reason.amr_utils import (
    parse_to_amr, linearize_amr, find_missing_slot,
    extract_known_entities, build_followup_query,
)
from reason.amr_reason_dataset import build_slot_analysis
from core.triple_store import TripleStore


# Test problems
TEST_PROBLEMS = {
    "desert": {
        "question": "Which desert has more rainfall: the Sahara or the Sonoran?",
        "facts": [
            "The Sahara Desert is the largest hot desert in the world.",
            "Sahara Desert spans across northern Africa, including parts of Algeria, Chad, Libya, Mali, Niger, Sudan, and Tunisia.",
            "The Sahara has a dry climate with very little rainfall, averaging less than 10 mm per year.",
            "The Sonoran Desert is located in the southwestern United States and northwestern Mexico.",
            "The Sonoran Desert receives more rainfall than the Sahara, averaging about 150 mm per year.",
            "The Sonoran Desert is known for its saguaro cacti and diverse wildlife.",
        ],
    },
    "cache": {
        "question": "Which cache policy does MongoDB support?",
        "facts": [
            "LRU cache policy evicts the least recently used item first.",
            "Redis uses LRU as its default eviction strategy.",
            "LFU cache policy keeps items with highest frequency access.",
            "MongoDB supports LFU for session storage.",
            "LRU is the most common eviction policy in Redis.",
            "Memcached uses LRU by default.",
            "LFU requires tracking access counts per item.",
        ],
    },
    "techcorp": {
        "question": "Where did TechCorp relocate their headquarters?",
        "facts": [
            "TechCorp relocated their headquarters from San Francisco to Austin in 2023.",
            "The new office is located at 123 Innovation Drive, Austin, Texas.",
            "Sales team members were moved to the new location first.",
            "IT equipment was shipped three weeks before the move.",
            "The old San Francisco office is being leased by another company.",
        ],
    },
}


def sep(title: str) -> None:
    print(f"\n{'=' * 70}")
    print(f"  {title}")
    print(f"{'=' * 70}")


def run_debug(
    question: str,
    facts: list[str],
    model,
    tokenizer,
    embedder,
) -> None:
    bob = AMRReasonBob()

    # ---- Decomposition ----
    sep("PHASE 1: DECOMPOSITION")
    plan = decompose(question)
    print(plan.summary())

    # ---- Setup ----
    sep("PHASE 2: TRIPLE STORE SEEDING")
    triple_store = TripleStore(dim=embedder.dim)
    orchestrator = DualModelOrchestrator(embedder, triple_store=triple_store)
    orchestrator.register_bob("reason", bob, model, tokenizer)

    print(f"\n  Parsing {len(facts)} facts to AMR and embedding...")
    amr_strs = parse_to_amr(facts)
    embeddings = embedder.embed_texts(facts)
    for text, amr, emb in zip(facts, amr_strs, embeddings):
        if amr:
            group = triple_store.add(text, amr, emb)
            print(f"    + {len(group.triples)} triples from: {text[:65]}")
    print(f"\n  Store: {triple_store.n_triples} triples, {triple_store.n_groups} groups")
    concepts = sorted(triple_store.get_concepts())
    print(f"  Concepts: {', '.join(concepts[:20])}")

    # ---- AMR parse question ----
    sep("PHASE 3: QUESTION AMR")
    q_amr_raw = parse_to_amr([question])[0]
    q_amr_str = linearize_amr(q_amr_raw)
    print(f"  {q_amr_str}")

    # ---- Reasoning loop ----
    trace = BobTrace(question=question)
    seen_facts: set[str] = set()
    known_entities: list[str] = []
    missing_role: str | None = None

    for step_num in range(orchestrator.max_reasoning_steps):
        sep(f"PHASE 4.{step_num + 1}: REASONING HOP {step_num + 1}")

        # Query construction
        if step_num == 0:
            query_text = question
        else:
            query_text = build_followup_query(q_amr_raw, known_entities, missing_role)
            if not query_text:
                query_text = question
        print(f"  Query: {query_text}")

        # Hybrid retrieval
        query_emb = embedder.embed_texts([query_text])
        hybrid_results = triple_store.query_hybrid(query_emb[0], k=5, expand_hops=1)

        print(f"\n  Retrieval ({len(hybrid_results)} triples via FAISS + 1-hop):")
        seen_sources: set[str] = set()
        for t in hybrid_results:
            if t.source_text not in seen_sources:
                seen_sources.add(t.source_text)
                skip = " [SEEN]" if t.source_text in seen_facts else ""
                print(f"    ({t.subject}) --{t.relation}--> ({t.object})  "
                      f"conf={t.confidence:.1f}{skip}")
                print(f"      from: \"{t.source_text}\"")

        # Pick best unseen
        retrieved = "(no relevant fact found)"
        score = 0.0
        for t in hybrid_results:
            if t.source_text not in seen_facts:
                retrieved = t.source_text
                score = t.confidence
                break

        if retrieved in seen_facts or retrieved == "(no relevant fact found)":
            print(f"\n  >> No new facts — stopping.")
            break
        seen_facts.add(retrieved)
        print(f"\n  >> Selected: \"{retrieved}\"")

        # AMR slot analysis
        f_amr_raw = parse_to_amr([retrieved])[0]
        f_amr_str = linearize_amr(f_amr_raw)
        slot_analysis = build_slot_analysis(q_amr_raw, f_amr_raw)
        missing_role = find_missing_slot(q_amr_raw, f_amr_raw)
        known_entities.extend(extract_known_entities(f_amr_raw))

        print(f"  F_AMR:    {f_amr_str}")
        print(f"  Slots:    {slot_analysis}")
        print(f"  Missing:  {missing_role}")
        print(f"  Entities: {known_entities}")

        # Build prompt and call Bob
        inputs = {
            "mode": "evaluate",
            "question": question,
            "known": trace.known_summary(),
            "retrieved": retrieved,
            "score": f"{score:.3f}",
            "q_amr": q_amr_str,
            "f_amr": f_amr_str,
            "slots": slot_analysis,
        }
        prompt = bob.render_prompt(inputs)
        print(f"\n  ---- PROMPT TO BOB ----")
        for line in prompt.strip().split("\n"):
            print(f"  | {line}")
        print(f"  ---- END PROMPT ----")

        eval_out = orchestrator.call_bob("reason", inputs)

        print(f"\n  ---- BOB RESPONSE ----")
        print(f"  | Evidence:  {eval_out.get('evidence', '')}")
        print(f"  | Update:    {eval_out.get('update', '')}")
        print(f"  | Support:   {eval_out.get('support', '')}")
        print(f"  ---- END RESPONSE ----")

        evidence = eval_out.get("evidence", "")
        support = eval_out.get("support", "neutral")

        trace.steps.append({
            "query": query_text, "source": "triple_store",
            "score": score, "retrieved": retrieved,
            "evidence": evidence,
            "update": eval_out.get("update", ""),
            "support": support, "slots": slot_analysis,
        })

        # Store evidence delta
        if evidence:
            ev_amr = parse_to_amr([evidence])
            if ev_amr and ev_amr[0]:
                ev_emb = embedder.embed_texts([evidence])
                delta = triple_store.store_delta(evidence, ev_amr[0], ev_emb[0], support)
                if delta:
                    print(f"\n  >> Delta stored: {len(delta.triples)} triples "
                          f"(conf={delta.confidence})")
                else:
                    print(f"\n  >> Delta skipped (low confidence)")

        print(f"\n  Known: {trace.known_summary()}")
        print(f"  Store: {triple_store.n_triples} triples, {triple_store.n_groups} groups")

        # Decision
        if missing_role is not None:
            print(f"  >> CONTINUE (slot {missing_role} not filled)")
            continue
        if support == "strong_support":
            print(f"  >> STOP (strong support)")
            break
        if support in ("irrelevant", "weak_against"):
            print(f"  >> CONTINUE (not supportive)")
            continue
        print(f"  >> CONTINUE (searching for more evidence)")

    # ---- Final answer ----
    sep("PHASE 5: FINAL ANSWER")
    answer_inputs = {
        "mode": "answer",
        "question": question,
        "known": trace.known_summary(),
        "supports": trace.support_history(),
    }
    prompt = bob.render_prompt(answer_inputs)
    print(f"  ---- PROMPT TO BOB ----")
    for line in prompt.strip().split("\n"):
        print(f"  | {line}")
    print(f"  ---- END PROMPT ----")

    answer_out = orchestrator.call_bob("reason", answer_inputs)

    print(f"\n  ---- BOB RESPONSE ----")
    print(f"  | Answer:      {answer_out.get('answer', '')}")
    print(f"  | Calibration: {answer_out.get('calibration', '')}")
    print(f"  ---- END RESPONSE ----")

    trace.answer = answer_out.get("answer", "")
    trace.calibration = answer_out.get("calibration", "insufficient")

    # ---- Summary ----
    sep("SUMMARY")
    print(f"  Question:    {question}")
    print(f"  Hops:        {len(trace.steps)}")
    for i, s in enumerate(trace.steps):
        print(f"    [{i}] query=\"{s['query'][:50]}\"")
        print(f"        retrieved=\"{s['retrieved'][:50]}\"")
        print(f"        support={s['support']}")
    print(f"  Answer:      {trace.answer}")
    print(f"  Calibration: {trace.calibration}")
    print(f"  Store:       {triple_store.n_triples} triples "
          f"({triple_store.n_groups} groups, {len(triple_store.get_concepts())} concepts)")


def run_parallel_debug(
    question: str,
    facts: list[str],
    model,
    tokenizer,
    embedder,
) -> None:
    """Run the parallel executor with verbose output."""
    from reason.executor import ParallelExecutor
    from reason.decompose import decompose

    sep("PARALLEL EXECUTOR")
    print(f"  Question: {question}")
    print(f"  Facts: {len(facts)}")

    plan = decompose(question)
    print(f"\n{plan.summary()}")

    executor = ParallelExecutor(
        model, tokenizer, embedder,
        max_workers=4, verbose=True,
    )
    result = executor.execute(plan, facts)

    sep("RESULTS")
    print(result.summary())

    # Show per-sub-problem traces
    for sp in plan.sub_problems:
        r = result.sub_results.get(sp.id)
        if not r:
            continue
        print(f"\n  --- Sub-problem [{sp.id}]: {sp.question} ---")
        for i, step in enumerate(r.trace.steps):
            print(f"    Hop {i}: query=\"{step['query'][:50]}\"")
            print(f"            retrieved=\"{step['retrieved'][:50]}\"")
            print(f"            evidence=\"{step.get('evidence', '')[:60]}\"")
            print(f"            support={step['support']}")
        print(f"    Answer: {r.trace.answer}")
        print(f"    Calibration: {r.trace.calibration}")


# Compound test problems for parallel execution
PARALLEL_PROBLEMS = {
    "desert_compound": {
        "question": "What is the average rainfall of the Sahara and where is the Sonoran Desert located?",
        "facts": TEST_PROBLEMS["desert"]["facts"],
    },
    "tech_compound": {
        "question": "Where did TechCorp relocate their headquarters and which cache policy does MongoDB support?",
        "facts": TEST_PROBLEMS["techcorp"]["facts"] + TEST_PROBLEMS["cache"]["facts"],
    },
}


def main():
    parser = argparse.ArgumentParser(description="Debug run — full pipeline trace")
    parser.add_argument("checkpoint", nargs="?",
                        default="runs_amr_reason_bob_v3/best_weights.pt")
    parser.add_argument("--question", default=None)
    parser.add_argument("--problem", default="desert",
                        choices=list(TEST_PROBLEMS.keys()) + list(PARALLEL_PROBLEMS.keys()),
                        help="Built-in test problem")
    parser.add_argument("--parallel", action="store_true",
                        help="Use parallel executor instead of single-trace debug")
    parser.add_argument("--model-name", default="gpt2-medium")
    parser.add_argument("--lora-r", type=int, default=16)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("Loading model...")
    model, tokenizer, token_ids = create_reason_model(
        model_name=args.model_name,
        lora_r=args.lora_r,
        max_context_length=1024,
    )
    load_checkpoint(model, args.checkpoint, map_location=device)
    model.to(device)
    model.eval()
    print(f"Loaded checkpoint: {args.checkpoint}")

    base_model = get_base_model(model)
    embedder = FactEmbedder(base_model, tokenizer)
    print(f"Embedder dim: {embedder.dim}")

    if args.question:
        question = args.question
        facts = TEST_PROBLEMS["desert"]["facts"]
    elif args.problem in PARALLEL_PROBLEMS:
        problem = PARALLEL_PROBLEMS[args.problem]
        question = problem["question"]
        facts = problem["facts"]
        args.parallel = True  # auto-enable parallel for compound problems
    else:
        problem = TEST_PROBLEMS[args.problem]
        question = problem["question"]
        facts = problem["facts"]

    if args.parallel:
        run_parallel_debug(question, facts, model, tokenizer, embedder)
    else:
        run_debug(question, facts, model, tokenizer, embedder)


if __name__ == "__main__":
    main()
