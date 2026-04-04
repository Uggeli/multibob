"""Integration test: AMR ReasonBob v2 — no QueryBob, orchestrator builds queries from AMR."""

import torch
from reason.model import create_reason_model, load_checkpoint
from reason.bob import DualModelOrchestrator, AMRReasonBob
from reason.embedder import APIEmbedder


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("\nLoading GPT-2 Medium (AMR ReasonBob v2)...")
    reason_model, reason_tok, _ = create_reason_model(
        model_name="gpt2-medium", lora_r=16,
    )
    load_checkpoint(reason_model, "runs_amr_reason_bob_v2/best_weights.pt")
    reason_model.to(device)
    reason_model.eval()

    embedder = APIEmbedder(model="nomic-embed-text-v1.5")
    print(f"Embedder dim: {embedder.dim}")

    orch = DualModelOrchestrator(embedder)
    orch.register_bob("reason", AMRReasonBob(), reason_model, reason_tok)

    # --- Test 1: Single-hop factual ---
    print("\n" + "=" * 60)
    print("TEST 1: Single-hop factual (MongoDB)")
    print("=" * 60)
    trace1 = orch.run("What type of database is MongoDB?", facts=[
        "MongoDB is a document-oriented NoSQL database.",
        "Python was created by Guido van Rossum.",
        "TCP uses a three-way handshake for connection.",
        "REST APIs use HTTP methods like GET, POST, PUT, DELETE.",
        "SQL databases use structured query language for data manipulation.",
    ])
    print_trace(trace1)

    # --- Test 2: Multi-hop (Fire Scroll) — KEY TEST ---
    print("\n" + "=" * 60)
    print("TEST 2: Multi-hop (Fire Scroll) — KEY TEST")
    print("=" * 60)
    trace2 = orch.run("Who discovered the Fire Scroll?", facts=[
        "The Fire Scroll was discovered in the Ashenvale ruins in 1847.",
        "Professor Helena Ashworth led the 1847 Ashenvale expedition.",
        "The Ashenvale ruins are located in northern Wales.",
        "The Fire Scroll contains ancient druidic incantations.",
        "Helena Ashworth was a professor of archaeology at Oxford.",
    ])
    print_trace(trace2)

    # --- Test 3: Unanswerable ---
    print("\n" + "=" * 60)
    print("TEST 3: Unanswerable")
    print("=" * 60)
    trace3 = orch.run("What is the population of Mars?", facts=[
        "The Eiffel Tower is 330 meters tall.",
        "Paris is the capital of France.",
        "The Louvre Museum houses the Mona Lisa.",
    ])
    print_trace(trace3)


def print_trace(trace):
    print(f"\nQuestion: {trace.question}")
    print(f"Steps: {len(trace.steps)}")
    for i, step in enumerate(trace.steps):
        print(f"\n  Step {i}:")
        print(f"    Query:     {step.get('query', '')}")
        print(f"    Score:     {step.get('score', 0):.3f}")
        print(f"    Retrieved: {step.get('retrieved', '')[:80]}...")
        print(f"    Slots:     {step.get('slots', '')}")
        print(f"    Evidence:  {step.get('evidence', '')[:100]}")
        print(f"    Update:    {step.get('update', '')[:100]}")
        print(f"    Support:   {step.get('support', '')}")
    print(f"\nAnswer: {trace.answer}")
    print(f"Calibration: {trace.calibration}")


if __name__ == "__main__":
    main()
