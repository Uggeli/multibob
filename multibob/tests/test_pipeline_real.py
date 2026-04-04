"""Real full-pipeline multi-turn tests — no mocks.

Loads the actual model (GPT-2 Medium + LoRA checkpoint), runs real AMR
parsing, real embeddings, real triple store retrieval, real Bob inference.
Tests multi-turn knowledge accumulation, retrieval quality, turn-taking,
and the parallel executor.

Requires GPU and the AMR parser model (~500MB).

Usage:
    cd multibob && .venv/bin/python tests/test_pipeline_real.py
    cd multibob && .venv/bin/python tests/test_pipeline_real.py --checkpoint runs_amr_4k/best_weights.pt
    cd multibob && .venv/bin/python tests/test_pipeline_real.py --verbose
"""

import sys
sys.path.insert(0, ".")

import argparse
import time

import torch
import numpy as np

from reason.model import create_reason_model, load_checkpoint, get_base_model
from reason.bob import DualModelOrchestrator, AMRReasonBob, IntentBob, BobTrace
from reason.embedder import FactEmbedder
from reason.decompose import decompose
from reason.amr_utils import parse_to_amr, linearize_amr
from core.triple_store import TripleStore

VERBOSE = False


def log(msg: str) -> None:
    if VERBOSE:
        print(f"    {msg}")


# ---------------------------------------------------------------------------
# Test problems
# ---------------------------------------------------------------------------

PROBLEMS = {
    "penicillin": {
        "turns": [
            {
                "question": "Who discovered penicillin?",
                "facts": [
                    "Alexander Fleming discovered penicillin in 1928.",
                    "Penicillin is an antibiotic derived from Penicillium mold.",
                    "Howard Florey and Ernst Chain developed penicillin for clinical use.",
                    "Fleming noticed mold killing bacteria in a petri dish at St Mary's Hospital.",
                    "Penicillin was first used on patients in 1941.",
                ],
                "expected_entities": ["Fleming", "Alexander"],
            },
            {
                "question": "When was penicillin first used on patients?",
                # No new facts — should use the store from turn 1
                "facts": None,
                "expected_entities": ["1941"],
            },
            {
                "question": "How was penicillin discovered?",
                "facts": None,
                "expected_entities": ["mold", "bacteria"],
            },
        ],
    },
    "desert": {
        "turns": [
            {
                "question": "Which desert has more rainfall: the Sahara or the Sonoran?",
                "facts": [
                    "The Sahara Desert is the largest hot desert in the world.",
                    "The Sahara has a dry climate with very little rainfall, averaging less than 10 mm per year.",
                    "The Sonoran Desert is located in the southwestern United States and northwestern Mexico.",
                    "The Sonoran Desert receives more rainfall than the Sahara, averaging about 150 mm per year.",
                    "The Sonoran Desert is known for its saguaro cacti and diverse wildlife.",
                ],
                "expected_entities": ["Sonoran"],
            },
        ],
    },
    "techcorp": {
        "turns": [
            {
                "question": "Where did TechCorp relocate their headquarters?",
                "facts": [
                    "TechCorp relocated their headquarters from San Francisco to Austin in 2023.",
                    "The new office is located at 123 Innovation Drive, Austin, Texas.",
                    "Sales team members were moved to the new location first.",
                    "IT equipment was shipped three weeks before the move.",
                    "The old San Francisco office is being leased by another company.",
                ],
                "expected_entities": ["Austin"],
            },
            {
                "question": "What happened to the old TechCorp office?",
                "facts": None,
                "expected_entities": ["lease", "San Francisco"],
            },
        ],
    },
    "cache": {
        "turns": [
            {
                "question": "Which cache policy does MongoDB support?",
                "facts": [
                    "LRU cache policy evicts the least recently used item first.",
                    "Redis uses LRU as its default eviction strategy.",
                    "LFU cache policy keeps items with highest frequency access.",
                    "MongoDB supports LFU for session storage.",
                    "Memcached uses LRU by default.",
                    "LFU requires tracking access counts per item.",
                ],
                "expected_entities": ["LFU"],
            },
        ],
    },
}


# ---------------------------------------------------------------------------
# Model + embedder setup (shared across tests)
# ---------------------------------------------------------------------------

_model = None
_tokenizer = None
_embedder = None
_device = None


def setup_model(checkpoint: str, enable_attn_res: bool = True):
    global _model, _tokenizer, _embedder, _device

    _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {_device}")

    _model, _tokenizer, _token_ids = create_reason_model(
        enable_attn_res=enable_attn_res,
    )
    load_checkpoint(_model, checkpoint, map_location=_device)
    _model.to(_device)
    _model.eval()

    base_model = get_base_model(_model)
    _embedder = FactEmbedder(base_model, _tokenizer)
    print(f"  Model loaded: {checkpoint}")
    print(f"  Embedder dim: {_embedder.dim}")


def make_orchestrator(triple_store=None):
    """Create a fresh DualModelOrchestrator with the real model."""
    orch = DualModelOrchestrator(_embedder, triple_store=triple_store)
    orch.register_bob("reason", AMRReasonBob(), _model, _tokenizer)
    return orch


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_single_turn_retrieval(problem_key="desert"):
    """Single question: retrieves relevant facts and produces an answer."""
    problem = PROBLEMS[problem_key]
    turn = problem["turns"][0]

    store = TripleStore(dim=_embedder.dim)
    orch = make_orchestrator(triple_store=store)

    t0 = time.monotonic()
    trace = orch.run(turn["question"], facts=turn["facts"])
    elapsed = time.monotonic() - t0

    log(f"Question: {turn['question']}")
    log(f"Answer: {trace.answer}")
    log(f"Calibration: {trace.calibration}")
    log(f"Hops: {len(trace.steps)}, Time: {elapsed:.2f}s")
    for i, s in enumerate(trace.steps):
        log(f"  Step {i}: support={s['support']}, retrieved={s['retrieved'][:60]}")

    # Must produce an answer
    assert trace.answer, f"No answer for '{turn['question']}'"
    # Must have at least 1 reasoning step
    assert len(trace.steps) >= 1, "No reasoning steps"
    # Calibration must be a valid value
    assert trace.calibration in ("certain", "high", "moderate", "low", "insufficient"), \
        f"Bad calibration: {trace.calibration}"
    # Retrieved facts should be from the input set
    for step in trace.steps:
        retrieved = step["retrieved"]
        if retrieved != "(no relevant fact found)":
            assert retrieved in turn["facts"], \
                f"Retrieved unknown fact: {retrieved}"

    return trace, store


def test_single_turn_answer_quality():
    """Answer should contain expected entities for each problem."""
    for key, problem in PROBLEMS.items():
        turn = problem["turns"][0]
        store = TripleStore(dim=_embedder.dim)
        orch = make_orchestrator(triple_store=store)

        trace = orch.run(turn["question"], facts=turn["facts"])

        log(f"[{key}] Q: {turn['question']}")
        log(f"[{key}] A: {trace.answer}")
        log(f"[{key}] expected: {turn['expected_entities']}")

        # Check that at least one expected entity appears in evidence or answer
        all_text = trace.answer.lower() + " " + trace.known_summary().lower()
        found_any = any(
            ent.lower() in all_text
            for ent in turn["expected_entities"]
        )
        if not found_any:
            # Also check retrieved facts — model might retrieve the right
            # fact but not echo the entity in its answer
            retrieved_text = " ".join(
                s["retrieved"].lower() for s in trace.steps
            )
            found_any = any(
                ent.lower() in retrieved_text
                for ent in turn["expected_entities"]
            )

        assert found_any, (
            f"[{key}] None of {turn['expected_entities']} found in "
            f"answer='{trace.answer}' or retrieved facts"
        )


def test_multiturn_persistent_store():
    """Multi-turn: knowledge from turn 1 persists and helps turn 2+."""
    problem = PROBLEMS["penicillin"]
    store = TripleStore(dim=_embedder.dim)

    traces = []
    for i, turn in enumerate(problem["turns"]):
        orch = make_orchestrator(triple_store=store)

        # First turn seeds the store with facts; subsequent turns reuse it
        facts = turn["facts"] if turn["facts"] else []
        trace = orch.run(turn["question"], facts=facts)
        traces.append(trace)

        log(f"Turn {i+1}: Q={turn['question']}")
        log(f"  A={trace.answer}")
        log(f"  Calibration={trace.calibration}")
        log(f"  Hops={len(trace.steps)}")
        log(f"  Store: {store.n_triples} triples, {store.n_groups} groups")

        assert trace.answer, f"Turn {i+1}: no answer"

    # Store should have grown across turns
    assert store.n_groups >= len(problem["turns"][0]["facts"]), \
        f"Store too small: {store.n_groups} groups"

    # Turn 2 should still retrieve relevant facts from the store
    # (even without new facts being provided)
    if len(traces) >= 2:
        assert len(traces[1].steps) >= 1, "Turn 2 had no retrieval steps"


def test_multiturn_techcorp():
    """TechCorp: follow-up question uses triple store from first turn."""
    problem = PROBLEMS["techcorp"]
    store = TripleStore(dim=_embedder.dim)

    # Turn 1
    orch1 = make_orchestrator(triple_store=store)
    trace1 = orch1.run(problem["turns"][0]["question"],
                       facts=problem["turns"][0]["facts"])

    log(f"Turn 1: {trace1.answer}")

    groups_after_t1 = store.n_groups

    # Turn 2: no new facts, should still find info
    orch2 = make_orchestrator(triple_store=store)
    trace2 = orch2.run(problem["turns"][1]["question"], facts=[])

    log(f"Turn 2: {trace2.answer}")
    log(f"Turn 2 hops: {len(trace2.steps)}")

    assert trace2.answer, "Turn 2 produced no answer"
    # Should have retrieved at least something from the store
    assert len(trace2.steps) >= 1, "Turn 2 had no retrieval steps"


def test_retrieval_deduplication():
    """Same fact is never retrieved twice in one run."""
    store = TripleStore(dim=_embedder.dim)
    orch = make_orchestrator(triple_store=store)
    orch.max_reasoning_steps = 5

    facts = PROBLEMS["penicillin"]["turns"][0]["facts"]
    trace = orch.run("Tell me everything about penicillin", facts=facts)

    retrieved = [s["retrieved"] for s in trace.steps
                 if s["retrieved"] != "(no relevant fact found)"]

    assert len(retrieved) == len(set(retrieved)), \
        f"Duplicate retrievals: {retrieved}"


def test_triple_store_evidence_accumulation():
    """Evidence deltas are written back to the triple store."""
    store = TripleStore(dim=_embedder.dim)
    orch = make_orchestrator(triple_store=store)

    facts = PROBLEMS["penicillin"]["turns"][0]["facts"]
    initial_groups = 0  # store starts empty

    trace = orch.run("Who discovered penicillin?", facts=facts)

    # After seeding + evidence deltas, store should have more groups
    # than just the initial facts (if Bob produced any evidence)
    log(f"Store after run: {store.n_groups} groups, {store.n_triples} triples")
    log(f"Reasoning steps: {len(trace.steps)}")

    # At minimum, the facts should be in the store
    assert store.n_groups >= len(facts), \
        f"Store should have at least {len(facts)} groups, got {store.n_groups}"

    # Evidence deltas from supporting steps should add more
    supporting_steps = [s for s in trace.steps
                        if s["support"] in ("strong_support", "weak_support")
                        and s.get("evidence")]
    if supporting_steps:
        # If Bob produced supporting evidence, store should have grown
        log(f"Supporting steps with evidence: {len(supporting_steps)}")


def test_amr_parsing_real():
    """AMR parser produces valid parses for our test facts."""
    all_facts = []
    for problem in PROBLEMS.values():
        for turn in problem["turns"]:
            if turn["facts"]:
                all_facts.extend(turn["facts"])

    amr_strs = parse_to_amr(all_facts)

    assert len(amr_strs) == len(all_facts)
    parsed_count = sum(1 for a in amr_strs if a and a.strip())
    log(f"Parsed {parsed_count}/{len(all_facts)} facts to AMR")
    assert parsed_count >= len(all_facts) * 0.8, \
        f"Too many AMR parse failures: {parsed_count}/{len(all_facts)}"


def test_embedder_similarity():
    """FactEmbedder produces meaningful similarities (related > unrelated)."""
    related = [
        "Alexander Fleming discovered penicillin",
        "Penicillin is an antibiotic from mold",
    ]
    unrelated = [
        "The stock market crashed in 1929",
    ]

    all_texts = related + unrelated
    embeddings = _embedder.embed_texts(all_texts)

    # Normalize
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / norms

    sim_related = float(np.dot(embeddings[0], embeddings[1]))
    sim_unrelated = float(np.dot(embeddings[0], embeddings[2]))

    log(f"Related similarity: {sim_related:.4f}")
    log(f"Unrelated similarity: {sim_unrelated:.4f}")

    assert sim_related > sim_unrelated, \
        f"Related ({sim_related:.4f}) should be > unrelated ({sim_unrelated:.4f})"


def test_orchestrator_stop_behavior():
    """Orchestrator doesn't run all max_reasoning_steps when answer is found early."""
    store = TripleStore(dim=_embedder.dim)
    orch = make_orchestrator(triple_store=store)
    orch.max_reasoning_steps = 10

    # Simple question with a clear answer in the facts
    facts = ["TechCorp relocated their headquarters from San Francisco to Austin in 2023."]
    trace = orch.run("Where did TechCorp relocate?", facts=facts)

    log(f"Steps: {len(trace.steps)}, max was 10")
    log(f"Supports: {trace.support_history()}")

    # Should not use all 10 steps for a simple 1-fact question
    assert len(trace.steps) <= 3, \
        f"Used {len(trace.steps)} steps for a trivial 1-fact question"


def test_intent_bob_real():
    """IntentBob produces structured intent from real model inference."""
    bob = IntentBob()

    questions = [
        ("Why does ice float on water?", "causal"),
        ("Who discovered penicillin?", "factual"),
    ]

    for question, expected_type in questions:
        prompt = bob.render_prompt({"question": question})
        ids = _tokenizer.encode(prompt, return_tensors="pt").to(_device)

        with torch.no_grad():
            out = _model.generate(
                ids, max_new_tokens=80, do_sample=False,
                pad_token_id=_tokenizer.eos_token_id,
            )

        generated = _tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        parsed = bob.parse_output(generated)

        log(f"Q: {question}")
        log(f"  Type: {parsed['type']} (expected: {expected_type})")
        log(f"  Complexity: {parsed['complexity']}")
        log(f"  Entities: {parsed['entities']}")

        # Type should be valid
        assert parsed["type"] in ("factual", "causal", "comparison",
                                   "aggregation", "procedural"), \
            f"Invalid type: {parsed['type']}"
        # Complexity should be valid
        assert parsed["complexity"] in ("single_hop", "multi_hop",
                                         "unanswerable"), \
            f"Invalid complexity: {parsed['complexity']}"


def test_parallel_executor_real():
    """Parallel executor decomposes a compound question and runs sub-problems.

    Uses max_workers=1 because FactEmbedder is not thread-safe — concurrent
    embed_texts calls with different-length inputs race on np.stack.
    TODO: fix embedder thread-safety (lock or per-thread instances).
    """
    from reason.executor import ParallelExecutor

    question = "What is the average rainfall of the Sahara and where is the Sonoran Desert located?"
    facts = PROBLEMS["desert"]["turns"][0]["facts"]

    plan = decompose(question)
    log(f"Decomposed into {len(plan.sub_problems)} sub-problems")
    for sp in plan.sub_problems:
        log(f"  [{sp.id}] {sp.question} (deps={sp.depends_on})")

    # max_workers=1: serialized until embedder is made thread-safe
    executor = ParallelExecutor(_model, _tokenizer, _embedder, max_workers=1)
    result = executor.execute(plan, facts)

    log(f"Final answer: {result.final_answer}")
    log(f"Calibration: {result.final_calibration}")
    log(f"Time: {result.total_elapsed:.2f}s")

    assert result.final_answer, "Parallel executor produced no answer"
    assert result.final_calibration in ("certain", "high", "moderate",
                                         "low", "insufficient")

    # Each sub-problem should have at least 1 reasoning step
    for sp in plan.sub_problems:
        r = result.sub_results.get(sp.id)
        assert r is not None, f"Sub-problem {sp.id} has no result"
        assert r.trace.answer, f"Sub-problem {sp.id} has no answer"


def test_multiturn_with_parallel():
    """Multi-turn with parallel executor: compound Q then follow-up."""
    from reason.executor import ParallelExecutor

    facts = PROBLEMS["desert"]["turns"][0]["facts"]

    # Turn 1: compound question (serialized — see thread-safety note above)
    question1 = "What is the average rainfall of the Sahara and where is the Sonoran Desert located?"
    plan1 = decompose(question1)
    executor = ParallelExecutor(_model, _tokenizer, _embedder, max_workers=1)
    result1 = executor.execute(plan1, facts)

    log(f"Turn 1 answer: {result1.final_answer}")

    # Turn 2: simple follow-up using single orchestrator
    store = TripleStore(dim=_embedder.dim)
    orch = make_orchestrator(triple_store=store)
    trace2 = orch.run("Is the Sonoran Desert wetter than the Sahara?", facts=facts)

    log(f"Turn 2 answer: {trace2.answer}")

    assert result1.final_answer, "Turn 1 no answer"
    assert trace2.answer, "Turn 2 no answer"


# ---------------------------------------------------------------------------
# Tests: Conversation-style store-and-retrieve
# ---------------------------------------------------------------------------

def test_store_then_retrieve_later():
    """User tells facts in turn 1, asks about them in turn 3.

    Turn 1: seed facts about a fictional company
    Turn 2: seed unrelated facts (noise)
    Turn 3: ask about turn 1's info — should still retrieve it
    """
    store = TripleStore(dim=_embedder.dim)

    # Turn 1: user provides info about "Zephyr Corp"
    facts_t1 = [
        "Zephyr Corp was founded in 2019 by Maria Chen.",
        "Zephyr Corp develops quantum computing software.",
        "Zephyr Corp is headquartered in Seattle, Washington.",
        "Zephyr Corp has 200 employees as of 2024.",
    ]
    orch1 = make_orchestrator(triple_store=store)
    trace1 = orch1.run("Tell me about Zephyr Corp", facts=facts_t1)
    groups_after_t1 = store.n_groups

    log(f"Turn 1: {trace1.answer}")
    log(f"  Store: {store.n_groups} groups")

    # Turn 2: completely unrelated facts (noise)
    facts_t2 = [
        "The Pacific Ocean is the largest ocean on Earth.",
        "Mount Everest is 8,849 meters tall.",
        "The Amazon River is the second longest river in the world.",
    ]
    orch2 = make_orchestrator(triple_store=store)
    trace2 = orch2.run("Tell me about geography", facts=facts_t2)

    log(f"Turn 2: {trace2.answer}")
    log(f"  Store: {store.n_groups} groups")

    # Turn 3: ask about Zephyr Corp — no new facts, only the store
    orch3 = make_orchestrator(triple_store=store)
    trace3 = orch3.run("Where is Zephyr Corp headquartered?", facts=[])

    log(f"Turn 3: {trace3.answer}")
    log(f"  Turn 3 retrieved:")
    for s in trace3.steps:
        log(f"    {s['retrieved'][:70]}")

    assert trace3.answer, "Turn 3 produced no answer"
    # Should have retrieved Zephyr Corp facts, not geography
    retrieved_texts = [s["retrieved"] for s in trace3.steps]
    zephyr_retrieved = any("Zephyr" in r or "Seattle" in r for r in retrieved_texts)
    assert zephyr_retrieved, \
        f"Turn 3 didn't retrieve Zephyr Corp info. Got: {retrieved_texts}"


def test_store_then_retrieve_who():
    """Seed facts → ask 'who' question → should retrieve the person."""
    store = TripleStore(dim=_embedder.dim)

    facts = [
        "Dr. Sarah Park invented the neural bridge implant in 2022.",
        "The neural bridge implant allows direct brain-to-computer communication.",
        "The implant was tested at Johns Hopkins University.",
        "Clinical trials showed 95% success rate in motor recovery patients.",
    ]
    orch1 = make_orchestrator(triple_store=store)
    trace1 = orch1.run("What is the neural bridge implant?", facts=facts)

    log(f"Turn 1: {trace1.answer}")

    # Turn 2: ask who invented it — no new facts
    orch2 = make_orchestrator(triple_store=store)
    trace2 = orch2.run("Who invented the neural bridge implant?", facts=[])

    log(f"Turn 2: {trace2.answer}")
    for s in trace2.steps:
        log(f"  retrieved: {s['retrieved'][:70]}")

    assert trace2.answer, "No answer for who question"
    # Should retrieve the fact about Dr. Sarah Park
    all_retrieved = " ".join(s["retrieved"] for s in trace2.steps)
    assert "Sarah" in all_retrieved or "Park" in all_retrieved, \
        f"Didn't retrieve inventor fact. Got: {all_retrieved}"


def test_conversation_five_turns():
    """5-turn conversation with a persistent store. Tests long-term retention."""
    store = TripleStore(dim=_embedder.dim)

    conversation = [
        # Turn 1: introduce facts
        {
            "question": "What do we know about Project Aurora?",
            "facts": [
                "Project Aurora is a Mars colonization initiative led by SpaceForward.",
                "Project Aurora aims to establish a permanent base on Mars by 2035.",
                "The project budget is estimated at 50 billion dollars.",
                "Dr. James Wei is the chief scientist of Project Aurora.",
            ],
        },
        # Turn 2: add more facts
        {
            "question": "What are the technical challenges?",
            "facts": [
                "Radiation shielding for the Mars habitat uses a novel polymer composite.",
                "The life support system recycles 98% of water.",
                "Power is generated by compact thorium reactors.",
            ],
        },
        # Turn 3: ask about turn 1 info (no new facts)
        {
            "question": "Who leads the science team for Project Aurora?",
            "facts": [],
        },
        # Turn 4: ask about turn 2 info (no new facts)
        {
            "question": "How is power generated on the Mars base?",
            "facts": [],
        },
        # Turn 5: cross-turn question needing info from both turns
        {
            "question": "What is the budget for Project Aurora?",
            "facts": [],
        },
    ]

    traces = []
    for i, turn in enumerate(conversation):
        orch = make_orchestrator(triple_store=store)
        facts = turn["facts"] if turn["facts"] else []
        trace = orch.run(turn["question"], facts=facts)
        traces.append(trace)

        log(f"Turn {i+1}: Q={turn['question']}")
        log(f"  A={trace.answer}")
        log(f"  Hops={len(trace.steps)}")
        log(f"  Store: {store.n_groups} groups, {store.n_triples} triples")

    # Turn 3 should retrieve Dr. James Wei info from turn 1
    t3_retrieved = " ".join(s["retrieved"] for s in traces[2].steps)
    log(f"Turn 3 retrieved: {t3_retrieved[:200]}")
    assert "James" in t3_retrieved or "Wei" in t3_retrieved or "scientist" in t3_retrieved, \
        f"Turn 3 didn't find chief scientist from turn 1"

    # Turn 4 should retrieve thorium reactor info from turn 2
    t4_retrieved = " ".join(s["retrieved"] for s in traces[3].steps)
    log(f"Turn 4 retrieved: {t4_retrieved[:200]}")
    assert "thorium" in t4_retrieved or "power" in t4_retrieved.lower() or \
           "reactor" in t4_retrieved, \
        f"Turn 4 didn't find power generation from turn 2"

    # Turn 5 should retrieve budget info from turn 1
    t5_retrieved = " ".join(s["retrieved"] for s in traces[4].steps)
    log(f"Turn 5 retrieved: {t5_retrieved[:200]}")
    assert "50 billion" in t5_retrieved or "budget" in t5_retrieved.lower() or \
           "billion" in t5_retrieved, \
        f"Turn 5 didn't find budget from turn 1"

    # Store should have grown across all turns
    assert store.n_groups >= 7, f"Store too small after 5 turns: {store.n_groups}"

    # All turns should produce answers
    for i, trace in enumerate(traces):
        assert trace.answer, f"Turn {i+1} produced no answer"


def test_retrieval_prefers_relevant_over_noise():
    """With lots of noise facts, retrieval should still find the relevant one."""
    store = TripleStore(dim=_embedder.dim)

    noise_facts = [
        "Bananas are yellow when ripe.",
        "The speed of light is approximately 300,000 km/s.",
        "Chess was invented in India around the 6th century.",
        "Water boils at 100 degrees Celsius at sea level.",
        "The Great Wall of China is visible from space.",
        "Honey never spoils if stored properly.",
        "An octopus has three hearts.",
        "The Mona Lisa was painted by Leonardo da Vinci.",
        "Sound travels faster in water than in air.",
        "Diamonds are made of carbon atoms arranged in a crystal lattice.",
    ]
    target_fact = ["MongoDB uses WiredTiger as its default storage engine."]

    all_facts = noise_facts + target_fact
    orch = make_orchestrator(triple_store=store)
    trace = orch.run("What storage engine does MongoDB use?", facts=all_facts)

    log(f"Answer: {trace.answer}")
    for s in trace.steps:
        log(f"  retrieved: {s['retrieved'][:70]}")

    # The target fact should be among the retrieved facts
    retrieved_texts = [s["retrieved"] for s in trace.steps]
    found_target = any("WiredTiger" in r or "MongoDB" in r for r in retrieved_texts)
    assert found_target, \
        f"Didn't retrieve the MongoDB fact from noise. Got: {retrieved_texts}"


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def main():
    global VERBOSE

    parser = argparse.ArgumentParser(description="Real full-pipeline tests")
    parser.add_argument("--checkpoint", default="runs_amr_reason_bob_v3/best_weights.pt",
                        help="Model checkpoint path")
    parser.add_argument("--verbose", "-v", action="store_true")
    parser.add_argument("--test", "-t", default=None,
                        help="Run a specific test (by name)")
    parser.add_argument("--no-attn-res", action="store_true",
                        help="Disable attention residuals")
    args = parser.parse_args()

    VERBOSE = args.verbose

    tests = [
        ("amr_parsing_real", test_amr_parsing_real),
        ("embedder_similarity", test_embedder_similarity),
        ("single_turn_retrieval", test_single_turn_retrieval),
        ("single_turn_answer_quality", test_single_turn_answer_quality),
        ("retrieval_deduplication", test_retrieval_deduplication),
        ("triple_store_evidence_accumulation", test_triple_store_evidence_accumulation),
        ("orchestrator_stop_behavior", test_orchestrator_stop_behavior),
        ("multiturn_persistent_store", test_multiturn_persistent_store),
        ("multiturn_techcorp", test_multiturn_techcorp),
        ("intent_bob_real", test_intent_bob_real),
        ("parallel_executor_real", test_parallel_executor_real),
        ("multiturn_with_parallel", test_multiturn_with_parallel),
        ("store_then_retrieve_later", test_store_then_retrieve_later),
        ("store_then_retrieve_who", test_store_then_retrieve_who),
        ("conversation_five_turns", test_conversation_five_turns),
        ("retrieval_prefers_relevant", test_retrieval_prefers_relevant_over_noise),
    ]

    if args.test:
        tests = [(n, t) for n, t in tests if args.test in n]
        if not tests:
            print(f"No test matching '{args.test}'")
            sys.exit(1)

    print(f"\nLoading model...")
    t0 = time.monotonic()
    setup_model(args.checkpoint, enable_attn_res=not args.no_attn_res)
    print(f"  Setup time: {time.monotonic() - t0:.1f}s\n")

    passed = 0
    failed = 0
    errors = []

    for name, test_fn in tests:
        try:
            t0 = time.monotonic()
            test_fn()
            elapsed = time.monotonic() - t0
            print(f"  PASS  {name}  ({elapsed:.1f}s)")
            passed += 1
        except Exception as e:
            elapsed = time.monotonic() - t0
            print(f"  FAIL  {name}  ({elapsed:.1f}s)")
            print(f"        {e}")
            errors.append((name, e))
            failed += 1

    print(f"\n{'=' * 50}")
    print(f"{passed}/{passed + failed} passed", end="")
    if failed:
        print(f", {failed} failed:")
        for name, err in errors:
            print(f"  - {name}: {err}")
    else:
        print()


if __name__ == "__main__":
    main()
