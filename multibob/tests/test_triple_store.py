"""Tests for core.triple_store — AMR triple extraction, FAISS + graph queries."""

import sys
sys.path.insert(0, ".")

import numpy as np
from core.triple_store import TripleStore, Triple, extract_triples, SUPPORT_CONFIDENCE

DIM = 32

# Sample AMR in Penman notation
DISCOVER_AMR = """(d / discover-01
   :ARG0 (p / person
             :name (n / name
                       :op1 "Alice"))
   :ARG1 (s / scroll
             :mod (f / fire)))"""

LIVE_AMR = """(l / live-01
   :ARG0 (p / person
             :name (n / name
                       :op1 "Bob"))
   :location (c / city
                :name (n2 / name
                          :op1 "Paris")))"""


def _random_emb(seed=0):
    rng = np.random.RandomState(seed)
    return rng.randn(DIM).astype(np.float32)


def test_extract_triples():
    triples = extract_triples(DISCOVER_AMR, "Alice discovered a fire scroll")
    subjects = [t.subject for t in triples]
    relations = [t.relation for t in triples]
    objects = [t.object for t in triples]

    assert "discover-01" in subjects
    assert ":ARG0" in relations
    assert ":ARG1" in relations
    assert "person" in objects
    assert "scroll" in objects
    # Attribute: :op1 "Alice"
    assert any(t.relation == ":op1" and t.object == "Alice" for t in triples)
    # :mod fire
    assert any(t.relation == ":mod" and t.object == "fire" for t in triples)


def test_extract_triples_bad_amr():
    triples = extract_triples("not valid amr at all", "whatever")
    assert triples == []


def test_add_and_query_similar():
    store = TripleStore(dim=DIM)
    assert store.n_triples == 0
    assert store.n_groups == 0

    emb = _random_emb(1)
    group = store.add("Alice discovered a fire scroll", DISCOVER_AMR, emb)

    assert store.n_groups == 1
    assert store.n_triples > 0
    assert group.source_text == "Alice discovered a fire scroll"
    assert len(group.triples) > 0

    # Query with the same embedding — should match
    results = store.query_similar(emb, k=1)
    assert len(results) == 1
    found_group, score = results[0]
    assert found_group.source_text == group.source_text
    assert score > 0.99  # Same vector, cosine ~ 1.0


def test_query_neighbors():
    store = TripleStore(dim=DIM)
    store.add("Alice discovered a fire scroll", DISCOVER_AMR, _random_emb(1))

    # person should be connected to discover-01 via :ARG0
    neighbors = store.query_neighbors("person")
    assert len(neighbors) > 0
    roles = [t.relation for t in neighbors]
    assert ":ARG0" in roles or ":name" in roles

    # Outgoing from discover-01
    outgoing = store.query_neighbors("discover-01", direction="outgoing")
    assert all(t.subject == "discover-01" for t in outgoing)
    assert len(outgoing) >= 2  # :ARG0 and :ARG1

    # Filter by relation
    arg0 = store.query_neighbors("discover-01", relation=":ARG0", direction="outgoing")
    assert len(arg0) == 1
    assert arg0[0].object == "person"


def test_query_hybrid():
    store = TripleStore(dim=DIM)
    store.add("Alice discovered a fire scroll", DISCOVER_AMR, _random_emb(1))
    store.add("Bob lives in Paris", LIVE_AMR, _random_emb(2))

    # Query near the discover embedding — should get discover triples
    # then expand to find connected triples (same group, so all in one hop)
    results = store.query_hybrid(_random_emb(1), k=1, expand_hops=1)
    sources = set(t.source_text for t in results)
    assert "Alice discovered a fire scroll" in sources

    # With k=2 both groups come back
    results_both = store.query_hybrid(_random_emb(1), k=2, expand_hops=0)
    sources_both = set(t.source_text for t in results_both)
    assert len(sources_both) == 2


def test_store_delta():
    store = TripleStore(dim=DIM)
    store.add("Alice discovered a fire scroll", DISCOVER_AMR, _random_emb(1))

    # Strong support — should store
    group = store.store_delta(
        evidence_text="Bob lives in Paris",
        amr_str=LIVE_AMR,
        embedding=_random_emb(2),
        support="strong_support",
    )
    assert group is not None
    assert store.n_groups == 2
    assert group.confidence == 1.0

    # Irrelevant — should NOT store
    group2 = store.store_delta(
        evidence_text="irrelevant stuff",
        amr_str=LIVE_AMR,
        embedding=_random_emb(3),
        support="irrelevant",
    )
    assert group2 is None
    assert store.n_groups == 2  # unchanged


def test_confidence_filter():
    store = TripleStore(dim=DIM)
    store.add("high confidence fact", DISCOVER_AMR, _random_emb(1), confidence=1.0)
    store.add("low confidence fact", LIVE_AMR, _random_emb(2), confidence=0.1)

    # Query all
    all_results = store.query_similar(_random_emb(1), k=5, min_confidence=0.0)
    assert len(all_results) == 2

    # Filter low confidence
    high_only = store.query_similar(_random_emb(1), k=5, min_confidence=0.5)
    assert len(high_only) == 1
    assert high_only[0][0].confidence == 1.0


def test_get_concepts():
    store = TripleStore(dim=DIM)
    store.add("Alice discovered a fire scroll", DISCOVER_AMR, _random_emb(1))
    concepts = store.get_concepts()
    assert "discover-01" in concepts
    assert "person" in concepts
    assert "scroll" in concepts
    assert "fire" in concepts


def test_clear():
    store = TripleStore(dim=DIM)
    store.add("Alice discovered a fire scroll", DISCOVER_AMR, _random_emb(1))
    assert store.n_triples > 0
    store.clear()
    assert store.n_triples == 0
    assert store.n_groups == 0
    assert store.index.ntotal == 0


def test_graph_cross_group_expansion():
    """Two facts sharing a concept should be linked via graph edges."""
    # Both mention "person" — graph expansion should connect them
    amr_a = '(g / give-01 :ARG0 (p / person) :ARG1 (b / book))'
    amr_b = '(s / see-01 :ARG0 (p / person) :ARG1 (c / cat))'

    store = TripleStore(dim=DIM)
    store.add("A person gave a book", amr_a, _random_emb(10))
    store.add("A person saw a cat", amr_b, _random_emb(20))

    # FAISS k=1 near group A, then expand 1 hop via "person" → finds group B
    results = store.query_hybrid(_random_emb(10), k=1, expand_hops=1)
    sources = set(t.source_text for t in results)
    assert "A person gave a book" in sources
    assert "A person saw a cat" in sources


if __name__ == "__main__":
    tests = [
        test_extract_triples,
        test_extract_triples_bad_amr,
        test_add_and_query_similar,
        test_query_neighbors,
        test_query_hybrid,
        test_store_delta,
        test_confidence_filter,
        test_get_concepts,
        test_clear,
        test_graph_cross_group_expansion,
    ]
    passed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")
    print(f"\n{passed}/{len(tests)} passed")
