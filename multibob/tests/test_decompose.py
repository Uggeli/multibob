"""Tests for reason.decompose — AMR-based question decomposition."""

import sys
sys.path.insert(0, ".")

from reason.decompose import (
    decompose, DecompositionPlan, SubProblem,
    _collect_tree_vars, _find_unknown_role_tree, _split_question_text,
)
import penman


# --- Unit tests for helpers ---

def test_collect_tree_vars():
    """Tree walk correctly separates definitions from reentrancies."""
    amr = '(a / and :op1 (c / cause-01 :ARG0 (a2 / amr-unknown) :ARG1 (c2 / crisis)) :op2 (a3 / affect-01 :ARG0 c2 :ARG1 (p / price-01)))'
    tree = penman.parse(amr)
    _, root_branches = tree.node

    # Extract op1 and op2 nodes
    ops = {}
    for role, target in root_branches:
        if role.startswith(":op"):
            ops[role] = target

    # Op1: should own c, a2, c2 — no reentrancies
    owned1, ref1 = set(), set()
    _collect_tree_vars(ops[":op1"], owned1, ref1)
    assert "c" in owned1
    assert "a2" in owned1
    assert "c2" in owned1
    assert len(ref1) == 0  # no reentrancies in op1

    # Op2: should own a3, p — references c2 (reentrancy)
    owned2, ref2 = set(), set()
    _collect_tree_vars(ops[":op2"], owned2, ref2)
    assert "a3" in owned2
    assert "p" in owned2
    assert "c2" not in owned2  # NOT owned — it's a reentrancy
    assert "c2" in ref2  # referenced via reentrancy


def test_find_unknown_role_direct():
    """Direct unknown role detection (e.g., :ARG0 amr-unknown)."""
    amr = '(c / cause-01 :ARG0 (a / amr-unknown) :ARG1 (c2 / crisis))'
    tree = penman.parse(amr)
    assert _find_unknown_role_tree(tree.node) == ":ARG0"


def test_find_unknown_role_inverse():
    """Inverse unknown via cause-01 (why questions)."""
    amr = '(f / fall-05 :ARG1 (c / city) :ARG1-of (c2 / cause-01 :ARG0 (a / amr-unknown)))'
    tree = penman.parse(amr)
    assert _find_unknown_role_tree(tree.node) == ":cause"


def test_find_unknown_role_manner():
    """Manner unknown (how questions)."""
    amr = '(w / work-09 :ARG1 (p / photosynthesis) :manner (a / amr-unknown))'
    tree = penman.parse(amr)
    assert _find_unknown_role_tree(tree.node) == ":manner"


def test_split_two_parts():
    parts = _split_question_text("A and B?", 2)
    assert parts == ["A?", "B?"]


def test_split_three_parts():
    parts = _split_question_text("A, B, and C?", 3)
    assert parts is not None
    assert len(parts) == 3


def test_split_mismatch():
    parts = _split_question_text("A and B?", 3)
    assert parts is None


# --- Integration tests (require AMR parser) ---

def test_decompose_single():
    """Single question — no decomposition."""
    plan = decompose("How does photosynthesis work?")
    assert not plan.is_decomposed
    assert len(plan.sub_problems) == 1
    assert plan.sub_problems[0].predicate == "work-09"
    assert plan.sub_problems[0].unknown_role == ":manner"
    assert plan.sub_problems[0].depends_on == []


def test_decompose_conjunction_independent():
    """Conjunction with independent sub-problems (shared entity only)."""
    plan = decompose("Who discovered penicillin and when was it first used medicinally?")
    assert plan.is_decomposed
    assert len(plan.sub_problems) == 2

    # Both should be independent
    assert plan.sub_problems[0].depends_on == []
    assert plan.sub_problems[1].depends_on == []

    # Execution order: single parallel level
    order = plan.execution_order()
    assert len(order) == 1
    assert len(order[0]) == 2


def test_decompose_conjunction_dependent():
    """Conjunction where op2 depends on op1's answer."""
    plan = decompose("What caused the 2008 financial crisis and how did it affect housing prices?")
    assert plan.is_decomposed
    assert len(plan.sub_problems) == 2

    # Op0 independent, op1 depends on op0
    assert plan.sub_problems[0].depends_on == []
    assert 0 in plan.sub_problems[1].depends_on

    # Sequential execution
    order = plan.execution_order()
    assert len(order) == 2


def test_decompose_three_parts():
    """Three-part conjunction."""
    plan = decompose("Who invented the telephone, when was it patented, and how did it change communication?")
    assert plan.is_decomposed
    assert len(plan.sub_problems) == 3


def test_execution_order_parallel():
    """All-independent sub-problems run in one parallel level."""
    plan = DecompositionPlan(
        original="test", original_amr="",
        sub_problems=[
            SubProblem(id=0, question="A?", amr="", predicate="p1", unknown_role=":ARG0"),
            SubProblem(id=1, question="B?", amr="", predicate="p2", unknown_role=":ARG1"),
        ],
    )
    order = plan.execution_order()
    assert order == [[0, 1]]


def test_execution_order_chain():
    """Sequential dependency chain."""
    plan = DecompositionPlan(
        original="test", original_amr="",
        sub_problems=[
            SubProblem(id=0, question="A?", amr="", predicate="p1", unknown_role=":ARG0"),
            SubProblem(id=1, question="B?", amr="", predicate="p2", unknown_role=":ARG1",
                       depends_on=[0]),
            SubProblem(id=2, question="C?", amr="", predicate="p3", unknown_role=":mod",
                       depends_on=[1]),
        ],
    )
    order = plan.execution_order()
    assert order == [[0], [1], [2]]


def test_pronoun_resolution():
    """Pronouns in later sub-questions should be resolved."""
    plan = decompose("Who discovered penicillin and when was it first used medicinally?")
    # "it" should be replaced with "penicillin", not left as-is
    sub1_q = plan.sub_problems[1].question.lower()
    assert "penicillin" in sub1_q


if __name__ == "__main__":
    unit_tests = [
        test_collect_tree_vars,
        test_find_unknown_role_direct,
        test_find_unknown_role_inverse,
        test_find_unknown_role_manner,
        test_split_two_parts,
        test_split_three_parts,
        test_split_mismatch,
        test_execution_order_parallel,
        test_execution_order_chain,
    ]
    integration_tests = [
        test_decompose_single,
        test_decompose_conjunction_independent,
        test_decompose_conjunction_dependent,
        test_decompose_three_parts,
        test_pronoun_resolution,
    ]

    print("Unit tests:")
    passed = 0
    for t in unit_tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")

    print(f"\nIntegration tests (loading AMR parser):")
    for t in integration_tests:
        try:
            t()
            print(f"  PASS  {t.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}")

    total = len(unit_tests) + len(integration_tests)
    print(f"\n{passed}/{total} passed")
