"""Tests for reason.executor — parallel sub-problem execution."""

import sys
sys.path.insert(0, ".")

from reason.executor import ParallelExecutor, ExecutionResult, SubResult
from reason.decompose import DecompositionPlan, SubProblem
from reason.bob import BobTrace


def test_execution_result_single():
    """Single sub-problem result passes through."""
    trace = BobTrace(question="test?")
    trace.answer = "42"
    trace.calibration = "certain"

    plan = DecompositionPlan(
        original="test?", original_amr="",
        sub_problems=[SubProblem(id=0, question="test?", amr="",
                                 predicate="p", unknown_role=":ARG0")],
    )
    result = ExecutionResult(
        plan=plan,
        sub_results={0: SubResult(sub_problem=plan.sub_problems[0],
                                  trace=trace, elapsed=1.0, n_triples=10)},
        total_elapsed=1.0,
    )
    assert result.final_answer == "42"
    assert result.final_calibration == "certain"


def test_execution_result_multi():
    """Multiple sub-problem answers are concatenated."""
    traces = {}
    for i, (ans, cal) in enumerate([("Paris", "certain"), ("French", "high")]):
        t = BobTrace(question=f"q{i}")
        t.answer = ans
        t.calibration = cal
        traces[i] = t

    plan = DecompositionPlan(
        original="test?", original_amr="",
        sub_problems=[
            SubProblem(id=0, question="q0?", amr="", predicate="p", unknown_role=":ARG0"),
            SubProblem(id=1, question="q1?", amr="", predicate="p", unknown_role=":ARG1"),
        ],
    )
    result = ExecutionResult(
        plan=plan,
        sub_results={
            i: SubResult(sub_problem=plan.sub_problems[i],
                         trace=traces[i], elapsed=1.0, n_triples=5)
            for i in range(2)
        },
        total_elapsed=1.5,
    )
    assert "Paris" in result.final_answer
    assert "French" in result.final_answer
    # Conservative calibration = worst
    assert result.final_calibration == "high"


def test_calibration_worst_case():
    """Final calibration is the worst across sub-problems."""
    plan = DecompositionPlan(
        original="test?", original_amr="",
        sub_problems=[
            SubProblem(id=0, question="q0", amr="", predicate="p", unknown_role=""),
            SubProblem(id=1, question="q1", amr="", predicate="p", unknown_role=""),
        ],
    )
    results = {}
    for i, cal in enumerate(["certain", "insufficient"]):
        t = BobTrace(question=f"q{i}")
        t.answer = f"a{i}"
        t.calibration = cal
        results[i] = SubResult(
            sub_problem=plan.sub_problems[i],
            trace=t, elapsed=0.5, n_triples=0,
        )
    result = ExecutionResult(plan=plan, sub_results=results, total_elapsed=1.0)
    assert result.final_calibration == "insufficient"


def test_summary_format():
    """Summary contains key information."""
    trace = BobTrace(question="test?")
    trace.answer = "answer"
    trace.calibration = "high"
    plan = DecompositionPlan(
        original="test question?", original_amr="",
        sub_problems=[SubProblem(id=0, question="test?", amr="",
                                 predicate="p", unknown_role=":ARG0")],
    )
    result = ExecutionResult(
        plan=plan,
        sub_results={0: SubResult(sub_problem=plan.sub_problems[0],
                                  trace=trace, elapsed=2.5, n_triples=42)},
        total_elapsed=2.5,
    )
    summary = result.summary()
    assert "test question?" in summary
    assert "answer" in summary
    assert "2.5" in summary


if __name__ == "__main__":
    tests = [
        test_execution_result_single,
        test_execution_result_multi,
        test_calibration_worst_case,
        test_summary_format,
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
