"""Parallel executor — DAG-based dispatch of sub-problems to worker Bobs.

Takes a DecompositionPlan (DAG of sub-problems) and executes it:
1. Topological sort into parallel levels
2. Each level's sub-problems run concurrently (ThreadPoolExecutor)
3. Answers from completed levels feed into dependent sub-problems as context
4. Each sub-problem gets its own TripleStore (no shared mutable state)

Designed for Python 3.14t free-threading — no GIL means true parallelism
for CPU-bound AMR parsing and embedding computation. GPU inference is
serialized by CUDA internally.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Any

from reason.bob import DualModelOrchestrator, AMRReasonBob, BobTrace
from reason.decompose import DecompositionPlan, SubProblem, decompose
from core.triple_store import TripleStore


@dataclass
class SubResult:
    """Result from one sub-problem execution."""

    sub_problem: SubProblem
    trace: BobTrace
    elapsed: float
    n_triples: int  # final triple store size


@dataclass
class ExecutionResult:
    """Result from executing a full decomposition plan."""

    plan: DecompositionPlan
    sub_results: dict[int, SubResult]  # sub_problem_id -> result
    total_elapsed: float

    @property
    def final_answer(self) -> str:
        """Aggregate answer from all sub-problems."""
        if not self.plan.is_decomposed:
            r = self.sub_results.get(0)
            return r.trace.answer if r else ""

        # Collect answers in sub-problem order
        parts = []
        for sp in self.plan.sub_problems:
            r = self.sub_results.get(sp.id)
            if r and r.trace.answer:
                parts.append(r.trace.answer)
        return " ".join(parts)

    @property
    def final_calibration(self) -> str:
        """Worst calibration across sub-problems (conservative)."""
        rank = ["certain", "high", "moderate", "low", "insufficient"]
        worst = 0
        for r in self.sub_results.values():
            cal = r.trace.calibration
            if cal in rank:
                idx = rank.index(cal)
                worst = max(worst, idx)
        return rank[worst] if self.sub_results else "insufficient"

    def summary(self) -> str:
        lines = [
            f"Question: {self.plan.original}",
            f"Decomposed: {'yes' if self.plan.is_decomposed else 'no'}",
            f"Sub-problems: {len(self.plan.sub_problems)}",
            f"Total time: {self.total_elapsed:.2f}s",
        ]
        for sp in self.plan.sub_problems:
            r = self.sub_results.get(sp.id)
            if r:
                lines.append(
                    f"  [{sp.id}] {sp.question[:60]}"
                )
                lines.append(
                    f"       hops={len(r.trace.steps)}  "
                    f"cal={r.trace.calibration}  "
                    f"time={r.elapsed:.2f}s  "
                    f"triples={r.n_triples}"
                )
                lines.append(f"       answer: {r.trace.answer[:80]}")
        lines.append(f"Final answer: {self.final_answer}")
        lines.append(f"Calibration:  {self.final_calibration}")
        return "\n".join(lines)


class ParallelExecutor:
    """Execute a decomposition plan with parallel sub-problem dispatch.

    Each execution level runs its sub-problems concurrently using
    ThreadPoolExecutor. Each sub-problem gets its own TripleStore to
    avoid shared mutable state. Answers from completed dependencies
    are injected as additional facts for downstream sub-problems.

    Usage:
        executor = ParallelExecutor(model, tokenizer, embedder)
        plan = decompose("Who discovered X and when was it used?")
        result = executor.execute(plan, facts=[...])
        print(result.summary())
    """

    def __init__(
        self,
        model,
        tokenizer,
        embedder,
        max_workers: int = 4,
        verbose: bool = False,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.embedder = embedder
        self.max_workers = max_workers
        self.verbose = verbose

    def execute(
        self,
        plan: DecompositionPlan,
        facts: list[str],
    ) -> ExecutionResult:
        """Execute all sub-problems according to the DAG schedule."""
        t0 = time.monotonic()
        results: dict[int, SubResult] = {}

        for level_idx, level in enumerate(plan.execution_order()):
            if self.verbose:
                parallel = "parallel" if len(level) > 1 else "single"
                print(f"\n  Level {level_idx}: {level} ({parallel})")

            if len(level) == 1:
                sp = plan.sub_problems[level[0]]
                context = self._build_context(sp, results)
                sub_result = self._run_one(sp, facts, context)
                results[sp.id] = sub_result
            else:
                level_results = self._run_parallel(
                    [plan.sub_problems[i] for i in level],
                    facts, results,
                )
                results.update(level_results)

        total = time.monotonic() - t0
        return ExecutionResult(plan=plan, sub_results=results, total_elapsed=total)

    def run(
        self,
        question: str,
        facts: list[str],
    ) -> ExecutionResult:
        """Decompose and execute in one call."""
        plan = decompose(question)
        return self.execute(plan, facts)

    def _run_parallel(
        self,
        sub_problems: list[SubProblem],
        facts: list[str],
        completed: dict[int, SubResult],
    ) -> dict[int, SubResult]:
        """Run sub-problems concurrently."""
        results: dict[int, SubResult] = {}

        with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
            futures = {}
            for sp in sub_problems:
                context = self._build_context(sp, completed)
                fut = pool.submit(self._run_one, sp, facts, context)
                futures[fut] = sp.id

            for fut in as_completed(futures):
                sp_id = futures[fut]
                results[sp_id] = fut.result()
                if self.verbose:
                    r = results[sp_id]
                    print(f"    [{sp_id}] done in {r.elapsed:.2f}s: "
                          f"{r.trace.answer[:60]}")

        return results

    def _run_one(
        self,
        sp: SubProblem,
        facts: list[str],
        prior_context: str,
    ) -> SubResult:
        """Run a single sub-problem's reasoning loop.

        Each sub-problem gets its own TripleStore — no thread-safety
        concerns, clean isolation.
        """
        t0 = time.monotonic()

        triple_store = TripleStore(dim=self.embedder.dim)
        orchestrator = DualModelOrchestrator(
            self.embedder, triple_store=triple_store,
        )
        orchestrator.register_bob(
            "reason", AMRReasonBob(), self.model, self.tokenizer,
        )

        # Inject answers from dependencies as additional facts
        enriched = list(facts)
        if prior_context:
            enriched.append(prior_context)

        trace = orchestrator.run(sp.question, facts=enriched)
        elapsed = time.monotonic() - t0

        if self.verbose:
            print(f"    [{sp.id}] {sp.question[:50]}... "
                  f"-> {trace.answer[:50]}... ({elapsed:.2f}s)")

        return SubResult(
            sub_problem=sp,
            trace=trace,
            elapsed=elapsed,
            n_triples=triple_store.n_triples,
        )

    def _build_context(
        self,
        sp: SubProblem,
        completed: dict[int, SubResult],
    ) -> str:
        """Build context string from completed dependency answers."""
        pieces = []
        for dep_id in sp.depends_on:
            r = completed.get(dep_id)
            if r and r.trace.answer:
                pieces.append(r.trace.answer)
            # Also include evidence from dependency's reasoning steps
            if r:
                for step in r.trace.steps:
                    ev = step.get("evidence", "")
                    if ev and step.get("support") in (
                        "strong_support", "weak_support",
                    ):
                        pieces.append(ev)
        return "; ".join(pieces) if pieces else ""
