"""AMR-based question decomposer for the parallel Bob architecture.

Analyzes the AMR graph of a complex question to identify independent
and dependent sub-problems that can be dispatched to worker Bobs.

Decomposition strategies:
1. Conjunction splitting (and/or at AMR root → split into operands)
2. Single question passthrough (no decomposition needed)

Dependencies between sub-problems are detected via AMR variable
reentrancies. A true dependency exists when one sub-problem references
the amr-unknown from another (the answer feeds forward). Shared entity
references (e.g., both mention "penicillin") are tracked but don't
block parallel execution.

Variable ownership is determined by walking the penman Tree structure:
tuple targets = definitions (owned), bare string targets = reentrancies
(cross-references). This avoids the bug where graph-based BFS follows
reentrancies across operand boundaries.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import penman

from reason.amr_utils import parse_to_amr, linearize_amr


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class SubProblem:
    """A single sub-problem extracted from a complex question."""

    id: int
    question: str
    amr: str
    predicate: str
    unknown_role: str
    depends_on: list[int] = field(default_factory=list)
    shared_entities: list[str] = field(default_factory=list)


@dataclass
class DecompositionPlan:
    """DAG of sub-problems with dependency and execution info."""

    original: str
    original_amr: str
    sub_problems: list[SubProblem]

    @property
    def is_decomposed(self) -> bool:
        return len(self.sub_problems) > 1

    def execution_order(self) -> list[list[int]]:
        """Topological sort into parallel execution levels.

        Returns list of levels, each level is a list of sub-problem IDs
        that can run concurrently.
        """
        levels: list[list[int]] = []
        done: set[int] = set()
        remaining = {sp.id for sp in self.sub_problems}
        while remaining:
            ready = {
                sid for sid in remaining
                if all(d in done for d in self.sub_problems[sid].depends_on)
            }
            if not ready:
                levels.append(sorted(remaining))
                break
            levels.append(sorted(ready))
            done |= ready
            remaining -= ready
        return levels

    def summary(self) -> str:
        """Human-readable summary."""
        lines = [f"Question: {self.original}"]
        if not self.is_decomposed:
            lines.append("  -> Single problem (no decomposition)")
            sp = self.sub_problems[0]
            lines.append(f"     Predicate: {sp.predicate}")
            lines.append(f"     Unknown:   {sp.unknown_role}")
            return "\n".join(lines)

        lines.append(f"  -> Decomposed into {len(self.sub_problems)} sub-problems:")
        for sp in self.sub_problems:
            deps = f" (depends on: {sp.depends_on})" if sp.depends_on else " (independent)"
            shared = f" [shares: {', '.join(sp.shared_entities)}]" if sp.shared_entities else ""
            lines.append(f"     [{sp.id}] {sp.question}")
            lines.append(f"         predicate={sp.predicate}  unknown={sp.unknown_role}{deps}{shared}")

        order = self.execution_order()
        order_str = " -> ".join(str(level) for level in order)
        lines.append(f"  Execution order: {order_str}")
        has_parallel = any(len(level) > 1 for level in order)
        lines.append(f"  Parallelizable: {'yes' if has_parallel else 'no (sequential chain)'}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# Penman Tree helpers — definitions vs reentrancies
# ---------------------------------------------------------------------------

def _collect_tree_vars(
    node: tuple | str,
    owned: set[str],
    referenced: set[str],
) -> None:
    """Walk a penman Tree node, separating definitions from reentrancies.

    In penman's Tree:
    - Tuple (var, branches): variable DEFINITION — owned by this sub-tree
    - Bare string matching a variable name: REENTRANCY — cross-reference
    """
    if isinstance(node, tuple):
        var, branches = node
        owned.add(var)
        for role, target in branches:
            if role == "/":
                continue
            _collect_tree_vars(target, owned, referenced)
    elif isinstance(node, str):
        referenced.add(node)


def _get_tree_concept(node: tuple) -> str:
    """Get the concept from a tree node (the '/' branch target)."""
    _, branches = node
    for role, target in branches:
        if role == "/":
            return target
    return ""


def _find_unknown_role_tree(node: tuple) -> str:
    """Find which AMR role has amr-unknown in a tree node.

    Handles direct (:ARG0 amr-unknown) and inverse roles
    (:ARG1-of (cause-01 :ARG0 amr-unknown) → :cause).
    """
    _, branches = node
    for role, target in branches:
        if role == "/":
            continue
        if isinstance(target, tuple):
            concept = _get_tree_concept(target)
            if concept == "amr-unknown":
                return role
    # Check inverse roles (deeper nesting)
    for role, target in branches:
        if role == "/" or not isinstance(target, tuple):
            continue
        if role.endswith("-of"):
            concept = _get_tree_concept(target)
            inner = _find_unknown_role_tree(target)
            if inner:
                if concept and "cause" in concept:
                    return ":cause"
                return inner
    # Check :mod amr-unknown and similar attribute-like patterns
    for role, target in branches:
        if role == "/":
            continue
        if isinstance(target, tuple):
            concept = _get_tree_concept(target)
            if concept == "amr-unknown":
                return role
    return ""


# ---------------------------------------------------------------------------
# AMR Graph helpers
# ---------------------------------------------------------------------------

def _get_concept(graph: penman.Graph, var: str) -> str | None:
    """Get the concept for a variable."""
    for inst in graph.instances():
        if inst.source == var:
            return inst.target
    return None


def _is_variable(graph: penman.Graph, name: str) -> bool:
    return any(inst.source == name for inst in graph.instances())


def _entity_text(graph: penman.Graph, var: str) -> str:
    """Build readable text for an AMR sub-tree rooted at var.

    Handles named entities (:name → :op1 "X" :op2 "Y") and
    concept + modifier patterns.
    """
    concept = _get_concept(graph, var)
    if concept is None:
        return var

    # Named entity
    for edge in graph.edges():
        if edge.source == var and edge.role == ":name":
            name_parts = []
            for attr in graph.attributes():
                if attr.source == edge.target and attr.role.startswith(":op"):
                    name_parts.append((attr.role, attr.target.strip('"')))
            if name_parts:
                name_parts.sort()
                return " ".join(p[1] for p in name_parts)

    # Modifiers and time
    mods = []
    year = ""
    for edge in graph.edges():
        if edge.source == var and edge.role == ":mod":
            mod_concept = _get_concept(graph, edge.target)
            if mod_concept and mod_concept != "amr-unknown":
                mods.append(mod_concept)
        elif edge.source == var and edge.role == ":time":
            for attr in graph.attributes():
                if attr.source == edge.target and attr.role == ":year":
                    year = attr.target

    parts = []
    if year:
        parts.append(year)
    parts.extend(mods)
    parts.append(concept)
    return " ".join(parts)


# ---------------------------------------------------------------------------
# Sub-question text generation
# ---------------------------------------------------------------------------

ROLE_TO_WH = {
    ":ARG0": "What",
    ":ARG1": "What",
    ":ARG2": "To what",
    ":location": "Where",
    ":time": "When",
    ":manner": "How",
    ":purpose": "Why",
    ":mod": "What kind of",
    ":cause": "Why",
}


def _split_question_text(text: str, n_operands: int) -> list[str] | None:
    """Split question text at conjunction boundaries.

    Handles:
    - "A and B" → 2 parts
    - "A, and B" → 2 parts
    - "A, B, and C" → 3 parts
    - "A, B and C" → 3 parts
    """
    text_clean = text.strip()
    # Try comma-and splits first: "A, B, and C"
    parts = re.split(r",\s+and\s+|,\s+", text_clean)
    parts = [p.strip() for p in parts if p.strip()]
    if len(parts) == n_operands:
        return _clean_parts(parts)

    # Try simple " and " split
    parts = re.split(r"\s+and\s+", text_clean, maxsplit=n_operands - 1)
    parts = [p.strip() for p in parts if p.strip()]
    if len(parts) == n_operands:
        return _clean_parts(parts)

    return None


def _clean_parts(parts: list[str]) -> list[str]:
    """Clean up split text parts into proper questions."""
    result = []
    for part in parts:
        part = part.strip()
        part = part.rstrip("?.!,;") + "?"
        part = part[0].upper() + part[1:]
        result.append(part)
    return result


def _template_question(
    graph: penman.Graph,
    root_var: str,
    unknown_role: str,
) -> str:
    """Generate a question from AMR using templates. Fallback for text split."""
    concept = _get_concept(graph, root_var) or "do"
    verb = concept.rsplit("-", 1)[0] if "-" in concept else concept

    args: dict[str, str] = {}
    for edge in graph.edges():
        if edge.source == root_var and edge.role != unknown_role:
            tgt_concept = _get_concept(graph, edge.target)
            if tgt_concept and tgt_concept != "amr-unknown":
                args[edge.role] = _entity_text(graph, edge.target)

    arg_text = " ".join(args.values()) if args else ""
    wh = ROLE_TO_WH.get(unknown_role, "What")

    if unknown_role in (":manner",):
        return f"{wh} does {arg_text} {verb}?" if arg_text else f"{wh} does it {verb}?"
    elif unknown_role in (":ARG0",):
        return f"{wh} {verb}s {arg_text}?" if arg_text else f"{wh} {verb}s?"
    elif unknown_role in (":time",):
        return f"{wh} did {arg_text} {verb}?" if arg_text else f"{wh} did it {verb}?"
    else:
        return f"{wh} did {arg_text} {verb}?" if arg_text else f"{wh} {verb}?"


def _resolve_pronouns(text: str, entities: list[str]) -> str:
    """Replace pronouns with entity names from the full question AMR."""
    if not entities:
        return text
    main_entity = entities[0]
    text = re.sub(r"\bits\b", main_entity + "'s", text, count=1)
    text = re.sub(r"\bit\b", main_entity, text, count=1)
    text = re.sub(r"\bthem\b", main_entity, text, count=1)
    text = re.sub(r"\bthey\b", main_entity, text, count=1)
    return text


# ---------------------------------------------------------------------------
# Main decomposition
# ---------------------------------------------------------------------------

def decompose(question: str) -> DecompositionPlan:
    """Decompose a question into sub-problems using AMR analysis.

    Returns a DecompositionPlan with dependency DAG and execution order.
    Single questions pass through as a plan with one sub-problem.
    """
    amr_str = parse_to_amr([question])[0]
    graph = penman.decode(amr_str)
    tree = penman.parse(amr_str)

    root_var, root_branches = tree.node
    root_concept = _get_tree_concept(tree.node)

    if root_concept in ("and", "or", "multi-sentence"):
        return _decompose_conjunction(question, amr_str, graph, tree)

    unknown_role = _find_unknown_role_tree(tree.node)
    return DecompositionPlan(
        original=question,
        original_amr=amr_str,
        sub_problems=[
            SubProblem(
                id=0,
                question=question,
                amr=amr_str,
                predicate=root_concept,
                unknown_role=unknown_role,
            )
        ],
    )


def _decompose_conjunction(
    question: str,
    amr_str: str,
    graph: penman.Graph,
    tree: penman.Tree,
) -> DecompositionPlan:
    """Decompose a conjunction into operand sub-problems.

    Uses penman Tree to determine variable ownership (definitions vs
    reentrancies), avoiding the bug where graph BFS follows reentrancies
    across operand boundaries.
    """
    root_var, root_branches = tree.node

    # Extract operand tree nodes (:op1, :op2, ...)
    op_nodes: list[tuple[str, tuple]] = []  # (role, tree_node)
    for role, target in root_branches:
        if role.startswith(":op") and isinstance(target, tuple):
            op_nodes.append((role, target))
    op_nodes.sort(key=lambda x: x[0])

    if len(op_nodes) < 2:
        return DecompositionPlan(
            original=question, original_amr=amr_str,
            sub_problems=[
                SubProblem(id=0, question=question, amr=amr_str,
                           predicate="and", unknown_role="")
            ],
        )

    # For each operand, determine owned vs referenced vars using Tree walk
    all_graph_vars = {inst.source for inst in graph.instances()}
    op_info: list[dict] = []
    for role, op_node in op_nodes:
        owned: set[str] = set()
        referenced: set[str] = set()
        _collect_tree_vars(op_node, owned, referenced)
        # Filter referenced to actual variables (not literal values like "Rome")
        referenced = referenced & all_graph_vars

        op_info.append({
            "role": role,
            "var": op_node[0],
            "node": op_node,
            "owned": owned,
            "referenced": referenced,
            "predicate": _get_tree_concept(op_node),
            "unknown_role": _find_unknown_role_tree(op_node),
        })

    # Map amr-unknown variables to their owner operand
    unknown_owner: dict[str, int] = {}
    for i, info in enumerate(op_info):
        for var in info["owned"]:
            if _get_concept(graph, var) == "amr-unknown":
                unknown_owner[var] = i

    # Collect main entities for pronoun resolution.
    # Prefer :ARG1 (patient/object) of the first operand — that's what
    # pronouns like "it" and "they" typically refer to.
    main_entities: list[str] = []
    first_var = op_info[0]["var"]
    for edge in graph.edges():
        if edge.source == first_var and edge.role == ":ARG1":
            entity = _entity_text(graph, edge.target)
            if entity:
                main_entities.append(entity)
            break
    # Fallback: collect non-predicate noun entities from all operands
    for info in op_info:
        for var in info["owned"]:
            concept = _get_concept(graph, var)
            if not concept or concept == "amr-unknown":
                continue
            # Skip predicate frames (cause-01, affect-01, etc.) and structural
            if re.match(r".*-\d+$", concept) or concept in (
                "and", "or", "name", "date-entity",
            ):
                continue
            entity = _entity_text(graph, var)
            if entity and entity not in main_entities:
                main_entities.append(entity)

    # Try text splitting
    text_parts = _split_question_text(question, len(op_nodes))

    # Build sub-problems with dependency analysis
    sub_problems: list[SubProblem] = []
    for i, info in enumerate(op_info):
        # Dependencies: this operand REFERENCES a variable that is
        # amr-unknown OWNED by another operand (the answer feeds in)
        depends_on: list[int] = []
        shared: list[str] = []
        for ref_var in info["referenced"]:
            # Check if this is an amr-unknown owned by another operand
            if ref_var in unknown_owner:
                owner = unknown_owner[ref_var]
                if owner != i and owner not in depends_on:
                    depends_on.append(owner)
            # Track shared entities regardless
            for j, other in enumerate(op_info):
                if j != i and ref_var in other["owned"]:
                    entity = _entity_text(graph, ref_var)
                    if entity not in shared:
                        shared.append(entity)

        # Sub-question text
        if text_parts:
            sub_q = _resolve_pronouns(text_parts[i], main_entities)
        else:
            # Build a sub-graph from owned vars for template generation
            owned_triples = [
                (s, r, t) for s, r, t in graph.triples if s in info["owned"]
            ]
            sub_graph = penman.Graph(owned_triples, top=info["var"])
            sub_q = _template_question(sub_graph, info["var"], info["unknown_role"])

        # Build sub-AMR from owned vars
        owned_triples = [
            (s, r, t) for s, r, t in graph.triples if s in info["owned"]
        ]
        sub_graph = penman.Graph(owned_triples, top=info["var"])

        sub_problems.append(SubProblem(
            id=i,
            question=sub_q,
            amr=penman.encode(sub_graph),
            predicate=info["predicate"],
            unknown_role=info["unknown_role"],
            depends_on=sorted(depends_on),
            shared_entities=shared,
        ))

    return DecompositionPlan(
        original=question,
        original_amr=amr_str,
        sub_problems=sub_problems,
    )


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    questions = [
        "What caused the 2008 financial crisis and how did it affect housing prices?",
        "Who discovered penicillin and when was it first used medicinally?",
        "Why did Rome fall and what happened to its territories afterward?",
        "How does photosynthesis work?",
        "What are the environmental impacts of deforestation and what policies have been implemented to address them?",
        "Who invented the telephone, when was it patented, and how did it change communication?",
    ]

    print("=" * 70)
    print("AMR Question Decomposer — Demo")
    print("=" * 70)

    for q in questions:
        print()
        plan = decompose(q)
        print(plan.summary())
        print("-" * 70)
