"""AMR Triple Store — hybrid FAISS + graph knowledge store.

Stores knowledge as AMR triples (subject-relation-object) with FAISS
embedding index for similarity retrieval and adjacency index for
graph traversal. Supports the retrieve-delta-store loop:

    input text → AMR parse → store triples + embedding
    query → FAISS retrieval + graph expansion → Bob evaluates
    evidence (delta) → AMR parse → store new triples back

Knowledge accumulates over each reasoning cycle.
"""

from __future__ import annotations

import json
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import penman

try:
    import faiss
except ImportError:
    faiss = None


@dataclass
class Triple:
    """A single AMR triple with provenance."""

    subject: str        # AMR concept (e.g., "discover-01")
    relation: str       # AMR role (e.g., ":ARG0")
    object: str         # AMR concept or literal value
    source_text: str    # Original natural language text
    confidence: float = 1.0
    triple_id: int = -1


@dataclass
class TripleGroup:
    """All triples extracted from one text, sharing one FAISS embedding."""

    triples: list[Triple]
    source_text: str
    embedding_idx: int  # Index into FAISS
    confidence: float = 1.0


# Confidence mapping from Bob's 5-level support to float
SUPPORT_CONFIDENCE = {
    "strong_support": 1.0,
    "weak_support": 0.6,
    "neutral": 0.3,
    "weak_against": 0.1,
    "irrelevant": 0.0,
}


def extract_triples(
    amr_str: str,
    source_text: str,
    confidence: float = 1.0,
) -> list[Triple]:
    """Parse Penman AMR notation into Triple objects.

    Uses the penman library for robust parsing. Maps variables to their
    concept names so triples are human-readable.
    """
    try:
        graph = penman.decode(amr_str)
    except (penman.DecodeError, Exception):
        return []

    var_to_concept: dict[str, str] = {}
    for var, _, concept in graph.instances():
        var_to_concept[var] = concept

    triples: list[Triple] = []

    for src_var, role, tgt_var in graph.edges():
        src = var_to_concept.get(src_var, src_var)
        tgt = var_to_concept.get(tgt_var, tgt_var)
        triples.append(Triple(
            subject=src, relation=role, object=tgt,
            source_text=source_text, confidence=confidence,
        ))

    for var, role, value in graph.attributes():
        if role == ":instance":
            continue
        src = var_to_concept.get(var, var)
        val = value.strip('"') if isinstance(value, str) else str(value)
        triples.append(Triple(
            subject=src, relation=role, object=val,
            source_text=source_text, confidence=confidence,
        ))

    return triples


class TripleStore:
    """Hybrid FAISS + graph store for AMR triples.

    Two retrieval paths:
    1. **FAISS** — embedding similarity search (fuzzy, semantic)
    2. **Graph** — adjacency traversal (exact, structural)

    Combined via hybrid_query: FAISS top-k → expand via graph edges.
    """

    def __init__(self, dim: int):
        self.dim = dim
        if faiss is None:
            raise ImportError("pip install faiss-cpu")
        self.index = faiss.IndexFlatIP(dim)

        self.groups: list[TripleGroup] = []
        self.all_triples: list[Triple] = []
        self._adjacency: defaultdict[str, list[int]] = defaultdict(list)

    @property
    def n_triples(self) -> int:
        return len(self.all_triples)

    @property
    def n_groups(self) -> int:
        return len(self.groups)

    def add(
        self,
        text: str,
        amr_str: str,
        embedding: np.ndarray,
        confidence: float = 1.0,
    ) -> TripleGroup:
        """Extract triples from AMR, store with FAISS embedding.

        Args:
            text: Original natural language text.
            amr_str: Penman AMR notation for the text.
            embedding: Pre-computed embedding, shape (dim,) or (1, dim).
            confidence: Support confidence (1.0 = strong_support).

        Returns:
            The TripleGroup created from this text.
        """
        embedding = self._normalize(embedding)
        self.index.add(embedding)
        emb_idx = self.index.ntotal - 1

        triples = extract_triples(amr_str, text, confidence)

        group = TripleGroup(
            triples=triples,
            source_text=text,
            embedding_idx=emb_idx,
            confidence=confidence,
        )
        self.groups.append(group)

        for t in triples:
            t.triple_id = len(self.all_triples)
            self.all_triples.append(t)
            self._adjacency[t.subject].append(t.triple_id)
            self._adjacency[t.object].append(t.triple_id)

        return group

    def query_similar(
        self,
        query_embedding: np.ndarray,
        k: int = 5,
        min_confidence: float = 0.0,
    ) -> list[tuple[TripleGroup, float]]:
        """FAISS similarity retrieval — returns groups with cosine scores."""
        if self.index.ntotal == 0:
            return []

        query = self._normalize(query_embedding)
        k = min(k, self.index.ntotal)
        sims, indices = self.index.search(query, k)

        results = []
        for i in range(k):
            idx = indices[0, i]
            if idx < 0 or idx >= len(self.groups):
                continue
            group = self.groups[idx]
            if group.confidence >= min_confidence:
                results.append((group, float(sims[0, i])))
        return results

    def query_neighbors(
        self,
        node: str,
        relation: str | None = None,
        direction: str = "both",
    ) -> list[Triple]:
        """Graph traversal — follow edges from/to a concept node.

        Args:
            node: Concept name (e.g., "person", "discover-01").
            relation: Optional AMR role filter (e.g., ":ARG0").
            direction: "outgoing" (node is subject), "incoming" (node is object),
                       or "both".
        """
        triple_ids = self._adjacency.get(node, [])
        results = []
        for tid in triple_ids:
            t = self.all_triples[tid]
            if direction == "outgoing" and t.subject != node:
                continue
            if direction == "incoming" and t.object != node:
                continue
            if relation and t.relation != relation:
                continue
            results.append(t)
        return results

    def query_hybrid(
        self,
        query_embedding: np.ndarray,
        k: int = 5,
        expand_hops: int = 1,
        min_confidence: float = 0.0,
    ) -> list[Triple]:
        """Hybrid query: FAISS top-k then expand via graph edges.

        1. FAISS retrieves top-k groups by embedding similarity.
        2. Collects all concepts mentioned in those groups.
        3. Follows graph edges for ``expand_hops`` iterations.
        4. Returns deduplicated union of all discovered triples.
        """
        faiss_results = self.query_similar(query_embedding, k, min_confidence)

        seen_ids: set[int] = set()
        result_triples: list[Triple] = []
        frontier: set[str] = set()

        for group, _ in faiss_results:
            for t in group.triples:
                if t.triple_id not in seen_ids:
                    seen_ids.add(t.triple_id)
                    result_triples.append(t)
                    frontier.add(t.subject)
                    frontier.add(t.object)

        for _ in range(expand_hops):
            next_frontier: set[str] = set()
            for node in frontier:
                for t in self.query_neighbors(node):
                    if t.triple_id not in seen_ids:
                        seen_ids.add(t.triple_id)
                        result_triples.append(t)
                        next_frontier.add(t.subject)
                        next_frontier.add(t.object)
            frontier = next_frontier

        return result_triples

    def store_delta(
        self,
        evidence_text: str,
        amr_str: str,
        embedding: np.ndarray,
        support: str,
    ) -> TripleGroup | None:
        """Store Bob's evidence output as new triples.

        Closes the retrieve-delta-store loop. The caller is responsible
        for parsing ``evidence_text`` to AMR and computing the embedding
        before calling this method.

        Returns None if the evidence has too low confidence to store.
        """
        confidence = SUPPORT_CONFIDENCE.get(support, 0.3)
        if confidence < 0.1:
            return None
        return self.add(evidence_text, amr_str, embedding, confidence)

    def get_concepts(self) -> set[str]:
        """All unique concept nodes in the store."""
        concepts: set[str] = set()
        for t in self.all_triples:
            concepts.add(t.subject)
            concepts.add(t.object)
        return concepts

    def clear(self) -> None:
        self.index.reset()
        self.groups.clear()
        self.all_triples.clear()
        self._adjacency.clear()

    def save(self, directory: str | Path) -> None:
        """Persist store to disk: FAISS index + metadata JSON."""
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)

        faiss.write_index(self.index, str(d / "index.faiss"))

        meta = {
            "dim": self.dim,
            "groups": [
                {
                    "source_text": g.source_text,
                    "embedding_idx": g.embedding_idx,
                    "confidence": g.confidence,
                    "triple_ids": [t.triple_id for t in g.triples],
                }
                for g in self.groups
            ],
            "triples": [
                {
                    "subject": t.subject,
                    "relation": t.relation,
                    "object": t.object,
                    "source_text": t.source_text,
                    "confidence": t.confidence,
                    "triple_id": t.triple_id,
                }
                for t in self.all_triples
            ],
        }
        (d / "meta.json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, directory: str | Path) -> "TripleStore":
        """Restore a store from disk."""
        d = Path(directory)
        meta = json.loads((d / "meta.json").read_text())

        store = cls(dim=meta["dim"])
        store.index = faiss.read_index(str(d / "index.faiss"))

        # Rebuild triples
        for td in meta["triples"]:
            t = Triple(
                subject=td["subject"],
                relation=td["relation"],
                object=td["object"],
                source_text=td["source_text"],
                confidence=td["confidence"],
                triple_id=td["triple_id"],
            )
            store.all_triples.append(t)
            store._adjacency[t.subject].append(t.triple_id)
            store._adjacency[t.object].append(t.triple_id)

        # Rebuild groups (link to triple objects by id)
        for gd in meta["groups"]:
            triples = [store.all_triples[tid] for tid in gd["triple_ids"]]
            store.groups.append(TripleGroup(
                triples=triples,
                source_text=gd["source_text"],
                embedding_idx=gd["embedding_idx"],
                confidence=gd["confidence"],
            ))

        return store

    def _normalize(self, vec: np.ndarray) -> np.ndarray:
        vec = vec.reshape(1, -1).astype(np.float32)
        norm = np.linalg.norm(vec)
        if norm > 1e-8:
            vec = vec / norm
        return vec
