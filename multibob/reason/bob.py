"""Bob contract system: base class, orchestrator, and AMR ReasonBob.

Each Bob is a LoRA adapter + a contract that defines:
  - Input fields it accepts
  - Output fields it produces
  - How to render inputs into its prompt format
  - How to parse generated text back into structured outputs

The DualModelOrchestrator holds separate model instances per Bob and
drives multi-hop reasoning using AMR slot analysis.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import torch
from transformers import GPT2Tokenizer

from reason.unified_schema import VALID_SUPPORT


# ---------------------------------------------------------------------------
# Contract base class
# ---------------------------------------------------------------------------

class Bob(ABC):
    """Base class for all Bobs."""

    name: str
    description: str
    input_fields: list[str]
    output_fields: list[str]

    @abstractmethod
    def render_prompt(self, inputs: dict[str, Any]) -> str:
        """Build this Bob's prompt from structured inputs."""

    @abstractmethod
    def parse_output(self, generated_text: str) -> dict[str, Any]:
        """Parse generated text into structured outputs."""

    @property
    def stop_hint(self) -> str | None:
        """Optional text prefix that signals generation is complete."""
        return None

    @property
    def stop_hints(self) -> list[str]:
        """Multiple stop hints — generation stops after any of these + newline."""
        hint = self.stop_hint
        return [hint] if hint else []


# ---------------------------------------------------------------------------
# IntentBob
# ---------------------------------------------------------------------------

VALID_QTYPES = ["factual", "causal", "comparison", "aggregation", "procedural"]
VALID_COMPLEXITY = ["single_hop", "multi_hop", "unanswerable"]


class IntentBob(Bob):
    """Parses user question into structured intent for retrieval planning.

    Input: raw question
    Output: question type, complexity, key entities, initial query plan
    """

    name = "intent"
    description = "Parses question intent and plans retrieval strategy"
    input_fields = ["question"]
    output_fields = ["type", "complexity", "entities", "plan"]

    def render_prompt(self, inputs: dict[str, Any]) -> str:
        return f"Question: {inputs['question']}\n---\n"

    def parse_output(self, text: str) -> dict[str, Any]:
        result: dict[str, Any] = {
            "type": "factual",
            "complexity": "single_hop",
            "entities": "",
            "plan": "",
        }
        for line in text.split("\n"):
            line = line.strip()
            if line.startswith("Type:"):
                raw = line[len("Type:"):].strip().lower()
                for t in VALID_QTYPES:
                    if raw.startswith(t):
                        result["type"] = t
                        break
            elif line.startswith("Complexity:"):
                raw = line[len("Complexity:"):].strip().lower()
                for c in VALID_COMPLEXITY:
                    if raw.startswith(c):
                        result["complexity"] = c
                        break
            elif line.startswith("Entities:"):
                result["entities"] = line[len("Entities:"):].strip()
            elif line.startswith("Plan:"):
                result["plan"] = line[len("Plan:"):].strip()
        return result

    @property
    def stop_hints(self) -> list[str]:
        return ["Plan:"]


# ---------------------------------------------------------------------------
# AnimationBob
# ---------------------------------------------------------------------------

VALID_ANIMATIONS = [
    "idle", "greeting", "wave", "goodbye", "thinking", "explaining",
    "searching", "writing", "processing", "hearing", "alert",
    "congratulate", "get_attention", "get_artsy", "get_techy",
    "get_wizardy", "checking", "print", "save", "send_mail",
    "empty_trash", "look_up", "look_down", "look_left", "look_right",
    "gesture_up", "gesture_down", "gesture_left", "gesture_right",
    "idle_rope_pile",
]

VALID_ZIP_TARGETS = ["last_user", "last_bot", "none"]
VALID_ZIP_POSITIONS = ["left", "right", "above", "below"]
VALID_ZIP_ACTIONS = ["look", "gesture"]


class AnimationBob(Bob):
    """Picks Clippy animations for a given response.

    Input: the user question + conscious model's text reply
    Output: primary animation state, optional zip target/position/action
    """

    name = "animation"
    description = "Selects Clippy avatar choreography for a response"
    input_fields = ["question", "response"]
    output_fields = ["state", "zip_target", "zip_position", "zip_action"]

    def render_prompt(self, inputs: dict[str, Any]) -> str:
        return (
            f"Question: {inputs['question']}\n"
            f"Response: {inputs['response']}\n"
            "---\n"
        )

    def parse_output(self, text: str) -> dict[str, Any]:
        result: dict[str, Any] = {
            "state": "explaining",
            "zip_target": "last_user",
            "zip_position": "right",
            "zip_action": "gesture",
        }
        for line in text.split("\n"):
            line = line.strip()
            if line.startswith("State:"):
                raw = line[len("State:"):].strip().lower()
                if raw in VALID_ANIMATIONS:
                    result["state"] = raw
            elif line.startswith("Zip:"):
                parts = line[len("Zip:"):].strip().lower().split()
                if len(parts) >= 1 and parts[0] in VALID_ZIP_TARGETS:
                    result["zip_target"] = parts[0]
                if len(parts) >= 2 and parts[1] in VALID_ZIP_POSITIONS:
                    result["zip_position"] = parts[1]
                if len(parts) >= 3 and parts[2] in VALID_ZIP_ACTIONS:
                    result["zip_action"] = parts[2]
        return result

    @property
    def stop_hints(self) -> list[str]:
        return ["Zip:"]

    def to_actions(self, parsed: dict[str, Any]) -> list[dict[str, Any]]:
        """Convert parsed output to Clippy action list."""
        actions: list[dict[str, Any]] = []

        state = parsed.get("state", "explaining")
        actions.append({"type": "state", "state": state, "delay_ms": 0})

        target = parsed.get("zip_target", "none")
        if target != "none":
            actions.append({
                "type": "zip",
                "target": target,
                "position": parsed.get("zip_position", "right"),
                "action": parsed.get("zip_action", "gesture"),
                "delay_ms": 500,
            })

        return actions


# ---------------------------------------------------------------------------
# AMR ReasonBob
# ---------------------------------------------------------------------------

class AMRReasonBob(Bob):
    """Discrete evaluate/answer Bob with AMR slot analysis.

    Two modes (set via inputs['mode']):
      - 'evaluate': assess one retrieved fact → Evidence + Update + Support
      - 'answer': synthesize from accumulated knowledge → Answer + Calibration
    """

    name = "amr_reason"
    description = "Evaluates evidence with AMR or synthesizes answer"
    input_fields = ["question", "known", "retrieved", "score", "q_amr", "f_amr", "slots", "supports", "mode"]
    output_fields = ["evidence", "update", "support", "answer", "calibration"]

    def render_prompt(self, inputs: dict[str, Any]) -> str:
        mode = inputs.get("mode", "evaluate")
        if mode == "answer":
            lines = [
                f"Question: {inputs['question']}",
                f"Known: {inputs.get('known', 'nothing')}",
            ]
            for i, sup in enumerate(inputs.get("supports", [])):
                lines.append(f"Step {i}: {sup}")
            lines.append("---")
            return "\n".join(lines) + "\n"
        else:
            lines = [
                f"Question: {inputs['question']}",
                f"Known: {inputs.get('known', 'nothing')}",
                f"Retrieved: {inputs['retrieved']}",
            ]
            if "score" in inputs:
                lines.append(f"Score: {inputs['score']}")
            if "q_amr" in inputs:
                lines.append(f"Q_AMR: {inputs['q_amr']}")
            if "f_amr" in inputs:
                lines.append(f"F_AMR: {inputs['f_amr']}")
            if "slots" in inputs:
                lines.append(f"Slots: {inputs['slots']}")
            lines.append("---")
            return "\n".join(lines) + "\n"

    def parse_output(self, text: str) -> dict[str, Any]:
        result: dict[str, Any] = {
            "evidence": "", "update": "", "support": "neutral",
            "answer": "", "calibration": "",
        }
        for line in text.split("\n"):
            line = line.strip()
            if line.startswith("Evidence:"):
                result["evidence"] = line[len("Evidence:"):].strip()
            elif line.startswith("Update:"):
                result["update"] = line[len("Update:"):].strip()
            elif line.startswith("Support:"):
                raw = line[len("Support:"):].strip()
                for s in VALID_SUPPORT:
                    if raw.startswith(s):
                        result["support"] = s
                        break
            elif line.startswith("Answer:"):
                result["answer"] = line[len("Answer:"):].strip()
            elif line.startswith("Calibration:"):
                result["calibration"] = line[len("Calibration:"):].strip()
        return result

    @property
    def stop_hints(self) -> list[str]:
        return ["Support:", "Calibration:"]


# ---------------------------------------------------------------------------
# Reasoning trace (structured output from a full run)
# ---------------------------------------------------------------------------

@dataclass
class BobTrace:
    """Structured log of a multi-Bob reasoning run."""
    question: str
    steps: list[dict[str, Any]] = field(default_factory=list)
    answer: str = ""
    calibration: str = ""

    def known_summary(self) -> str:
        """Summarize accumulated knowledge from steps."""
        pieces = []
        for step in self.steps:
            if step.get("support") in ("strong_support", "weak_support"):
                pieces.append(step.get("evidence", ""))
        return "; ".join(pieces) if pieces else "nothing"

    def support_history(self) -> list[str]:
        return [s.get("support", "") for s in self.steps if "support" in s]


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class DualModelOrchestrator:
    """Two-Bob orchestrator with separate models (e.g. gpt2-large + gpt2-medium).

    Each Bob gets its own model instance — no LoRA hot-swapping needed.

    Usage:
        orch = DualModelOrchestrator(embedder)
        orch.register_bob("reason", ReasonBob(), reason_model, reason_tokenizer)
        orch.register_bob("query", QueryBob(), query_model, query_tokenizer)
        trace = orch.run("What is the capital of France?", facts=[...])

    With triple store (retrieve-delta-store loop):
        from core.triple_store import TripleStore
        orch = DualModelOrchestrator(embedder, triple_store=TripleStore(dim=768))
        trace = orch.run("What is the capital of France?", facts=[...])
        # Evidence deltas are stored back automatically
    """

    def __init__(self, embedder=None, triple_store=None):
        self.embedder = embedder
        self.triple_store = triple_store
        self._bobs: dict[str, tuple[Bob, Any, GPT2Tokenizer]] = {}  # name -> (bob, model, tokenizer)
        self.max_generate_tokens = 128
        self.max_reasoning_steps = 5

    def register_bob(self, name: str, bob: Bob, model, tokenizer: GPT2Tokenizer) -> None:
        self._bobs[name] = (bob, model, tokenizer)

    def call_bob(self, name: str, inputs: dict[str, Any]) -> dict[str, Any]:
        bob, model, tokenizer = self._bobs[name]
        device = next(model.parameters()).device

        prompt = bob.render_prompt(inputs)
        ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

        newline_id = tokenizer.encode("\n")[0]
        generated_ids: list[int] = []
        past_kv = None

        # Pre-tokenize stop hints for token-level line matching
        stop_fields: list[list[int]] = []
        for hint in bob.stop_hints:
            stop_fields.append(tokenizer.encode(hint, add_special_tokens=False))

        # Line-based tracking: accumulate tokens for the current line
        current_line_ids: list[int] = []

        with torch.no_grad(), torch.amp.autocast(device.type, dtype=torch.float16):
            # Prefill: process the full prompt once
            out = model(input_ids=ids, use_cache=True)
            past_kv = out.past_key_values

            for _ in range(self.max_generate_tokens):
                next_id = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
                token_id = next_id.item()

                if token_id == tokenizer.eos_token_id:
                    break

                generated_ids.append(token_id)
                current_line_ids.append(token_id)

                # Line-based stop: when newline completes a line, check it
                if token_id == newline_id and stop_fields:
                    for field_tokens in stop_fields:
                        flen = len(field_tokens)
                        if (len(current_line_ids) > flen
                                and current_line_ids[:flen] == field_tokens):
                            # This line starts with a stop field — done
                            past_kv = None
                            break
                    if past_kv is None:
                        break
                    current_line_ids = []

                # Decode step: only feed the new token + cached KV
                out = model(input_ids=next_id, past_key_values=past_kv, use_cache=True)
                past_kv = out.past_key_values

        text = tokenizer.decode(generated_ids)
        return bob.parse_output(text)

    def run(
        self,
        question: str,
        facts: list[str] | None = None,
        search_fn=None,
    ) -> BobTrace:
        from reason.amr_utils import (
            parse_to_amr, linearize_amr, find_missing_slot,
            extract_known_entities, build_followup_query,
        )
        from reason.amr_reason_dataset import build_slot_analysis

        # Set up retrieval: triple store (hybrid) or flat FAISS
        flat_store = None
        if self.triple_store and facts and self.embedder:
            self._seed_triple_store(facts)
        elif facts and self.embedder:
            from core.store import VectorStore
            flat_store = VectorStore(dim=self.embedder.dim)
            flat_store.write(self.embedder.embed_texts(facts))

        q_amr_raw = parse_to_amr([question])[0]
        q_amr_str = linearize_amr(q_amr_raw)

        trace = BobTrace(question=question)
        seen_facts = set()
        known_entities: list[str] = []
        missing_role: str | None = None

        for step_num in range(self.max_reasoning_steps):
            if step_num == 0:
                query_text = question
            else:
                query_text = build_followup_query(q_amr_raw, known_entities, missing_role)
                if not query_text:
                    query_text = question

            # Retrieve: triple store hybrid, flat FAISS, or custom search
            score = 0.0
            if search_fn:
                retrieved = search_fn(query_text)
            elif self.triple_store and self.embedder:
                retrieved, score = self._triple_search(query_text, exclude=seen_facts)
            elif flat_store and facts:
                retrieved, score = self._faiss_search(query_text, flat_store, facts, exclude=seen_facts)
            else:
                retrieved = "(no search available)"

            if retrieved in seen_facts or retrieved == "(no relevant fact found)":
                break
            seen_facts.add(retrieved)

            # Parse retrieved fact AMR + slot analysis
            f_amr_raw = parse_to_amr([retrieved])[0]
            f_amr_str = linearize_amr(f_amr_raw)
            slot_analysis = build_slot_analysis(q_amr_raw, f_amr_raw)
            missing_role = find_missing_slot(q_amr_raw, f_amr_raw)
            known_entities.extend(extract_known_entities(f_amr_raw))

            # AMR ReasonBob: evaluate this one fact
            eval_out = self.call_bob("reason", {
                "mode": "evaluate",
                "question": question,
                "known": trace.known_summary(),
                "retrieved": retrieved,
                "score": f"{score:.3f}",
                "q_amr": q_amr_str,
                "f_amr": f_amr_str,
                "slots": slot_analysis,
            })

            evidence = eval_out.get("evidence", "")
            support = eval_out.get("support", "neutral")

            trace.steps.append({
                "query": query_text,
                "source": "triple_store" if self.triple_store else "faiss",
                "score": score,
                "retrieved": retrieved,
                "evidence": evidence,
                "update": eval_out.get("update", ""),
                "support": support,
                "slots": slot_analysis,
            })

            # Store evidence delta back to triple store
            if self.triple_store and self.embedder and evidence:
                self._store_evidence_delta(evidence, support)

            # Orchestrator decides: continue or stop?
            if missing_role is not None:
                continue
            if support == "strong_support":
                break
            if support in ("irrelevant", "weak_against"):
                continue

        # Final answer call
        answer_out = self.call_bob("reason", {
            "mode": "answer",
            "question": question,
            "known": trace.known_summary(),
            "supports": trace.support_history(),
        })
        trace.answer = answer_out.get("answer", "")
        trace.calibration = answer_out.get("calibration", "insufficient")

        return trace

    def _seed_triple_store(self, facts: list[str]) -> None:
        """Add initial facts to the triple store (idempotent — skips known texts)."""
        from reason.amr_utils import parse_to_amr

        known_texts = {g.source_text for g in self.triple_store.groups}
        new_facts = [f for f in facts if f not in known_texts]
        if not new_facts:
            return

        amr_strs = parse_to_amr(new_facts)
        embeddings = self.embedder.embed_texts(new_facts)
        for text, amr, emb in zip(new_facts, amr_strs, embeddings):
            if amr:
                self.triple_store.add(text, amr, emb)

    def _triple_search(
        self,
        query: str,
        exclude: set[str] | None = None,
    ) -> tuple[str, float]:
        """Hybrid triple store retrieval — FAISS + 1-hop graph expansion."""
        query_emb = self.embedder.embed_texts([query])
        results = self.triple_store.query_hybrid(
            query_emb[0], k=5, expand_hops=1,
        )
        # Deduplicate by source_text, pick best (first seen = highest FAISS score)
        seen: set[str] = set()
        for t in results:
            if t.source_text in seen:
                continue
            if exclude and t.source_text in exclude:
                seen.add(t.source_text)
                continue
            return t.source_text, t.confidence
        return "(no relevant fact found)", 0.0

    def _store_evidence_delta(self, evidence: str, support: str) -> None:
        """Parse Bob's evidence to AMR and store back as new triples."""
        from reason.amr_utils import parse_to_amr

        amr_strs = parse_to_amr([evidence])
        if not amr_strs or not amr_strs[0]:
            return
        embedding = self.embedder.embed_texts([evidence])
        self.triple_store.store_delta(evidence, amr_strs[0], embedding[0], support)

    def _faiss_search(
        self, query: str, store, facts: list[str],
        exclude: set[str] | None = None,
    ) -> tuple[str, float]:
        """Flat FAISS top-k retrieval, skipping already-seen facts."""
        query_emb = self.embedder.embed_texts([query])
        k = min(5, len(facts))
        similarities, indices, _ = store.query(query_emb, k=k)
        for i in range(k):
            if indices.size == 0 or indices[0, i] < 0:
                continue
            idx = indices[0, i]
            text = facts[idx] if idx < len(facts) else ""
            if exclude and text in exclude:
                continue
            return text, float(similarities[0, i])
        return "(no relevant fact found)", 0.0
