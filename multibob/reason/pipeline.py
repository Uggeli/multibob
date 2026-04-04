"""Full MultiBob pipeline: IntentBob → ReasonBob → Conscious Model.

Knowledge is stored as AMR triples in a hybrid FAISS + graph store.
Data can be ingested at any time — the store grows, the brief stays small.

    Ingest: text → AMR parse → triples + FAISS embedding
                                    │
    User input                      │
        │                           ▼
    IntentBob (GPT-2)        → type, complexity, entities, plan
        │                           │
        ▼                           ▼
    AMR ReasonBob (GPT-2)    → retrieval loops (FAISS + graph hops)
        │                         evidence deltas stored back as triples
        ▼
    Context Brief             → queries + facts + assessments
        │
        ▼
    Conscious Model (LLM API) → final answer
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch
from transformers import GPT2Tokenizer

from core.triple_store import TripleStore
from core.user_store import UserStoreManager
from reason.amr_utils import parse_to_amr
from reason.bob import IntentBob, AMRReasonBob, AnimationBob, BobTrace, DualModelOrchestrator
from reason.conscious import build_brief, ask_conscious
from reason.model import create_reason_model, load_checkpoint
from reason.embedder import APIEmbedder


@dataclass
class PipelineResult:
    """Full trace of a pipeline run."""
    question: str
    intent: dict[str, Any]
    trace: BobTrace
    brief: str
    answer: str


class MultiBobPipelineV2:
    """End-to-end: intent → retrieval → reasoning.

    The triple store persists across queries. Ingest data with `ingest()`,
    ask questions with `run()`. Knowledge accumulates — each retrieval
    cycle stores evidence deltas back as new triples.
    """

    def __init__(
        self,
        intent_ckpt: str,
        reason_ckpt: str,
        animation_ckpt: str | None = None,
        embed_model: str = "text-embedding-nomic-embed-text-v1.5",
        conscious_model: str = "qwen/qwen3-4b-2507",
        api_url: str = "http://localhost:1234/v1",
        enable_attn_res: bool = True,
        max_context_length: int = 4096,
        store_dir: str = "data/stores",
    ):
        self.conscious_model = conscious_model
        self.api_url = api_url

        # Load model (shared base for all Bobs)
        self.model, self.tokenizer, self.token_ids = create_reason_model(
            enable_attn_res=enable_attn_res,
            max_context_length=max_context_length,
        )
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()

        # Bob contracts
        self.intent_bob = IntentBob()
        self.reason_bob = AMRReasonBob()
        self.animation_bob = AnimationBob()

        # Store LoRA weights for all Bobs
        intent_ckpt_data = torch.load(intent_ckpt, weights_only=True, map_location=self.device)
        reason_ckpt_data = torch.load(reason_ckpt, weights_only=True, map_location=self.device)

        self._intent_lora = {
            k: v for k, v in intent_ckpt_data["lora_state_dict"].items()
        }
        self._reason_lora = {
            k: v for k, v in reason_ckpt_data["lora_state_dict"].items()
        }
        self._intent_special = intent_ckpt_data.get("special_embeddings")
        self._reason_special = reason_ckpt_data.get("special_embeddings")
        self._intent_attn_res = intent_ckpt_data.get("attn_res_state_dict")
        self._reason_attn_res = reason_ckpt_data.get("attn_res_state_dict")

        # AnimationBob (optional)
        self._animation_lora = None
        self._animation_special = None
        self._animation_attn_res = None
        if animation_ckpt:
            anim_data = torch.load(animation_ckpt, weights_only=True, map_location=self.device)
            self._animation_lora = {
                k: v for k, v in anim_data["lora_state_dict"].items()
            }
            self._animation_special = anim_data.get("special_embeddings")
            self._animation_attn_res = anim_data.get("attn_res_state_dict")

        self._param_map = dict(self.model.named_parameters())
        self._current_bob: str | None = None

        # Embedder for retrieval
        self.embedder = APIEmbedder(model=embed_model, api_url=api_url)

        # Per-user triple stores with disk persistence
        self.user_stores = UserStoreManager(
            dim=self.embedder.dim,
            base_dir=store_dir,
        )

        # Default shared store (for requests without a user_id)
        self.store = self.user_stores.get("_default")

        # Orchestrator uses triple store for hybrid retrieval + delta loop
        self.orch = DualModelOrchestrator(
            embedder=self.embedder,
            triple_store=self.store,
        )

        # Max retrieval steps per complexity
        self._max_steps = {
            "single_hop": 2,
            "multi_hop": 5,
            "unanswerable": 3,
        }

    def _get_user_store(self, user_id: str | None) -> TripleStore:
        """Get the triple store for a user (or the default shared store)."""
        if not user_id:
            return self.store
        return self.user_stores.get(user_id)

    def _get_user_orch(self, user_id: str | None) -> DualModelOrchestrator:
        """Get an orchestrator wired to a user's store."""
        store = self._get_user_store(user_id)
        if store is self.store:
            return self.orch
        orch = DualModelOrchestrator(
            embedder=self.embedder,
            triple_store=store,
        )
        return orch

    def ingest(self, texts: list[str], user_id: str | None = None) -> int:
        """Ingest texts into a user's triple store.

        Each text is parsed to AMR, embedded, and stored as triples.
        Returns the number of texts successfully ingested.
        """
        store = self._get_user_store(user_id)
        amr_strs = parse_to_amr(texts)
        embeddings = self.embedder.embed_texts(texts)

        ingested = 0
        for text, amr, emb in zip(texts, amr_strs, embeddings):
            if amr:
                store.add(text, amr, emb)
                ingested += 1

        if user_id and ingested:
            self.user_stores.mark_dirty(user_id)

        return ingested

    def knowledge_size_for(self, user_id: str | None = None) -> dict[str, int]:
        """Store stats for a user."""
        store = self._get_user_store(user_id)
        return {
            "groups": store.n_groups,
            "triples": store.n_triples,
            "concepts": len(store.get_concepts()),
        }

    @property
    def knowledge_size(self) -> dict[str, int]:
        """Current default store stats."""
        return self.knowledge_size_for(None)

    def _swap_bob(self, bob_name: str) -> None:
        """Hot-swap LoRA weights between IntentBob and ReasonBob."""
        if bob_name == self._current_bob:
            return

        if bob_name == "intent":
            lora = self._intent_lora
            special = self._intent_special
            attn_res = self._intent_attn_res
        elif bob_name == "animation":
            lora = self._animation_lora
            special = self._animation_special
            attn_res = self._animation_attn_res
        else:
            lora = self._reason_lora
            special = self._reason_special
            attn_res = self._reason_attn_res

        current = self.model.state_dict()
        for k, v in lora.items():
            if k in current:
                self._param_map[k].data.copy_(v)

        if special is not None:
            self.model.special_token_embeddings.weight.data.copy_(special)

        if attn_res is not None and hasattr(self.model, "attn_res"):
            self.model.attn_res.load_state_dict(attn_res)

        self._current_bob = bob_name

    def _run_intent(self, question: str) -> dict[str, Any]:
        """Run IntentBob to parse question intent."""
        self._swap_bob("intent")

        prompt = self.intent_bob.render_prompt({"question": question})
        ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        # Truncate to fit within position embeddings (4096 - generation headroom)
        if ids.shape[1] > 4016:
            ids = ids[:, -4016:]

        with torch.no_grad():
            out = self.model.generate(
                ids, max_new_tokens=80, do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated = self.tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        return self.intent_bob.parse_output(generated)

    def _run_retrieval(
        self, question: str, intent: dict, user_id: str | None = None,
    ) -> BobTrace:
        """Run AMR ReasonBob retrieval loop against a user's triple store."""
        self._swap_bob("reason")

        orch = self._get_user_orch(user_id)
        orch._bobs.clear()
        orch.register_bob("reason", self.reason_bob, self.model, self.tokenizer)

        complexity = intent.get("complexity", "multi_hop")
        orch.max_reasoning_steps = self._max_steps.get(complexity, 5)

        # No facts arg — retrieval comes from the triple store
        trace = orch.run(question)

        if user_id:
            self.user_stores.mark_dirty(user_id)

        return trace

    def animate(self, question: str, response: str) -> dict[str, Any]:
        """Run AnimationBob to pick avatar animations for a response.

        Returns parsed output with state, zip_target, zip_position, zip_action,
        plus a ready-to-use 'actions' list for the Clippy frontend.
        """
        if self._animation_lora is None:
            return {"state": "explaining", "actions": []}

        self._swap_bob("animation")

        prompt = self.animation_bob.render_prompt({
            "question": question,
            "response": response,
        })
        ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)
        # Truncate to fit within position embeddings (4096 - generation headroom)
        if ids.shape[1] > 4056:
            ids = ids[:, -4056:]

        with torch.no_grad():
            out = self.model.generate(
                ids, max_new_tokens=40, do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        generated = self.tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
        parsed = self.animation_bob.parse_output(generated)
        parsed["actions"] = self.animation_bob.to_actions(parsed)
        return parsed

    def run(self, question: str, user_id: str | None = None) -> PipelineResult:
        """Full pipeline: intent → retrieval → conscious reasoning.

        Data must be ingested first via `ingest()`. The triple store
        is queried automatically — no need to pass facts.
        """
        # Phase 1: Intent
        intent = self._run_intent(question)

        # Phase 2: Retrieval (subconscious)
        trace = self._run_retrieval(question, intent, user_id=user_id)

        # Phase 3: Conscious reasoning
        brief = build_brief(trace)
        answer = ask_conscious(
            trace, question,
            api_url=self.api_url,
            model=self.conscious_model,
        )

        return PipelineResult(
            question=question,
            intent=intent,
            trace=trace,
            brief=brief,
            answer=answer,
        )

    def save_user(self, user_id: str) -> None:
        """Persist a user's store to disk."""
        self.user_stores.save(user_id)

    def save_all_users(self) -> None:
        """Persist all dirty stores to disk."""
        self.user_stores.save_all()
