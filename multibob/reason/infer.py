"""Inference pipeline with <query> interception and FAISS retrieval."""

import sys
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
from transformers import GPT2Tokenizer

from core.store import VectorStore
from reason.embedder import FactEmbedder, APIEmbedder


@dataclass
class ReasoningTrace:
    """Structured output from a reasoning run."""
    question: str
    full_text: str
    queries_issued: list[str] = field(default_factory=list)
    facts_retrieved: list[str] = field(default_factory=list)
    supports: list[str] = field(default_factory=list)
    answer: str = ""
    calibration: str = ""


class ReasonInference:
    """Autoregressive generation with <query> interception."""

    def __init__(
        self,
        model,
        tokenizer: GPT2Tokenizer,
        token_ids: dict[str, int],
        embedder: FactEmbedder | APIEmbedder,
        max_new_tokens: int = 256,
        temperature: float = 0.0,
        context_bob=None,
        compress_threshold: int = 3072,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.token_ids = token_ids
        self.embedder = embedder
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.device = next(model.parameters()).device
        self.max_positions = model.base_model.model.config.n_positions
        self.context_bob = context_bob or getattr(model, "context_bob", None)
        self.compress_threshold = compress_threshold

    def run(self, facts: list[str], question: str) -> ReasoningTrace:
        """Run reasoning on a question with given facts.

        1. Build FAISS store from facts
        2. Seed with <facts> block + question
        3. Generate token-by-token with <query> interception
        """
        # Build store
        store = VectorStore(dim=self.embedder.dim)
        fact_embeddings = self.embedder.embed_texts(facts)
        store.write(fact_embeddings)

        # Build seed text
        facts_block = "<facts>\n" + "\n".join(f"- {f}" for f in facts) + "\n</facts>"
        seed = f"{facts_block}\n<reason>\nQuestion: {question}\n"

        input_ids = self.tokenizer.encode(seed, return_tensors="pt").to(self.device)

        trace = ReasoningTrace(question=question, full_text=seed)
        query_token = self.token_ids["<query>"]
        end_query_token = self.token_ids["</query>"]
        end_reason_token = self.token_ids["</reason>"]

        collecting_query = False
        query_tokens = []

        # Track whether we're in compressed mode (using inputs_embeds)
        compressed_prefix = None

        for _ in range(self.max_new_tokens):
            # Compress context if approaching position limit
            if (self.context_bob is not None
                    and input_ids.shape[1] > self.compress_threshold
                    and compressed_prefix is None):
                input_ids, compressed_prefix = self._compress_context(input_ids)

            # Stop if we've hit the position embedding limit
            if input_ids.shape[1] >= self.max_positions:
                break

            # Forward pass (no KV cache for simplicity)
            with torch.no_grad():
                if compressed_prefix is not None:
                    base_model = self.model.base_model.model
                    suffix_embeds = base_model.transformer.wte(input_ids)
                    combined = torch.cat([compressed_prefix, suffix_embeds], dim=1)
                    pos_ids = torch.arange(combined.shape[1], device=self.device).unsqueeze(0)
                    outputs = self.model(inputs_embeds=combined, position_ids=pos_ids)
                else:
                    outputs = self.model(input_ids=input_ids)

            logits = outputs.logits[:, -1, :]  # (1, vocab_size)

            # Sample or argmax
            if self.temperature <= 0:
                next_token = logits.argmax(dim=-1, keepdim=True)  # (1, 1)
            else:
                probs = torch.softmax(logits / self.temperature, dim=-1)
                next_token = torch.multinomial(probs, 1)  # (1, 1)

            token_id = next_token.item()

            # Check for end of reasoning
            if token_id == end_reason_token:
                trace.full_text += self.tokenizer.decode([token_id])
                break

            if token_id == self.tokenizer.eos_token_id:
                break

            if collecting_query:
                # Always extend input_ids so the model sees the growing query
                input_ids = torch.cat([input_ids, next_token], dim=1)

                if token_id == end_query_token:
                    # Execute retrieval
                    query_text = self.tokenizer.decode(query_tokens).strip()
                    trace.queries_issued.append(query_text)
                    trace.full_text += query_text + "</query>"

                    # Embed query and retrieve
                    retrieved_text = self._retrieve(query_text, store, facts)
                    trace.facts_retrieved.append(retrieved_text)

                    # Inject "Retrieved: ..." — model generates Evidence/Update/Posterior
                    injection = f"\nRetrieved: {retrieved_text}\n"
                    trace.full_text += injection

                    # Re-encode with injected text
                    input_ids = self.tokenizer.encode(
                        trace.full_text, return_tensors="pt"
                    ).to(self.device)

                    collecting_query = False
                    query_tokens = []
                else:
                    query_tokens.append(token_id)
            elif token_id == query_token:
                collecting_query = True
                query_tokens = []
                trace.full_text += "<query>"
                input_ids = torch.cat([input_ids, next_token], dim=1)
            else:
                decoded = self.tokenizer.decode([token_id])
                trace.full_text += decoded
                input_ids = torch.cat([input_ids, next_token], dim=1)

        # Extract structured fields from generated text
        trace.answer = self._extract_answer(trace.full_text)
        trace.supports = self._extract_supports(trace.full_text)
        trace.calibration = self._extract_calibration(trace.full_text)
        return trace

    def _compress_context(self, input_ids: torch.Tensor):
        """Compress the first half of input_ids via Context Bob.

        Returns:
            new_input_ids: just the suffix (recent tokens)
            compressed_prefix: (1, C, D) compressed embeddings
        """
        T = input_ids.shape[1]
        split = T // 2

        base_model = self.model.base_model.model
        with torch.no_grad():
            prefix_embeds = base_model.transformer.wte(input_ids[:, :split])
            compressed, _ = self.context_bob(prefix_embeds)

        # Keep suffix as input_ids for continued token-by-token generation
        suffix_ids = input_ids[:, split:]
        return suffix_ids, compressed

    def _retrieve(
        self, query_text: str, store: VectorStore, facts: list[str]
    ) -> str:
        """Embed query, search FAISS, return top-1 fact text."""
        query_emb = self.embedder.embed_texts([query_text])  # (1, dim)
        sims, indices, _ = store.query(query_emb, k=1)

        if indices.size == 0 or indices[0, 0] < 0:
            return "(no relevant fact found)"

        fact_idx = indices[0, 0]
        if fact_idx < len(facts):
            return facts[fact_idx]
        return "(index out of range)"

    @staticmethod
    def _extract_answer(text: str) -> str:
        """Extract the Answer: line from generated text."""
        for line in text.split("\n"):
            if line.strip().startswith("Answer:"):
                return line.strip()[len("Answer:"):].strip()
        return ""

    @staticmethod
    def _extract_supports(text: str) -> list[str]:
        """Extract Support: level values from generated text."""
        supports = []
        for line in text.split("\n"):
            line = line.strip()
            if line.startswith("Support:"):
                supports.append(line[len("Support:"):].strip())
        return supports

    @staticmethod
    def _extract_calibration(text: str) -> str:
        """Extract Calibration: label from generated text."""
        for line in text.split("\n"):
            line = line.strip()
            if line.startswith("Calibration:"):
                return line[len("Calibration:"):].strip()
        return ""


class DualBobInference:
    """Two-Bob inference: Reasoning Bob formulates queries and answers,
    Bayesian Bob evaluates evidence. They share one base GPT-2 and swap
    LoRA weights at phase boundaries.

    Phase transitions:
      - After Retrieved: injection → swap to Bayesian Bob
      - After Bayesian Bob generates Support: line → swap to Reasoning Bob
    """

    def __init__(
        self,
        model,
        tokenizer: GPT2Tokenizer,
        token_ids: dict[str, int],
        embedder: FactEmbedder | APIEmbedder,
        reasoning_ckpt: str,
        bayesian_ckpt: str,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.token_ids = token_ids
        self.embedder = embedder
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.device = next(model.parameters()).device
        self.max_positions = model.base_model.model.config.n_positions

        # Load both LoRA weight sets (only the LoRA params differ between Bobs)
        r_ckpt = torch.load(reasoning_ckpt, weights_only=True)
        b_ckpt = torch.load(bayesian_ckpt, weights_only=True)
        self._reasoning_lora = {
            k: v.to(self.device) for k, v in r_ckpt["lora_state_dict"].items()
        }
        self._bayesian_lora = {
            k: v.to(self.device) for k, v in b_ckpt["lora_state_dict"].items()
        }

        # Build name->param lookup for fast swapping
        self._param_map = dict(model.named_parameters())
        self._current_role: Optional[str] = None

    def _set_role(self, role: str) -> None:
        """Hot-swap LoRA weights. Only copies ~4.5M params — fast."""
        if role == self._current_role:
            return
        lora = self._reasoning_lora if role == "reasoning" else self._bayesian_lora
        for k, v in lora.items():
            if k in self._param_map:
                self._param_map[k].data.copy_(v)
        self._current_role = role

    def _run_bayesian_assessment(
        self, question: str, query: str, retrieved: str, max_tokens: int = 80,
    ) -> tuple[str, str, str]:
        """Run Bayesian Bob in its own format. Returns (evidence, update, support)."""
        self._set_role("bayesian")
        prompt = f"Question: {question}\nQuery: {query}\nRetrieved: {retrieved}\n---\n"
        ids = self.tokenizer.encode(prompt, return_tensors="pt").to(self.device)

        newline_id = self.tokenizer.encode("\n")[0]
        generated_ids = []
        current = ids
        found_support = False

        for _ in range(max_tokens):
            with torch.no_grad():
                out = self.model(input_ids=current)
            next_id = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            token_id = next_id.item()

            if token_id == self.tokenizer.eos_token_id:
                break

            generated_ids.append(token_id)
            current = torch.cat([current, next_id], dim=1)

            text_so_far = self.tokenizer.decode(generated_ids)
            if "Support:" in text_so_far:
                found_support = True
            if found_support and token_id == newline_id:
                break

        text = self.tokenizer.decode(generated_ids)

        evidence, update, support = "", "", ""
        from reason.unified_schema import VALID_SUPPORT
        for line in text.split("\n"):
            line = line.strip()
            if line.startswith("Evidence:"):
                evidence = line[len("Evidence:"):].strip()
            elif line.startswith("Update:"):
                update = line[len("Update:"):].strip()
            elif line.startswith("Support:"):
                raw = line[len("Support:"):].strip()
                for s in VALID_SUPPORT:
                    if raw.startswith(s):
                        support = s
                        break
                if not support:
                    support = raw.split()[0] if raw else "neutral"

        return evidence, update, support

    def run(self, facts: list[str], question: str) -> ReasoningTrace:
        """Run dual-Bob reasoning.

        1. Reasoning Bob generates: Known/Unknown/<query>
        2. FAISS retrieval
        3. Bayesian Bob assesses in its OWN format (isolated prompt)
        4. Assessment injected back into Reasoning Bob's trace
        5. Reasoning Bob decides: retry or Answer/Calibration
        """
        store = VectorStore(dim=self.embedder.dim)
        fact_embeddings = self.embedder.embed_texts(facts)
        store.write(fact_embeddings)

        facts_block = "<facts>\n" + "\n".join(f"- {f}" for f in facts) + "\n</facts>"
        seed = f"{facts_block}\n<reason>\nQuestion: {question}\n"

        self._set_role("reasoning")
        input_ids = self.tokenizer.encode(seed, return_tensors="pt").to(self.device)

        trace = ReasoningTrace(question=question, full_text=seed)
        query_token = self.token_ids["<query>"]
        end_query_token = self.token_ids["</query>"]
        end_reason_token = self.token_ids["</reason>"]

        collecting_query = False
        query_tokens = []

        for _ in range(self.max_new_tokens):
            if input_ids.shape[1] >= self.max_positions:
                break

            with torch.no_grad():
                outputs = self.model(input_ids=input_ids)

            logits = outputs.logits[:, -1, :]

            if self.temperature <= 0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                probs = torch.softmax(logits / self.temperature, dim=-1)
                next_token = torch.multinomial(probs, 1)

            token_id = next_token.item()

            if token_id == end_reason_token:
                trace.full_text += self.tokenizer.decode([token_id])
                break

            if token_id == self.tokenizer.eos_token_id:
                break

            if collecting_query:
                input_ids = torch.cat([input_ids, next_token], dim=1)
                if token_id == end_query_token:
                    query_text = self.tokenizer.decode(query_tokens).strip()
                    trace.queries_issued.append(query_text)
                    trace.full_text += query_text + "</query>"

                    # Retrieve
                    retrieved_text = self._retrieve(query_text, store, facts)
                    trace.facts_retrieved.append(retrieved_text)

                    # Run Bayesian Bob assessment in its own format
                    evidence, update, support = self._run_bayesian_assessment(
                        question, query_text, retrieved_text,
                    )
                    trace.supports.append(support)

                    # Inject assessment back into Reasoning Bob's trace
                    assessment = (
                        f"\nRetrieved: {retrieved_text}"
                        f"\nEvidence: {evidence}"
                        f"\nUpdate: {update}"
                        f"\nSupport: {support}\n"
                    )
                    trace.full_text += assessment

                    # Switch back to Reasoning Bob and re-encode full trace
                    self._set_role("reasoning")
                    input_ids = self.tokenizer.encode(
                        trace.full_text, return_tensors="pt"
                    ).to(self.device)

                    collecting_query = False
                    query_tokens = []
                else:
                    query_tokens.append(token_id)
            elif token_id == query_token:
                collecting_query = True
                query_tokens = []
                trace.full_text += "<query>"
                input_ids = torch.cat([input_ids, next_token], dim=1)
            else:
                decoded = self.tokenizer.decode([token_id])
                trace.full_text += decoded
                input_ids = torch.cat([input_ids, next_token], dim=1)

        trace.answer = self._extract_answer(trace.full_text)
        trace.calibration = self._extract_calibration(trace.full_text)
        return trace

    def _retrieve(self, query_text: str, store: VectorStore, facts: list[str]) -> str:
        """Embed query, search FAISS, return top-1 fact text."""
        query_emb = self.embedder.embed_texts([query_text])
        sims, indices, _ = store.query(query_emb, k=1)
        if indices.size == 0 or indices[0, 0] < 0:
            return "(no relevant fact found)"
        fact_idx = indices[0, 0]
        if fact_idx < len(facts):
            return facts[fact_idx]
        return "(index out of range)"

    @staticmethod
    def _extract_answer(text: str) -> str:
        for line in text.split("\n"):
            if line.strip().startswith("Answer:"):
                return line.strip()[len("Answer:"):].strip()
        return ""

    @staticmethod
    def _extract_supports(text: str) -> list[str]:
        supports = []
        for line in text.split("\n"):
            line = line.strip()
            if line.startswith("Support:"):
                supports.append(line[len("Support:"):].strip())
        return supports

    @staticmethod
    def _extract_calibration(text: str) -> str:
        for line in text.split("\n"):
            line = line.strip()
            if line.startswith("Calibration:"):
                return line[len("Calibration:"):].strip()
        return ""
