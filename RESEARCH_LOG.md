# MultiBob Research Log

## Thesis
A small model (frozen GPT-2) with curated context outperforms the same model with raw context. Only the filter and retriever are trained; the reasoner stays frozen.

---

## Run 1: Baseline Training (plain Adam)

**Config:** Adam, lr=1e-3, 200 chunks, context_window=8, 5 epochs, no shuffle

**Motivation:** First training run to see if the pipeline works at all.

**Bug fix:** `evaluate_baseline` used `out.loss` (HuggingFace attribute style) but `Reasoner.forward()` returns a dict. Fixed to `out["loss"]`.

**Results:**
| Epoch | Pipeline Loss | Delta |
|-------|-------------|-------|
| 1 | 3.7805 | -0.0301 |
| 2 | 3.7819 | -0.0288 |
| 3 | 3.7980 | -0.0127 |
| 4 | 3.8114 | +0.0007 |
| 5 | 3.8053 | -0.0054 |

Baseline: 3.8107. Best delta: **-0.0301** (epoch 1).

**Observations:** Small signal, unstable. Peaks at epoch 1 then partially regresses. Suggests overshoot from high LR and too little data (200 chunks = 25k tokens out of 135k available).

---

## Run 2: Tuned Hyperparameters (plain Adam)

**Config:** Adam, lr=3e-4, 1057 chunks (full novel), context_window=16, 10 epochs, no shuffle

**Changes:** Lower LR (1e-3 -> 3e-4), 5x more data (200 -> 1057 chunks), larger context window (8 -> 16), added `--max-chunks` CLI flag.

**Motivation:** Address overshoot (lower LR), give retriever more history (larger window), use all available training data.

**Results:**
| Epoch | Pipeline Loss | Delta |
|-------|-------------|-------|
| 1 | 3.7647 | -0.1003 |
| 2 | 3.7379 | -0.1272 |
| 3 | 3.9360 | +0.0710 |
| 5 | 3.6931 | -0.1720 |
| 7 | 3.6497 | -0.2153 |
| 9 | 3.6295 | **-0.2355** |
| 10 | 3.6414 | -0.2236 |

Baseline: 3.8650. Best delta: **-0.2355** (epoch 9). 6.1% loss reduction.

**Observations:** Strong signal. Epoch 3 blip (retriever confidently retrieving wrong context early in training). Slight uptick at epoch 10 suggests overfitting to fixed chunk ordering.

---

## Run 3: AdamW + Cosine Schedule + Gradient Accumulation + Context Shuffle

**Config:** AdamW (wd=0.01), lr=3e-4, cosine schedule (warmup=50), grad accumulation (4 steps), shuffled training order + jittered context window size, 1057 chunks, context_window=16, 10 epochs

**Changes from Run 2:**
- Adam -> AdamW with weight decay 0.01
- Added cosine LR schedule with linear warmup (50 steps)
- Gradient accumulation over 4 steps (effective batch size 4x)
- Training order shuffled each epoch
- Context window jittered between half and full size
- Best-checkpoint saving

**Motivation:** Weight decay for regularization, cosine schedule for smooth LR decay, grad accum for more stable gradients, context shuffle to prevent memorizing chunk adjacency ("chunk 7 always precedes chunk 8").

**Results:**
| Epoch | Pipeline Loss | Delta | LR |
|-------|-------------|-------|-----|
| 1 | 3.7696 | -0.0954 | 3.00e-04 |
| 3 | 3.7416 | -0.1234 | 2.96e-04 |
| 5 | 3.7463 | -0.1187 | 2.89e-04 |
| 7 | 3.7092 | -0.1559 | 2.79e-04 |
| 9 | 3.6934 | -0.1716 | 2.65e-04 |
| 10 | 3.6697 | **-0.1953** | 2.57e-04 |

Baseline: 3.8650. Best delta: **-0.1953** (epoch 10).

**Observations:** Epoch 3 blip eliminated — smooth monotonic improvement. Still improving at epoch 10, hasn't plateaued. Smaller best delta than Run 2 (-0.20 vs -0.24) but much healthier curve. Run 2's higher number may be lucky overshoot.

---

## Run 4: Gradient Path Fix (filter gradients through FAISS)

**Config:** Same as Run 3, plus gradient-carrying tensor buffer in VectorStore.

**Changes:** VectorStore keeps parallel tensor buffer alongside numpy. Filter importance scores are multiplied into stored embeddings (`weighted = selected * selected_scores`). Retriever uses tensor versions (with grad graph) instead of numpy conversions from FAISS.

**Motivation:** The filter gets no gradient signal because `selected.detach().cpu().numpy()` breaks the graph. Fix: FAISS finds indices, but retriever receives the original score-weighted tensors.

**Results:**
| Epoch | Pipeline Loss | Delta |
|-------|-------------|-------|
| 1 | 3.7699 | -0.0951 |
| 2 | 3.7816 | -0.0834 |
| 4 | 3.7706 | -0.0944 |
| 5 | 3.9401 | +0.0751 |
| 7 | 3.9465 | +0.0815 |
| 10 | 3.9040 | +0.0390 |

Baseline: 3.8650. Best delta: **-0.0951** (epoch 1). **Collapsed after epoch 4.**

**Observations:** Gradient fix backfired. Train loss keeps dropping but eval diverges from epoch 5 — classic train/eval gap. Root cause: mismatch between FAISS search space (unweighted numpy) and retriever input (score-weighted tensors). FAISS says "these are nearest neighbors" but retriever sees them at different magnitudes. Filter gradient signal is optimizing weighting in ways that conflict with FAISS's similarity notion.

**Decision:** Reverted gradient fix. The naive multiplication approach doesn't work. Proper fix would need decoupled scoring (pass scores as separate attention weights, not baked into embeddings) or a differentiable memory that doesn't use FAISS for the forward pass.

---

## Run 5: Diagnostic Evaluation

**Motivation:** Understand what each component is actually doing. Built `eval_diagnostics.py` to measure filter scores, store diversity, retriever confidence/similarity/iterations.

**Key finding: The filter is completely dead.**

| Metric | Trained | Untrained (random init) |
|--------|---------|------------------------|
| Score mean | 0.5008 | 0.4980 |
| Score std | 0.0000011 | 0.0000011 |
| Pass rate | 100% | 100% |
| Tokens stored | 6400/6400 | 6400/6400 |

Every token gets score ~0.50 with zero variance. Trained and untrained are indistinguishable. The filter outputs a flat constant — stores everything, filters nothing. The 0.3 threshold is never triggered.

Retriever confidence also pinned at ~0.50 (coin flip). Early-stopping 98-100% of the time.

**Conclusion:** The entire -0.20 loss improvement comes from the retriever's slot attention learning to compress retrieved embeddings into useful context tokens. The filter is a passthrough. The confidence head is decoration.

---

## Run 6: Duplicate Chunks (testing filter learning)

**Config:** Same as Run 3, plus `--dupe-ratio 0.5` (50% of context window padded with random duplicate chunks).

**Motivation:** In a novel, every token is equally "important" — no redundancy for the filter to learn from. Adding duplicate chunks creates a clear signal: dupes are redundant, unique chunks are not. If the filter can learn anything, this should show it.

**Results:**
| Epoch | Pipeline Loss | Delta |
|-------|-------------|-------|
| 1 | 3.7687 | -0.0963 |
| 5 | 3.6996 | -0.1654 |
| 9 | 3.6653 | **-0.1997** |
| 10 | 3.6688 | -0.1962 |

Baseline: 3.8650. Best delta: **-0.1997**.

**Diagnostics on trained weights:** Filter still dead. Scores flat at 0.4997, std 0.000001. 100% pass rate. Identical to untrained.

**Conclusion:** Even with 50% redundant context, the filter cannot learn without gradient signal. The broken gradient path (FAISS detach) means the filter has no way to know whether its scoring helped or hurt downstream loss.

---

## Run 7: Chunk-Level Novelty Gating

**Config:** Same as Run 6 (with dupes), plus chunk-level novelty check before filtering.

**Changes:** Before storing, pool the chunk to a single vector and query the store. If max cosine similarity >= 0.7 (passage already well-represented), skip the entire chunk. Only novel chunks get filtered and stored.

**Motivation:** Previous per-token novelty approach was wrong — `wte` embeddings are not contextual, so "the" has the same embedding everywhere. Per-token novelty = vocabulary dedup, not semantic dedup. Chunk-level is the right granularity: "have I seen a passage like this?"

**Results:**
| Epoch | Pipeline Loss | Delta |
|-------|-------------|-------|
| 1 | 3.7922 | -0.0728 |
| 5 | 3.7023 | -0.1627 |
| 9 | 3.6777 | -0.1873 |
| 10 | 3.6749 | **-0.1901** |

Baseline: 3.8650. Best delta: **-0.1901**.

**Observations:** Comparable to Run 6 (no novelty gating). The 0.7 novelty threshold barely fires because sequential novel chapters have low pairwise similarity (~0.29 mean). The gating isn't hurting but isn't helping — this data doesn't have enough actual redundancy to test it properly.

---

## Summary Table

| Run | Optimizer | Shuffle | Grad Fix | Dupes | Novelty | Best Delta | Notes |
|-----|-----------|---------|----------|-------|---------|-----------|-------|
| 1 | Adam | no | no | no | no | -0.0301 | 200 chunks, too little data |
| 2 | Adam | no | no | no | no | -0.2355 | Full data, possible lucky run |
| 3 | AdamW | yes | no | no | no | -0.1953 | Smoothest curve, still improving |
| 4 | AdamW | yes | yes | no | no | -0.0951 | Collapsed — reverted |
| 6 | AdamW | yes | no | 50% | no | -0.1997 | Filter still dead |
| 7 | AdamW | yes | no | 50% | chunk | -0.1901 | Novelty gate barely fires |

---

## Run 8: 20 Epoch Extended Run

**Config:** Same as Run 7 (AdamW, cosine schedule, grad accum, shuffle, chunk-level novelty, 50% dupes), but 20 epochs instead of 10. Cosine schedule spans full 20 epochs (16580 total steps).

**Motivation:** Runs 3/6/7 all still improving at epoch 10. Does the curve plateau or keep going?

**Results:**
| Epoch | Pipeline Loss | Delta | LR |
|-------|-------------|-------|-----|
| 1 | 3.7751 | -0.0899 | 3.00e-04 |
| 5 | 3.7147 | -0.1503 | 2.97e-04 |
| 10 | 3.6809 | -0.1841 | 2.89e-04 |
| 15 | 3.6464 | -0.2186 | 2.75e-04 |
| 17 | 3.6534 | -0.2116 | 2.68e-04 |
| 19 | 3.6445 | **-0.2205** | 2.61e-04 |
| 20 | 3.6536 | -0.2114 | 2.57e-04 |

Baseline: 3.8650. Best delta: **-0.2205** (epoch 19).

**Observations:**
- Three phases: fast learning (ep 1-5), steady improvement (ep 5-10), second wind (ep 10-15), plateau (ep 15-20).
- Train loss flattened at ~3.80 from epoch 15 while eval kept improving — cosine decay is letting the retriever fine-tune without overshooting.
- First real overfitting sign at epoch 20 (delta -0.2205 → -0.2114).
- Best checkpoint at epoch 19.
- Confirms the -0.22 range seen in Run 2 was not a fluke — this run reaches the same level with cleaner training.

---

## Run 9: Architecture v2 — Filter-biased Slot Attention (stripped down)

**Architecture changes:**
- Removed: confidence head, iterative retrieval loop, query refinement GRU
- Filter moved from ingestion-time (write gate) to retrieval-time (attention bias)
- `process_context` now stores ALL token embeddings, no filtering at ingestion
- Filter scores retrieved vectors, used as pre-softmax attention bias in slot attention
- Gradient path: loss → slot attention → filter scores → filter params

**Config:** AdamW, 20 epochs, same hyperparams as Run 8. Three moving parts: store, retrieve, compress.

**Results:** Best delta **-0.2281** (epoch 20), still improving. Comparable to Run 8 (-0.2205).

**Filter diagnostic:** Still dead. Score std 0.000020 (vs 0.000001 untrained). 20x more variance but still negligible — vanishing gradient through softmax with near-uniform inputs.

---

## Run 9b: Ablation Study (v2 architecture)

**Built `eval_ablations.py`** to test what's actually driving the improvement.

| Condition | Loss | Delta vs Baseline | vs Full Pipeline |
|---|---|---|---|
| Baseline (bare GPT-2) | 3.7897 | --- | --- |
| Full pipeline (real context) | 3.5466 | **-0.2431** | --- |
| Empty store (soft prompt only) | 3.7193 | -0.0704 | +0.1727 |
| Random vectors in store | 3.6555 | -0.1342 | +0.1090 |
| Wrong context (other part of novel) | 3.5499 | -0.2398 | +0.0034 |

**Context token pairwise similarity across inputs: 1.0000**

**Conclusion: The entire improvement is a learned soft prompt.**

The context tokens are *identical* for every input. The slot attention's `context_slots` parameter learned a static prefix that improves GPT-2 by -0.24 regardless of what's retrieved. The residual connection (`context = attention_output + slots`) gave the optimizer a cheat path — push all information into the learned constant, let the attention output go to zero.

Wrong context matches full pipeline (delta -0.2398 vs -0.2431), proving the retrieval content doesn't matter. The system learned prompt tuning, not retrieval-augmented generation.

---

## Run 10: Architecture v3 — Cross-attention, No Residual

**Architecture changes:**
- Removed learned `context_slots` — replaced with input embeddings as attention queries
- Input cross-attends to retrieved memories (input-dependent by construction)
- Compression via learned queries over cross-attention output
- No residual connection — context tokens must come from retrieved content
- Empty store → zero context tokens (no cheat path)

**Motivation:** Force context tokens to depend on retrieved content. Constant queries retrieve the same thing every time. Residual lets model bypass retrieval. Remove both.

**Results:**
| Epoch | Pipeline Loss | Delta |
|-------|-------------|-------|
| 1 | 3.7793 | -0.0857 |
| 8 | 3.7522 | **-0.1128** |
| 13 | 3.8659 | +0.0009 |
| 20 | 3.8101 | -0.0549 |

Baseline: 3.8650. Best delta: **-0.1128** (epoch 8). Degrades after epoch 8.

**Ablation results:**

| Condition | Loss | Delta |
|---|---|---|
| Baseline | 3.7897 | --- |
| Full pipeline | 3.7003 | -0.0894 |
| Empty store | 5.9163 | +2.1266 |
| Random store | 5.0342 | +1.2445 |
| Wrong context | 3.6442 | **-0.1454** |

**Context token pairwise similarity: 1.0000** (still!)

**Key findings:**
1. Empty store is catastrophic — zeros as context tokens break GPT-2's positional calibration.
2. Random store also catastrophic — garbage context tokens.
3. **Wrong context BETTER than right context** (-0.15 vs -0.09). The system doesn't care WHICH text is in the store.
4. Context tokens still identical across inputs despite cross-attention.
5. The cross-attention learned to extract a generic useful prefix from ANY text embeddings — a softer cheat than learned constants, but same outcome.

---

## Run 11: Architecture v4a — Contextual Embeddings (broken)

**Change:** `get_embeddings` switched from `wte` lookup to layer 6 hidden states.

**Result:** Catastrophic — loss 5+ (delta +1.2 to +1.9). The reasoner's forward pass also used `get_embeddings` for its own input, so GPT-2 was receiving mid-layer hidden states instead of wte embeddings. Immediately abandoned.

---

## Run 12: Architecture v4b — Contextual Embeddings (fixed)

**Architecture changes:**
- Added `get_contextual_embeddings()` — runs tokens through frozen GPT-2 transformer, returns layer 6 hidden states
- `get_embeddings()` reverted to `wte` (used by reasoner for its own forward pass)
- `process_context` and retrieval query use contextual embeddings
- Reasoner input still uses wte
- Same v3 cross-attention architecture (no residual, no learned slots)

**Motivation:** wte embeddings are non-contextual lookups. "the" has the same embedding everywhere. Contextual embeddings from the transformer encode position and meaning — different occurrences of "the" get different representations. Should make retrieval semantic rather than vocabulary-based.

**Config:** 20 epochs, same hyperparams.

**Results:**
| Epoch | Pipeline Loss | Delta |
|-------|-------------|-------|
| 1 | 3.7999 | -0.0651 |
| 5 | 3.7553 | -0.1098 |
| 9 | 3.6985 | -0.1665 |
| 14 | 3.6827 | -0.1823 |
| 16 | 3.6685 | **-0.1965** |
| 20 | 3.6763 | -0.1887 |

Baseline: 3.8650. Best delta: **-0.1965** (epoch 16).

**Ablation results:**

| Condition | Loss | Delta vs Baseline | vs Full Pipeline |
|---|---|---|---|
| Baseline | 3.7897 | --- | --- |
| Full pipeline | 3.6146 | -0.1750 | --- |
| Empty store | 5.9163 | +2.1266 | +2.3017 |
| Random store | 5.2708 | +1.4811 | +1.6562 |
| Wrong context | 3.6258 | -0.1639 | +0.0111 |

**Context token pairwise similarity: 0.9994** (was 1.0000 in v3)

**Key findings:**
1. Context tokens are no longer perfectly identical — similarity dropped from 1.0000 to 0.9994. Small but first sign of input-dependent behavior.
2. Full pipeline slightly beats wrong context for the first time (delta -0.175 vs -0.164). In v3, wrong context was BETTER. Contextual embeddings are making the system marginally prefer correct context.
3. Still mostly a fixed prefix — the 0.0111 gap between right and wrong context is small.
4. Improvement over v3 (wte cross-attention): best delta -0.1965 vs -0.1128. Contextual embeddings provide a stronger signal.

**Comparison: right vs wrong context across architectures:**

| Architecture | Right Context | Wrong Context | Gap |
|---|---|---|---|
| v2 (slot attention + wte) | -0.2431 | -0.2398 | 0.003 (right barely better) |
| v3 (cross-attn + wte) | -0.0894 | -0.1454 | -0.056 (wrong BETTER) |
| v4b (cross-attn + contextual) | -0.1750 | -0.1639 | **0.011 (right better)** |

Directionally correct — contextual embeddings are the only variant where the right context consistently beats wrong context, even if by a small margin.

---

## Key Insight: Why Context Tokens Are Always (Nearly) Fixed

Every architecture variant converges to producing nearly identical context tokens regardless of input. Root causes:

1. **Dense store:** With 2000+ embeddings, top-k retrieval returns similar sets regardless of query. Nearest neighbors look alike in a dense store.

2. **Easier optimization:** A fixed prefix is a simpler function to learn than input-dependent retrieval. The loss landscape makes the fixed-prefix solution a strong attractor.

3. **Embedding quality (partially addressed):** Contextual embeddings (v4b) cracked this slightly — context similarity dropped from 1.000 to 0.999. Still dominant but no longer total.

---

## Summary: What Actually Works vs What's Decoration

**Works:**
- Learned compression of store content into prefix tokens. Worth -0.17 to -0.20 loss depending on architecture.
- Contextual embeddings produce marginally input-dependent context and slight preference for correct context.

**Not yet working:**
- Filter (dead — no gradient signal even with retrieval-time scoring)
- Content-dependent retrieval (system still mostly converges to fixed prefix)

**The thesis is partially supported.** Contextual embeddings (v4b) show the first evidence that correct context helps more than wrong context, but the effect is small (0.01 gap). The bulk of the improvement still comes from learned compression, not content curation.

---

## Run 13: Prompt Tuning Baseline (no retrieval)

**Architecture:** `nn.Parameter(1, 16, 768)` prepended directly to GPT-2 input. No store, no retrieval, no filter. Only 12,288 trainable parameters.

**Motivation:** Establish the floor. If learned prefix tokens without any store or retrieval match the pipeline's delta, then the retrieval machinery adds zero value.

**Config:** 20 epochs, lr=3e-4, AdamW (wd=0.01), cosine schedule (warmup=50), grad accum 4 steps. Same training data (1000 chunks, 128 tokens).

**Results:**
| Epoch | Prompt Loss | Delta |
|-------|------------|-------|
| 1 | 3.9425 | +0.0932 |
| 3 | 3.8045 | -0.0448 |
| 5 | 3.7805 | -0.0687 |
| 10 | 3.7604 | -0.0888 |
| 15 | 3.7506 | -0.0987 |
| 20 | 3.7485 | **-0.1008** |

Baseline: 3.8493. Best delta: **-0.1008** (epoch 19-20, converged).

**Parameter efficiency comparison:**

| Setup | Trainable Params | Best Delta | Delta per 1K params |
|-------|-----------------|------------|---------------------|
| Prompt tuning | 12,288 | -0.1008 | -8.20 |
| MultiBob pipeline | 3,555,076 (289x) | -0.1965 | -0.055 |

**Verdict:** 289x more parameters buys only 2x more delta. Prompt tuning is **149x more parameter-efficient** at the same task.

Combined with ablation evidence (context token similarity 0.9994-1.0000, wrong context matching right context), this confirms: **the MultiBob pipeline is doing prompt tuning through an unnecessarily complex parameterization.** The retriever acts as a 3.5M parameter function that maps any input to nearly the same output. The store and FAISS index are dead weight.

---

## Conclusions

1. **Retrieval adds zero demonstrated value.** All delta comes from learned prefix optimization (prompt tuning). The retrieval machinery (store → FAISS → retrieve → cross-attention → compress) converges to a constant function.

2. **The fundamental bottleneck is gradient signal.** Next-token prediction loss is too diffuse to teach content selection. A fixed prefix gets direct, strong gradient on every token. Content-dependent retrieval requires credit assignment through: frozen model → cross-attention → retrieval scoring — too indirect.

3. **Filter is completely dead.** No architecture variant produced non-trivial filter scores. The FAISS detachment kills any gradient path.

4. **Contextual embeddings show a crack.** v4b reduced context similarity from 1.0000 to 0.9994 and produced a 0.011 gap favoring correct context. Tiny but directionally correct — first evidence that retrieval COULD add value with better training signal.

---

## Open Questions / Next Steps

1. **Contrastive chunk embedder:** Train a small model on next-chunk prediction (contrastive loss) to get better retrieval embeddings. Direct gradient on "which chunk is next" rather than diffuse next-token prediction.

2. **Longer text / distant context:** Test on 100+ chunks where relevant context exceeds GPT-2's 1024 token window. The pipeline's value proposition is strongest when the model literally cannot see the relevant context.

3. **Scale:** GPT-2 small (12 layers, 768 dim) may be too small for contextual embeddings to carry enough discriminative information.

4. **Alternative training signals:** Auxiliary losses on retrieval quality (e.g., retrieved chunk should predict next chunk better than random chunk). Supervised retrieval targets rather than end-to-end backprop through frozen model.

4. **End goal context:** For continuously learning LLM with unlimited context, the store must grow indefinitely. Need to test with much larger stores and longer text sequences where retrieval selectivity actually matters.

---

## Phase 2: REASON — Explicit Retrieval-Augmented Reasoning

**Motivation:** Phase 1 proved that implicit retrieval training converges to prompt tuning. The model never learns to *use* retrieved context as tool output — it just learns a fixed prefix. Phase 2 takes a fundamentally different approach: teach the model explicit structured reasoning with retrieval as a tool call.

### Architecture

- GPT-2 Medium (355M params), frozen except for LoRA adapters (~1.2% trainable)
- 6 special tokens: `<facts>`, `</facts>`, `<reason>`, `</reason>`, `<query>`, `</query>`
- Teacher-forced training with loss masking on `<facts>` block and `Retrieved:` lines
- FAISS IndexFlatIP (cosine similarity) for retrieval at inference time
- Autoregressive inference with `<query>` token interception → FAISS retrieval → text injection

### Run P2-1: Weight-Tied lm_head Discovery

GPT-2 ties `wte` (input embeddings) and `lm_head` (output projection) weights. When LoRA freezes `wte`, the output logits for new special token IDs use frozen random vectors — the model literally cannot produce high logits for `<query>`.

**Fix:** Separate `SpecialTokenEmbeddings` module (6 learnable vectors). Two hooks:
1. wte forward hook: replaces input embeddings for special token IDs
2. lm_head patch: recomputes output logits for special positions via `hidden_states @ special_emb.weight.T`

**Result:** Overfit test on 10 seed examples — loss dropped from 0.80 plateau to 0.0001 after fix.

---

### Run P2-2: Level 1 Training (494 examples, 1-hop retrieval)

**Config:** 494 generated L1 examples, 10 epochs, lr=2e-4, AdamW, cosine schedule.

**Results:** val_loss converged ~0.55. Template validity: 100%. Termination: 100%.

**Retrieval accuracy depends heavily on embedder:**

| Embedder | Top-1 Accuracy |
|----------|---------------|
| GPT-2 Medium (frozen layer-12) | 26% |
| Nomic v1.5 | 76% |
| Qwen3 Embedding 8B | 82% |

Added `APIEmbedder` class for external embedding models via OpenAI-compatible API.

---

### Run P2-3: Combined L1+L2 Training (946 examples)

**Config:** 494 L1 (1-hop) + 452 L2 (2-hop), 10 epochs, best val_loss: 0.7216 (epoch 6).

**Evaluation (Qwen3 embedder):**

| Metric | Level 1 | Level 2 |
|--------|---------|---------|
| Template validity | 100% | 100% |
| Termination | 100% | 100% |
| Query count accuracy | 80% | 40% |
| Retrieval top-1 | 44% | 36% |

**Key observations:**
- Structure is perfect — model reliably generates Known → Unknown → `<query>` → Retrieved → Answer chains
- L1 works well — sensible queries, correct answers
- Many retrieval "misses" are actually valid alternate facts (strict index matching understates quality)
- **L2 chain decomposition is weak** — model shortcuts to 1 query ~60% of the time
- When L2 does chain correctly, the chains are proper 2-hop reasoning

---

### Run P2-4: Adding Unanswerable Examples

**Config:** 494 L1 + 452 L2 + 51 L5 (unanswerable) = 997 examples, 12 epochs, best val_loss: 0.7060 (epoch 8).

**Problem:** Model hallucates answers for unanswerable questions instead of saying "I can't answer this." With only 51/997 unanswerable examples, the "always answer" pattern dominates.

Failure examples:
- "The French Revolution began in 1648" (hallucinated from wrong retrieved fact)
- "Sarah's cat is a cat" (nonsensical)
- "The dough should be kneaded at 65-75C" (invented)

The model also tries multiple queries for unanswerable cases (not bad — shows persistence), but never learns to output "cannot answer."

---

### Current: Confidence Checkpoints (v2 data generation)

**Hypothesis:** Adding a `Confidence: sufficient/insufficient` checkpoint after each retrieval will:
1. Force the model to evaluate whether retrieved info actually answers the question
2. Make it harder to hallucinate (must explicitly claim "sufficient" before answering)
3. Teach L2 chain decomposition (must say "insufficient" to justify second query)
4. Teach unanswerable detection (say "insufficient — irrelevant" then decline to answer)

**Template format:**
```
<query>John department management</query>
Retrieved: Marketing Director John manages all advertising campaigns.
Confidence: insufficient — found John's department but not the budget.
Known: John manages the marketing department.
Unknown: What is the marketing department budget?
<query>marketing department budget</query>
Retrieved: The marketing department budget was approved at $50,000.
Confidence: sufficient — the budget is now known.
Answer: John's department budget is $50,000.
```

For unanswerable:
```
<query>gym membership price</query>
Retrieved: The park has a jogging trail that is 3 miles long.
Confidence: insufficient — irrelevant, the fact is about a jogging trail, not gym costs.
Answer: The available facts do not contain information about gym membership costs.
```

**Data generation:** Using Qwen3.5-35B-A3B via LM Studio with structured output (JSON schema). Generating 500 L1 + 500 L2 + 200 L5 with confidence field. Disabling unified KV cache in LM Studio dramatically improves time-to-first-token for parallel requests.

### Synthetic Data Generation Notes

- LM Studio `response_format` JSON schema enforces structure
- Qwen3.5-35B-A3B: best quality, moderate speed
- Qwen3-VL-8B: 100% success rate on test batches but stalls under concurrent load
- Pydantic validation catches malformed examples; retry with fresh seed topic
- Step count enforcement: `len(steps) == level` for levels 1-3, exactly 1 for level 5

---

## Phase 2.5: Unified REASON + Bayesian Schema

**Motivation:** The confidence checkpoint approach (P2-4) answered question 3 above: yes, move to full Bayesian reasoning. Simple `sufficient/insufficient` confidence was too coarse — the model memorized "always sufficient" and hallucinated answers. The unified schema merges structured retrieval (Known/Unknown/Query/Retrieved) with Bayesian belief tracking (Evidence/Update/Posterior/Calibration) into a single reasoning trace.

### Unified Template

```
<facts>
- fact 1
- fact 2
</facts>
<reason>
Question: ...
Prior: initial assessment. P=0.XX

Known: nothing
Unknown: what we need
<query>search terms</query>
Retrieved: exact fact text
Evidence: what this tells us
Update: how this changes belief
Posterior: P=0.XX

[repeat if posterior too low]

Answer: ...
Calibration: certain/high/moderate/low/insufficient
</reason>
```

**Calibration bins (v1-v4, float-based):** certain (≥0.95), high (0.85-0.95), moderate (0.65-0.85), low (0.40-0.65), insufficient (<0.40). Auto-computed from final posterior.

**v5+ switched to categorical support levels** (see "Floats → Categorical Support" below).

**Key schema validations:** 3-10 facts, retrieved_text must match facts[index] exactly (LLMs paraphrase — auto-fixed during generation), answerable examples must end with strong_support, unanswerable examples must not have supportive steps.

### Data Generation

Pipeline: `reason/generate_unified.py` using OpenAI-compatible API (LM Studio) with `json_schema` structured output.

**Auto-fixes applied during generation:**
1. `retrieved_text` overwritten with `facts[retrieved_fact_index].content` (LLMs always paraphrase instead of copying)
2. `calibration` auto-computed from final posterior via `expected_calibration()`

**Data produced:**
- 12 batches (a-l), 816 L1 unified examples total (`data/unified/combined_v2.jsonl`)
- 160 pre-existing Bayesian probability examples (`data/bayesian/train.jsonl`)
- First 521 examples (batches a-h) used for v1/v2 training; full 816 for v3+

---

### Run U-1: Unified v1 (521 examples, Retrieved masked, 10 epochs)

**Config:** 521 unified examples, 10 epochs, lr=2e-4, max-context-length 4096, max-length 2048. Retrieved lines MASKED (no loss on retrieved text).

**Results:**
| Epoch | Train Loss | Val Loss |
|-------|-----------|----------|
| 1 | 2.7408 | 1.4625 |
| 5 | 1.1848 | 1.1499 |
| 7 | 1.1221 | 1.1291 |
| 10 | 1.0868 | **1.1253** |

Best val_loss: **1.1253** (epoch 10).

**Inference observations (3 critical failures):**
1. **Hallucinated evidence:** Model claimed "this fact directly states X" when retrieved fact said something different. It never saw retrieved text during training (masked), so it confabulated.
2. **Always P=0.92:** Memorized the 0.15→0.92 posterior update pattern from training data. Zero probability variance.
3. **Never multi-step:** Always 1 query → answer. Never issued a second query even when first retrieval was wrong.

**Root cause analysis:**
- Masking Retrieved lines meant the model never learned to condition its Evidence/Update on actual retrieved content. It generated Evidence independently of what was retrieved.
- Training data had insufficient posterior variance — most examples went 0.15→0.90+, so the model learned a fixed mapping.
- No training examples showed failed retrieval → retry, so the model had no pattern for multi-step recovery.

---

### Run U-2: Unified v2 (521 examples, Retrieved unmasked, 20 epochs)

**Config:** Same 521 examples, 20 epochs, Retrieved lines UNMASKED. Model now sees and learns from retrieved text.

**Loss mask change:** `build_unified_loss_mask()` now only masks `<facts>...</facts>` block. Everything inside `<reason>` is learned, including Retrieved lines. Rationale: the model must learn to condition Evidence/Update on the actual retrieved content.

**Results:**
| Epoch | Train Loss | Val Loss |
|-------|-----------|----------|
| 1 | 2.6044 | 1.3751 |
| 5 | 1.0836 | 1.0387 |
| 10 | 0.9334 | 1.0116 |
| 11 | 0.9112 | **1.0112** |
| 15 | 0.8528 | 1.0136 |
| 20 | 0.8300 | 1.0201 |

Best val_loss: **1.0112** (epoch 11). ~10% improvement over v1.

**Observations:** Lower val_loss but same behavioral issues at inference — still P=0.92 everywhere, still no multi-step. Unmasking Retrieved improved the loss signal but didn't fix the core problems of probability variance and missing recovery patterns.

---

### Run U-3: Unified v3 (816 examples, 20 epochs)

**Config:** Full 816 unified examples (batches a-l), 20 epochs, Retrieved unmasked.

**Results:**
| Epoch | Train Loss | Val Loss |
|-------|-----------|----------|
| 1 | 2.0773 | 1.1142 |
| 5 | 0.9178 | 0.9270 |
| 10 | 0.7827 | **0.8884** |
| 12 | 0.7463 | 0.8890 |
| 15 | 0.7093 | 0.8910 |
| 20 | 0.6900 | 0.8949 |

Best val_loss: **0.8884** (epoch 10). ~12% improvement over v2.

**Observations:** More data helped loss significantly. Begins overfitting around epoch 10-12 (train loss continues dropping, val loss plateaus then creeps up). But at inference, same three behavioral failures persist: fixed posteriors, no multi-step, hallucinated evidence when retrieval is wrong.

**Diagnosis:** The three failures are not a data quantity problem — they're structural gaps in the training signal:
1. **Fixed posteriors:** Training data lacks probability variance. Nearly all examples go from low prior to high posterior. The model has no examples of moderate, low, or varying probability updates.
2. **No multi-step:** Training data never shows failed retrieval → recognize irrelevance → retry with different query. The model has no pattern for recovery.
3. **Hallucinated evidence on wrong retrieval:** At inference, FAISS sometimes retrieves the wrong fact. The model was only trained on correct retrievals, so it confabulates evidence for any retrieved text.

---

### Key Insight: Three Structural Training Gaps

External analysis confirmed the diagnosis and suggested fixes:

**Gap 1: No probability calibration training.** Solution: Mix in pure Bayesian examples (Evidence → Update → Posterior only, no retrieval) so the model learns probability tracking as an independent skill.

**Gap 2: No failed search recovery.** Solution: Data augmentation — at render time, randomly swap the correct retrieved fact for a wrong one in 30% of examples. The augmented example shows: wrong fact → "This fact is not relevant" → low posterior → retry with correct fact → high posterior.

**Gap 3: Posterior variance too low.** The Bayesian mixing addresses this indirectly — Bayesian examples have diverse probability trajectories (some increase, some decrease, some stay uncertain).

---

### Run U-4: Unified v4 (816 unified + 160 Bayesian, failed search augmentation, 20 epochs)

**Config:** 816 unified + 160 Bayesian = 976 total examples, 20 epochs, lr=2e-4, max-context-length 4096, max-length 2048, 30% failed search augmentation.

**New features in training pipeline:**
- `UnifiedDataset` accepts `bayesian_path` for mixed training
- `augment_failed_search()` injects wrong facts at step 0 with posterior 0.12-0.30, adds recovery step
- `render_bayesian_template()` renders probability-only examples
- `--augment-ratio 0.3` controls augmentation fraction

**Results:**
| Epoch | Train Loss | Val Loss |
|-------|-----------|----------|
| 1 | 2.0239 | 1.1510 |
| 5 | 1.0202 | 0.9652 |
| 7 | 0.9522 | 0.9187 |
| 13 | 0.8023 | 0.9128 |
| 15 | 0.7816 | **0.9016** |
| 20 | 0.7605 | 0.9268 |

Best val_loss: **0.9016** (epoch 15). Higher than v3's 0.8884 — expected, since the task is harder (augmented examples are longer/more complex).

**Inference evaluation (10 random examples, GPT-2 mid-layer embedder):**

| Metric | v3 | v4 |
|--------|----|----|
| Multi-step (>1 query) | 0/10 | **7/10** |
| Irrelevant detection | 0/10 | **7/10** |
| Unique posterior values | 1 (0.92) | **6** (0.15, 0.22, 0.23, 0.92, 0.95, 0.97) |
| Calibration labels used | 1 (high) | **2** (high, certain) |

**What worked:**
1. **Failed search recovery is learned.** 7/10 examples show the model correctly identifying irrelevant retrievals ("This fact is not relevant"), assigning low posterior (0.15-0.23), and retrying.
2. **Multi-step reasoning is learned.** 7/10 examples issue 2+ queries — up from 0/10 in v3. The augmentation pattern (wrong fact → low P → retry) was successfully generalized.
3. **Some posterior variance.** Now seeing 0.95 and 0.97 in addition to 0.92 for confident answers.

**What's still broken:**
1. **Posteriors are categorical, not continuous.** The model learned ~3 "positive" values (0.92, 0.95, 0.97) and ~3 "negative" values (0.15, 0.22, 0.23). It treats probability as a 6-class label, not a continuous scale. 160 Bayesian examples wasn't enough to teach granular calibration.
2. **Evidence fabrication persists.** When FAISS retrieves the wrong fact, the model still hallucinates evidence on the second try. Example: retrieved "Henry IV founded Bourbon dynasty" → Evidence: "identifies Henry IV as king who issued the Edict of Nantes." The model confabulates rather than admitting the retrieval is also irrelevant.
3. **Query reformulation is near-zero.** Retry queries are identical or trivially different from the first query, so FAISS returns the same wrong fact. The model learned to retry but not to reformulate.
4. **FAISS retrieval quality is the ceiling.** GPT-2 mid-layer embeddings are weak retrievers — many test cases retrieve wrong facts regardless of query quality.

**Behavioral pattern:** The model's reasoning follows a fixed template:
```
Prior: P=0.15 (always)
→ Query → Wrong fact → "not relevant" → P=0.22 (always low)
→ Same query → Same/different fact → "this directly states X" → P=0.92 (always high)
→ Answer (hallucinated from whatever was retrieved)
```

The multi-step structure is correct but mechanical — it's learned a 2-state belief system (low/high) rather than continuous calibration.

---

---

### Key Design Change: Floats → Categorical Support Levels

**Motivation:** v4 proved the model treats probability as a 6-class label (0.15, 0.22, 0.23, 0.92, 0.95, 0.97), not as a continuous value. What's the difference between 0.65 and 0.66 anyway? Replaced `Posterior: P=0.XX` with categorical evidence strength:

| Level | Meaning |
|-------|---------|
| `strong_support` | Directly and completely answers the question/sub-question |
| `weak_support` | Partially relevant, helps narrow down but doesn't fully answer |
| `neutral` | Neither helps nor hurts |
| `weak_against` | Suggests a different answer than expected |
| `irrelevant` | Not related to the question at all |

Also removed `prior_p` float (prior text already describes the state). Calibration derived from support sequence: all strong/weak → certain, recovery after irrelevant → high, weak_support final → moderate, irrelevant final → insufficient.

Existing 816 unified + 160 Bayesian examples converted via mapping: `>=0.80` → strong_support, `0.40-0.80` → weak_support, `0.20-0.40` → neutral, `0.10-0.20` → weak_against, `<0.10` → irrelevant.

---

### Run U-5: Categorical support (816 unified + 160 Bayesian, 20 epochs)

**Config:** Same data as v4, converted to categorical support. 976 examples, 20 epochs, 30% augmentation.

**Results:** Best val_loss **0.9056** (epoch 13).

**Inference (10 examples):**

| Metric | v4 (floats) | v5 (categorical) |
|--------|------------|-------------------|
| Multi-step | 7/10 | 3/10 |
| Support categories used | 6 floats | 2 (strong_support, irrelevant) |
| Calibration labels | 2 | 2 (certain, high) |

**Observations:** Fewer false multi-step triggers (v4 over-detected irrelevant). Calibration now semantically meaningful (certain = clean hit, high = recovery). But only 2 of 5 categories used — training data was 69% strong_support, so model defaults to binary.

---

### Run U-6: Balanced dataset (111 examples, 10 epochs) — FAILED

**Config:** Downsampled to ~37 examples per support group (keep all rare, sample common). 111 total, 10 epochs, lr=1e-4.

**Result:** Val_loss 1.33. Model produced zero queries, zero answers — didn't learn the template at all. 111 examples with 4 epochs lost to warmup was catastrophically insufficient. **Balancing by downsampling doesn't work.**

---

### Run U-7: Generated L2 + L5 data for balanced supports (1415 unified + 160 Bayesian, 15 epochs)

**Motivation:** Instead of downsampling, generate MORE examples of rare support levels.

**New data generated (Qwen3-VL-8B, 4 parallel batches):**
- 299 L2 examples (2-hop chains → weak_support intermediate + strong_support final)
- 300 L5 examples (unanswerable, ~1/3 each irrelevant/neutral/weak_against)

**Combined step-level support distribution:**

| Support | Before (v5) | After (v7) |
|---------|-------------|------------|
| strong_support | 809 | 1119 |
| weak_support | 342 | 644 |
| neutral | 26 | **106** |
| weak_against | 3 | **99** |
| irrelevant | 0 | **129** |

**Results:** Best val_loss **0.8469** (epoch 11) — new best across all runs.

**Inference (10 examples):**

| Metric | v5 | v7 |
|--------|----|----|
| Multi-step | 3/10 | **7/10** |
| Support categories used | 2 | **3** (+ weak_support) |
| Calibration labels | 2 | **3** (+ insufficient) |
| Unanswerable detection | 0/10 | **2/10** |

**New behaviors:**
1. **weak_support appeared** — genuine 2-hop chain: "Nova X keynote speaker" → weak_support (got location, partial info) → "Nova X launch location" → strong_support
2. **Unanswerable detection** — T. rex weight question correctly returned "insufficient" + "facts do not contain..."
3. **3-way calibration** — certain (clean hit), high (recovery), insufficient (unanswerable)

**Persistent problems:**
1. **Retry queries identical** — augmentation uses same query for wrong and correct retrieval, model learned "repeat query, second try magically works"
2. **Evidence fabrication on retry** — same wrong fact retrieved twice, model flips from "irrelevant" to "strong_support" and hallucinates answer
3. **FAISS retrieval quality** — GPT-2 mid-layer embeddings frequently miss the right fact

**Root cause of retry problem:** `augment_failed_search()` sets `retry_query = step0.query` and always injects the correct fact on second try. Model learned: first try fails → repeat → success. No incentive to reformulate.

---

### Run U-8: No augmentation (1415 unified + 160 Bayesian, 15 epochs)

**Config:** Same data as U-7 but `--augment-ratio 0.0`. Dropped the augmentation entirely since we now have 300 real L5 examples with proper irrelevant/neutral/weak_against support. The augmentation was teaching a bad pattern (same query always works on second try).

**Results:** Best val_loss **0.9163** (epoch 11). Worse than U-7 (0.8469) — the augmentation examples, despite their flaws, added training diversity. Without augmentation the model has fewer examples of retry behavior.

---

### Run U-9: Fixed augmentation — different retry queries (1575 unified + 160 Bayesian, 15 epochs)

**Config:** Fixed `augment_failed_search()` to use `_make_retry_query()` which builds a new query from question/unknown words not in the original query, instead of repeating `step0.query`. Added stopword filtering and possessive stripping.

**Results:** Best val_loss **0.8735** (epoch 9). Much better than U-8 (0.9163), close to U-7 (0.8469).

**Inference (GPT-2 embeddings):** Retry queries are now different ("marketing team lead hiring deadline" → "applications deadline"), confirming the fix works. But FAISS with GPT-2 mid-layer embeddings frequently returns the same wrong fact on retry. Model learned the pattern "first try irrelevant → retry → strong_support" regardless of what was actually retrieved. Core issue: the model doesn't evaluate the retrieved text, it follows a sequence template.

- Unanswerable: 2/3 correct
- Evidence fabrication: still says "strong_support" when retrieved fact is completely irrelevant

---

### Run U-10: Process reward — Lightman-style step weighting (1575 unified + 160 Bayesian, 15 epochs)

**Config:** Same as U-9 plus `--process-reward`. Per-token loss weighting:
- **Support: lines → 2x weight** (critical step-level judgment)
- **Answer: lines → 0.5x weight when calibration="insufficient"** (don't punish "I don't know")
- Everything else → 1x

Implementation: manual `F.cross_entropy` with per-token weights replaces `outputs.loss`. Validation still uses unweighted loss for fair comparison.

**Results:** Best val_loss **0.8690** (epoch 12). Slight improvement over U-9.

**Inference (GPT-2 embeddings):**
- Unanswerable: **3/3 correct** (up from 2/3 in U-9)
- Answer direction: **10/10** (up from ~7/10)
- Support accuracy: 9/16 (56%) — first-step "irrelevant" calls all correct, retry support still wrong due to same-fact retrieval

The 0.5x weight on insufficient answers clearly worked — the model is now more willing to say "I don't know" instead of hallucinating.

---

### The Embedder Breakthrough: Nomic replaces GPT-2 mid-layer embeddings

After U-10, swapped the FAISS embedder from `FactEmbedder` (GPT-2 Medium layer 12 hidden states, mean-pooled) to `APIEmbedder` with `nomic-embed-text-v1.5` via LM Studio.

**Why:** GPT-2 hidden states were never trained for semantic similarity. Quick test showed nomic assigns 0.87 similarity to a matching fact vs 0.48-0.50 for distractors. GPT-2 mid-layer couldn't distinguish at all.

**Inference (v10 model + nomic embeddings):**

| Metric | v10 + GPT-2 embed | v10 + nomic embed |
|--------|-------------------|-------------------|
| Answer direction | 10/10 | **10/10** |
| Unanswerable | 3/3 | **3/3** |
| Support accuracy | 9/16 (56%) | **~14/16 (88%)** |
| Retrieves right fact | ~40% | **~90%** |

Night and day. With proper retrieval:
- Model correctly says "strong_support" when the right fact is returned
- Model correctly says "irrelevant" when an unrelated fact is returned, then retries with a different query and gets the right one
- Multi-step reasoning works as designed: query → retrieve → assess → retry or answer

**Key insight:** The model's reasoning was fine all along. It learned to formulate queries, assess evidence, and reformulate on failure. The bottleneck was GPT-2's embeddings being garbage at semantic search. A proper embedding model (nomic) unlocks the trained behavior.

This also explains why U-7's val_loss was lower than U-9/U-10: without augmentation, the model could memorize retrieval patterns for GPT-2 embeddings. With augmentation, it learned more general retry behavior that only pays off with a real retriever.

---

### Phase 2 Summary Table

| Run | Examples | Key Change | Best Val Loss | Unanswerable | Notes |
|-----|----------|-----------|---------------|--------------|-------|
| U-1 | 521 | Retrieved masked | 1.1253 | no | |
| U-2 | 521 | Retrieved unmasked | 1.0112 | no | |
| U-3 | 816 | More data | 0.8884 | no | |
| U-4 | 976 | +Bayesian +augmentation | 0.9016 | no | |
| U-5 | 976 | Categorical support | 0.9056 | no | |
| U-6 | 111 | Balanced (downsampled) | 1.3319 | no | dead model |
| U-7 | 1575 | +L2/L5 generation | 0.8469 | yes (2/3) | |
| U-8 | 1575 | Drop augmentation | 0.9163 | — | worse without augment |
| U-9 | 1575 | Fixed retry queries | 0.8735 | yes (2/3) | |
| U-10 | 1575 | **Process reward** | **0.8690** | **yes (3/3)** | + nomic = 10/10 answers |

**Key lessons:**
1. **Loss doesn't predict behavior.** U-3 had better loss than U-4 but worse behavior. The model needs the right *kinds* of examples.
2. **Downsampling kills learning.** 111 examples wasn't enough to learn basic template structure (U-6).
3. **Generate more, don't downsample.** Adding 600 targeted L2/L5 examples was far more effective than balancing by removal.
4. **Augmentation patterns transfer to behavior.** Bad augmentation (same retry query) taught a bad pattern. Fixed augmentation (different retry query) taught a good one — but only visible with a real retriever.
5. **Categorical > continuous for small models.** GPT-2 Medium can't learn meaningful floats from 1000 examples, but can learn 5 discrete categories.
6. **Process reward works.** 2x weight on Support + 0.5x on "I don't know" answers improved both support accuracy and unanswerable detection.
7. **The retriever is not decoration.** Swapping GPT-2 mid-layer embeddings for nomic-embed was the single biggest quality improvement — bigger than any training change. The model's reasoning was fine; it just needed the right facts.

---

### Architecture: What Bob Actually Is

At this point Bob is no longer stock GPT-2 Medium. The modifications:
- **LoRA adapters** on all attention layers (~1.2% trainable parameters)
- **Position interpolation** extending context from 1024 → 4096 tokens
- **Special token embeddings** for `<facts>`, `</facts>`, `<reason>`, `</reason>`, `<query>`, `</query>` (learned separately, base embeddings frozen)
- **Process reward training** with step-level loss weighting
- **Nomic-embed retrieval** at inference (FAISS store built per-example)

The structured `<facts>/<reason>/<query>` format means Bob operates as a reasoning controller: it decides what to look for, issues queries, evaluates what comes back, and decides whether to keep searching or answer. The retrieval itself is handled by the embedding model + FAISS, making it modular — you can swap retriever quality without retraining.

355M parameters doing multi-step retrieval-augmented reasoning with calibrated confidence. Not bad for a 2019 model.

---

### Attention Head Specialization Analysis (v10)

Probed all 384 attention heads (24 layers x 16 heads) during a multi-step reasoning trace. Registered forward hooks on each GPT2Attention module to capture attention weights, then grouped token positions by reasoning phase (query, evidence, support, answer) and measured which heads activate per phase.

**Finding: near-zero overlap between phases.** The top 15 heads for each phase are almost entirely disjoint:

| Phase pair | Shared heads (of 15) | Jaccard |
|-----------|---------------------|---------|
| Query vs Evidence | 1 | 0.03 |
| Query vs Support | 0 | **0.00** |
| Query vs Answer | 0 | **0.00** |
| Evidence vs Support | 0 | **0.00** |
| Evidence vs Answer | 2 | 0.07 |
| Support vs Answer | 2 | 0.07 |

**Layer stratification by phase:**

| Phase | Mean layer | Range | What it attends to |
|-------|-----------|-------|--------------------|
| Query formulation | 2.3 | 0–5 | Own query tokens (sel=0.96) |
| Support assessment | 4.2 | 0–23 | Facts block (sel=0.98–1.00) |
| Answer synthesis | 7.9 | 0–14 | Own answer + support tokens |
| Evidence extraction | 9.2 | 0–15 | Evidence context + facts |

**Support heads are the most striking.** The top 5 heads for Support generation ALL focus on the `<facts>` block with near-perfect selectivity (0.98–1.00). When Bob generates a Support judgment, it's literally cross-referencing back to the original facts. This is exactly the trained behavior — the model learned to ground its relevance assessments in the source material rather than pattern-matching from the template.

**Implication for Multi-Bob:** The decomposition into separate Reasoning Bob + Bayesian Bob would be architecturally natural — the heads are already disjoint. But the zero overlap also means the heads aren't competing for capacity. Splitting into separate models wouldn't free up capacity; it would just add parameter overhead from duplicating the non-specialized layers. The single model is effectively already "multi-Bob" internally.

**Conclusion:** The attention specialization suggests the decomposition is natural but the heads aren't competing for capacity, so splitting may not help. Tested anyway — see below.

---

### Dual Bob Experiment: Separate Reasoning Bob + Bayesian Bob (v1)

Trained two specialized Bobs with role-based loss masking on the same full-sequence data:
- **Reasoning Bob** (`--bob-role reasoning`): loss on Known/Unknown/Query/Answer/Calibration only
- **Bayesian Bob** (`--bob-role bayesian`): loss on Evidence/Update/Support only

Both share base GPT-2 Medium + position embeddings + special tokens; only LoRA weights differ. Trained in parallel, 15 epochs each.

**Val loss — specialists vs generalist:**

| Bob | Best val_loss | Epoch | Combined v10 |
|-----|--------------|-------|-------------|
| Reasoning | **0.8070** | 11 | 0.8690 |
| Bayesian | **0.8200** | 13 | 0.8690 |

Each specialist outperforms the generalist on its own metric. But the real test is inference.

**Dual inference implementation:** `DualBobInference` class hot-swaps LoRA weights (~4.5M params) at phase transitions. After `Retrieved:` injection → swap to Bayesian Bob. After `Support:` line → swap back to Reasoning Bob. Both state dicts kept in GPU memory, swap is just `param.data.copy_()`.

**Results (dual Bob + nomic, same 10 examples):**

| Metric | Combined v10 + nomic | Dual Bob v1 + nomic |
|--------|---------------------|---------------------|
| Answer direction | **10/10** | 9/10 |
| Unanswerable | **3/3** | 2/3 |
| Calibration match | 5/10 | 5/10 |

**Failure analysis:** Ex1 (T. rex weight) — Bayesian Bob said "strong_support" for "birds evolved from theropod dinosaurs" when the question was about T. rex weight. Combined Bob correctly said "irrelevant."

**Root cause:** Bayesian Bob was trained on full sequences with non-assessment tokens masked out. While it *sees* the question/query as context, its LoRA only gets gradients from Evidence/Update/Support tokens. The attention patterns for *reading* the question — which inform whether a fact is relevant — are undertrained because the gradient signal for those cross-attention paths is weaker.

The combined model doesn't have this problem because it trains on ALL tokens, so the attention paths between question→evidence and query→support get direct gradient signal from both sides.

---

### Bayesian Bob v2: Focused Assessment Training

**Key insight from v1 failure:** Don't train Bayesian Bob on full sequences with most tokens masked. Instead, train on isolated assessment tasks where the question/query/retrieved context is the explicit prompt.

**New dataset format** (`BayesianBobDataset`):
```
Question: {question}
Query: {query}
Retrieved: {retrieved_text}
---
Evidence: {evidence}
Update: {update}
Support: {support}
```

Everything above `---` is masked (context). Loss only on Evidence/Update/Support below the separator.

**Data multiplication:** Each step in a multi-step example becomes its own training example. Also generates negative examples (wrong fact → irrelevant).

| Source | Examples |
|--------|---------|
| Unified steps (1415 examples, exploded) | ~2100 |
| Negative augmentation (30%) | ~350 |
| Bayesian steps (160 examples, exploded) | ~260 |
| **Total** | **2711** |

**Support distribution:**
```
strong_support: 1293 (48%)
weak_support:    741 (27%)
irrelevant:      457 (17%)
neutral:         115  (4%)
weak_against:    105  (4%)
```

Much better balance than the original 69% strong_support. Short sequences (~100 tokens vs ~300+) allow batch_size=2 for faster training.

**Config:** `--dataset-type bayesian_bob --max-length 512 --batch-size 2 --accum-steps 2 --epochs 15 --lr 2e-4`

**Training results:** Best val_loss **1.0705** (epoch 10). Not directly comparable to v1's 0.82 — different task format, shorter sequences, different loss distribution.

**Standalone assessment test (7 hand-crafted cases):** 5/7 correct.
- T. rex + bird evolution → **irrelevant** (v1 FAILED this, said strong_support)
- Amazon River + Atlantic Ocean depth → **irrelevant**
- Nova X launch date + keynote speaker → **irrelevant** (same topic, wrong info — correctly distinguished)
- Maria deposit + rent question → **weak_support** (correctly identifies partial relevance)
- Two misses: strong_support where weak_support expected (partial answers called strong). Nuance issue, not grounding failure.

Evidence explanations are sharp: "discusses bird evolution, not T. rex or its weight", "Amazon River... unrelated to the Atlantic Ocean".

---

### Dual Inference v2: Format-Isolated Bayesian Bob

**Critical fix:** v1's dual inference swapped LoRA weights but kept generating in the same `<facts>/<reason>` trace. Bayesian Bob v2 was trained on a completely different format (`Question/Query/Retrieved/---/Evidence/Update/Support`), so in-trace generation degenerated into garbage tokens.

**Solution:** `DualBobInference._run_bayesian_assessment()` — after `</query>` interception and FAISS retrieval, extract (question, query, retrieved), build Bayesian Bob's own prompt format, run isolated generation, parse the result, then inject Evidence/Update/Support back into Reasoning Bob's trace.

```
Reasoning Bob:  Known → Unknown → <query>
                         ↓
FAISS:          query → retrieved fact
                         ↓
Bayesian Bob:   Question + Query + Retrieved → Evidence + Update + Support
(own format)             ↓
Reasoning Bob:  reads Support → retry or Answer + Calibration
```

The two models communicate through the Support value. Bayesian Bob writes it in isolation, Reasoning Bob reads it in context.

**Results (same 10 examples, seed=42):**

| Config | Answers | Unanswerable | Calibration |
|--------|---------|-------------|-------------|
| Combined v10 + nomic | 10/10 | 3/3 | 5/10 |
| Dual Bob v1 (full-trace swap) | 9/10 | 2/3 | 5/10 |
| Dual Bob v1 broken format swap | 5/10 | 1/3 | 3/10 |
| **v10 reasoning + Bayesian v2 (isolated)** | **10/10** | **3/3** | **8/10** |

**Calibration jumped from 5/10 to 8/10** — the biggest improvement. Reasoning Bob now gets accurate support assessments, so it makes better retry/answer decisions.

Notable examples:
- **Ex1 T. rex** (unanswerable): Bayesian Bob says `[irrelevant]` for "birds evolved from theropod dinosaurs" → Reasoning Bob correctly says "insufficient". Combined v10 also got this right, but dual v1 failed it.
- **Ex4 Nova X keynote**: First retrieval returns launch date → `[irrelevant]` → retry → gets keynote speaker → `[strong_support]`. Correct two-step reasoning.
- **Ex6 strawberries**: First retrieval returns market location → `[weak_support]` (location is helpful but doesn't confirm product). Retry gets direct match → `[strong_support]`. Nuanced.
- **Ex10 dragon/tree spirits**: Bayesian Bob says `[neutral]` — tree spirits ARE guardians but not dragons. Arguably more accurate than "irrelevant."

**Two calibration misses:**
- Ex4: `high` vs `certain` — the multi-step recovery penalty from `expected_calibration()` (any irrelevant step caps at "high")
- Ex10: `low` vs `insufficient` — neutral maps to "low" not "insufficient" in our calibration function. Could argue this is actually correct.

---

### Why Format Isolation Works

The dual Bob v1 failure and v2 success reveal an important principle: **specialist models need their own input format, not a masked version of someone else's**.

Training Bayesian Bob on full traces with masking failed because:
1. The LoRA only sees gradients from Evidence/Update/Support tokens
2. The attention paths for reading Question/Query context are undertrained
3. At inference, generating mid-trace produces degenerate tokens

Training on isolated prompts succeeds because:
1. The entire input is the assessment task — no irrelevant context to navigate
2. Question/Query/Retrieved appear directly as the prompt, so the model naturally conditions on them
3. The generation format exactly matches training — no distribution shift

This suggests that if we add more specialist Bobs (e.g., a Query Formulation Bob), each should have its own focused input/output format rather than masking within a shared trace.

---

### Current Architecture: MultiBob

```
┌─────────────────────────────────────────┐
│           Base GPT-2 Medium             │
│  (355M params, frozen except LoRA)      │
│  + Position interpolation (4096 ctx)    │
│  + Special token embeddings             │
├──────────────┬──────────────────────────┤
│ Reasoning    │ Bayesian Bob v2          │
│ Bob (v10)    │ (isolated assessment)    │
│ LoRA ~4.5M   │ LoRA ~4.5M              │
│              │                          │
│ Plans queries│ Evaluates evidence       │
│ Synthesizes  │ Assigns support level    │
│ answers      │ Explains reasoning       │
└──────┬───────┴───────────┬──────────────┘
       │                   │
       │   communicates    │
       │   via Support:    │
       │   value           │
       ▼                   ▼
┌──────────────────────────────────────────┐
│  Nomic-embed-text-v1.5 (FAISS retrieval) │
└──────────────────────────────────────────┘
```

Total trainable: ~9M params across two LoRA adapters (2.5% of base model), hot-swapped on one GPU. The full system is two specialists + a retriever, all fitting comfortably on a single consumer GPU.

---

## Three-Bob Architecture: Reasoning + Query + Bayesian

**Date:** 2026-04-02

### Motivation

The dual-Bob results showed that format isolation works — Bayesian Bob v2 dramatically outperforms the monolithic model at evidence assessment when given its own prompt format. But v10 Reasoning Bob still handles two distinct tasks: (1) identifying what information is needed, and (2) formulating search queries. These are different cognitive tasks. The attention head analysis showed query formulation uses different heads (early layers 0-5) than answer synthesis (layer 7.9) and evidence assessment (layer 9.2). Natural decomposition point.

### New Architecture

Three specialist Bobs, each with isolated prompt formats:

**Reasoning Bob v2** — Knowledge gap identification + answer synthesis
```
Question: {question}
Known: {accumulated evidence}
Step 0 result: strong_support
Step 1 result: weak_support
---
Need: {what information is required next}
```
Or terminal:
```
---
Answer: {synthesized answer}
Calibration: {certain/high/moderate/low/insufficient}
```

**Query Bob** — Translates knowledge needs into search queries
```
Question: {question}
Need: {knowledge gap from Reasoning Bob}
---
Query: {2-5 word search query}
Source: {faiss/internet/api}
```

**Bayesian Bob v2** — Evidence assessment (already trained)
```
Question: {question}
Query: {search query}
Retrieved: {fact text}
---
Evidence: {what this tells us}
Update: {how this changes belief}
Support: {strong_support/weak_support/neutral/weak_against/irrelevant}
```

### Orchestrator Flow

```
Reasoning Bob → "Need: X"
    ↓
Query Bob → "Query: Y, Source: faiss"
    ↓
FAISS/search → retrieved fact
    ↓
Bayesian Bob → "Evidence: ..., Support: strong_support"
    ↓
(loop back to Reasoning Bob with updated Known + Supports)
    ↓
Reasoning Bob → "Answer: ..., Calibration: certain"
```

### Bob Contract System (`bob.py`)

Built a typed contract system where each Bob defines:
- `input_fields` / `output_fields` — schema validation
- `render_prompt()` — builds the Bob's isolated prompt
- `parse_output()` — extracts structured fields from generated text
- `stop_hint` — signals generation is complete (e.g. "Support:" for Bayesian Bob)

`BobOrchestrator` manages the routing: registers Bobs with LoRA paths, hot-swaps via `param.data.copy_()`, and runs the full Reasoning→Query→Search→Bayesian loop.

### Training Data Conversion

Extracted from unified data (`combined_v4.jsonl`, 1415 examples, 2097 steps):

| Dataset | Examples | Source |
|---------|----------|--------|
| Reasoning Bob v2 | 3512 | 2097 "need" + 1415 "answer" examples |
| Query Bob | 2097 | One per retrieval step |
| Bayesian Bob v2 | 2711 | Already trained (best val 1.0705) |

Key design: each step in a multi-step unified example produces multiple training examples. For Reasoning Bob, knowledge accumulates across steps — step 2 sees the evidence and support from step 1 in its Known/Supports fields.

### Training

Both Reasoning Bob v2 and Query Bob training launched in parallel, 15 epochs each. Same hyperparameters as previous runs (lr=2e-4, cosine schedule, accum_steps=4, lora_r=16).

---

---

## Multi-Hop Failure Analysis & Scaling Experiments

### The Core Problem

All Bob architectures (3-Bob, 2-Bob merged, DualBobInference) fail on multi-hop reasoning. The Fire Scroll test case exposes this:

- **Question:** "Who discovered the Fire Scroll?"
- **Fact 1:** "The Fire Scroll was discovered in the Ashenvale ruins in 1847." (WHERE/WHEN)
- **Fact 2:** "Professor Helena Ashworth led the 1847 Ashenvale expedition." (WHO)

The model sees "Fire Scroll" + "discovered" in Fact 1 and pattern-matches to `strong_support` — it can't distinguish "answers the WHERE question" from "answers the WHO question." Every NL-only model (Medium and Large) makes this same error.

### GPT-2 Large ReasonBob

**Hypothesis:** More model capacity solves evidence discrimination.

Trained merged ReasonBob (reasoning + bayesian) on gpt2-large. 8.1M trainable params (1.04%), 15 epochs, batch_size=2, lr=1e-4, weight_decay=0.1.

| Model | Best Val Loss | Epoch |
|-------|-------------|-------|
| GPT-2 Medium ReasonBob | 1.001 | 13 |
| GPT-2 Large ReasonBob | **0.866** | 13 |

13.5% better val loss. But **same multi-hop failure** — labels Fact 1 as `strong_support`, hallucinates "wizard Gaius Snape" as discoverer. Evidence text is good ("identifies the specific location where the Fire Scroll was discovered") but support classification still wrong.

**Conclusion:** Model capacity alone doesn't solve the WHO vs WHERE distinction. The model understands content but can't do the meta-reasoning of "this answers WHERE, not WHO."

### DualModelOrchestrator

Built `DualModelOrchestrator` to run separate model instances (gpt2-large ReasonBob + gpt2-medium QueryBob) instead of hot-swapping LoRA on shared base. Works, fits in 24GB VRAM. Avoids needing to retrain Query Bob on gpt2-large.

---

## AMR Symbolic Reasoning Dialect — BREAKTHROUGH

### Motivation

Research on neuro-symbolic reasoning suggested using symbolic representations for the reasoning step:
- TU Wien paper: NL→ASP translation with Clingo solver, **+50.5% on ProofWriter**
- Elemental Cognition "LLM Sandwich": NL→Cogent symbolic language→Clasp solver→NL

Key insight: Abstract Meaning Representation (AMR) explicitly encodes semantic roles. For our Fire Scroll example:

**Question AMR:**
```
(d / discover-01
      :ARG0 (a / amr-unknown)    ← WHO is unknown
      :ARG1 (b / book ...))      ← the Fire Scroll
```

**Fact 1 AMR:**
```
(d / discover-01
      :ARG1 (s / scroll ...)     ← the Fire Scroll
      :location (r / ruin ...)   ← WHERE (Ashenvale)
      :time (d2 / date-entity :year 1847))  ← WHEN
```

The question needs `:ARG0` (WHO). Fact 1 provides `:location` and `:time` but **no `:ARG0`**. This structural mismatch is trivially visible from the AMR — no semantic understanding required.

### Implementation

**`reason/amr_utils.py`**: Wraps amrlib (BART-base parser, ~500MB). Functions:
- `parse_to_amr()` — batch NL→AMR parsing
- `linearize_amr()` — compact single-line Penman format for tokenizer
- `extract_slots()` — root-level role extraction (depth-aware)
- `find_missing_slot()` — checks if fact fills the question's unknown slot

**`reason/amr_reason_dataset.py`**: Discrete evaluate/answer training format:
- **Evaluate**: (question, known, retrieved, Q_AMR, F_AMR, Slots) → (Evidence, Update, Support)
- **Answer**: (question, known, supports) → (Answer, Calibration)

Slot analysis line format: `need :ARG0 (who/agent), have :ARG1 :location :time -> missing :ARG0`

4194 examples (2097 evaluate, 1415 answer, 682 multi-hop upsampled). Mean 235 tokens.

**`AMRReasonBob`** in `bob.py`: Discrete Bob with two modes (`evaluate`/`answer`). No Need/Answer decision-making in the model — orchestrator owns the loop.

**`DualModelOrchestrator.run()`**: Orchestrator-driven loop with AMR:
1. QueryBob formulates search query
2. FAISS retrieval (with dedup via `seen_facts` set)
3. AMR parsing of retrieved fact + slot analysis
4. AMR ReasonBob evaluates evidence → (evidence, update, support)
5. **Orchestrator decides**: if `missing` in slot analysis → continue searching. If `strong_support` → stop. If `irrelevant` → try again.
6. After loop: separate answer call with accumulated knowledge.

### Training Results

| Model | Best Val Loss | Epoch |
|-------|-------------|-------|
| Medium ReasonBob (no AMR) | 1.001 | 13 |
| Medium AMR ReasonBob v1 (combined) | 0.980 | 9 |
| **Medium AMR ReasonBob v2 (discrete)** | **0.927** | **14** |

### Test Results — Fire Scroll Multi-Hop

**AMR v1 (first test):**
- Fact 1: `weak_support` with `missing :ARG0` ← **FIRST TIME ANY MODEL GOT THIS RIGHT**
- But: model jumped straight to Answer after 1 step (outputs Answer+weak_support together)

**AMR v2 (discrete evaluate/answer, orchestrator-driven loop):**
- Step 0: Retrieved location fact, slots show `missing :ARG0`, orchestrator continues
- Step 1: Retrieved incantations fact (wrong second fact — query formulation issue)
- Takes 2 steps (loop works!) but doesn't reach Helena Ashworth

**Unanswerable (Mars):** Correctly iterates through all 3 irrelevant facts (4 steps with dedup exhaustion), returns `insufficient`.

**MongoDB single-hop:** Clean single-step, `strong_support`, correct answer.

### Key Insight

The evidence evaluation problem is **solved**. AMR slot analysis gives the model structural signal to distinguish WHO/WHERE/WHEN. The orchestrator-driven loop correctly continues searching when slots show missing.

**Remaining bottleneck: query reformulation for hop 2.** After learning "Fire Scroll found in Ashenvale 1847," the ideal follow-up query is "Ashenvale expedition 1847 leader." But QueryBob generates "who discovered Fire Scroll 1847..." — still fixated on original keywords, degenerates into repetition. FAISS then pulls another Fire Scroll fact instead of the expedition fact.

---

## QueryBob Eliminated — AMR-Driven Query Construction

### Insight

QueryBob is unnecessary. FAISS embeds queries by semantic similarity anyway, so even rough keyword queries work. The orchestrator can construct follow-up queries directly from AMR analysis:

- **Hop 1**: question text → FAISS (e.g., "Who discovered the Fire Scroll?")
- **Hop 2+**: missing role keyword + known entities → FAISS (e.g., "who Ashenvale 1847")

### Implementation

**`reason/amr_utils.py`** — new functions:
- `extract_names()` — pulls named entities from AMR (`:opN "..."` fields)
- `extract_known_entities()` — names + year values from a fact's AMR
- `build_followup_query()` — combines missing role keyword with known entities
- `ROLE_KEYWORDS` dict: `:ARG0` → "who", `:location` → "where", `:time` → "when", etc.

**`DualModelOrchestrator.run()`** — simplified loop, no QueryBob:
1. Hop 1 query = question text
2. FAISS retrieval (with dedup via `seen_facts` set, top-k=5 with skip)
3. AMR parse fact + slot analysis + entity extraction
4. AMR ReasonBob evaluates evidence (discrete `evaluate` call)
5. If `missing_role` is set → build follow-up from `build_followup_query()`, continue
6. If `strong_support` → stop and answer
7. If `irrelevant` → skip, try next
8. After loop → discrete `answer` call with accumulated knowledge

### Architecture: Final Form

```
Question → AMR parser → Q_AMR (slots + unknown role)
                ↓
         FAISS query (question text)
                ↓
         Retrieved fact → AMR parser → F_AMR
                ↓
         Slot comparison: missing :ARG0?
                ↓                    ↓
              (yes)                (no)
                ↓                    ↓
         Extract entities      AMR ReasonBob
         from F_AMR            (evaluate)
                ↓                    ↓
         build_followup_query  strong_support? → AMR ReasonBob (answer)
         "who Ashenvale 1847"
                ↓
         FAISS query (hop 2)
                ↓
         Helena Ashworth fact
                ↓
         AMR ReasonBob (evaluate) → :ARG0 filled → strong_support
                ↓
         AMR ReasonBob (answer) → "Professor Helena Ashworth"
```

Only one trained model (AMR ReasonBob, 4.3M LoRA params on GPT-2 Medium). Everything else is deterministic: AMR parser (pretrained BART-base), FAISS (embedding similarity), slot analysis (symbolic comparison), query construction (keyword concatenation).

### Test Results — MULTI-HOP SOLVED

**Test 2: Fire Scroll (the test that broke every previous architecture)**
```
Step 0: "Who discovered the Fire Scroll?" → score 0.848
        Retrieved: "The Fire Scroll was discovered in the Ashenvale ruins in 1847."
        Slots: need :ARG0 (who/agent), have :ARG1 :location :time -> missing :ARG0
        → continue, entities: [Ashenvale, 1847]

Step 1: "who Ashenvale 1847" → score 0.764
        Retrieved: "Professor Helena Ashworth led the 1847 Ashenvale expedition."
        Slots: need :ARG0 (who/agent), have :ARG0 :ARG1 -> :ARG0 filled
        → strong_support, stop

Answer: Professor Helena Ashworth discovered the Fire Scroll in the Ashenvale ruins in 1847.
Calibration: certain
```

**Correct.** Two hops, no hallucination, right person. The AMR query "who Ashenvale 1847" directly finds the linking fact that all previous models missed.

**Test 1: MongoDB (single-hop)** — Correct. One step, strong_support.

**Test 3: Mars (unanswerable)** — Correct. Exhausts 3 facts across 3 steps, all irrelevant, returns insufficient.

### What Made This Work

Three things combined:

1. **AMR slot analysis** — structural signal that `:ARG0` is missing, which NL-only models can't distinguish from topic relevance
2. **Discrete evaluate/answer** — model does ONE thing per call (assess evidence OR synthesize answer), orchestrator owns the loop logic
3. **AMR-driven query construction** — follow-up queries built from known entities + missing role keyword, not from a model that degenerates into repetition

The key architectural insight: **don't ask the model to decide what to do next.** The symbolic structure (AMR slots) tells you exactly what's missing. The model's job is only to assess "does this fact help?" — and even there, the slot analysis provides the structural scaffold.

### Open Questions

1. How does AMR parsing quality affect results? (BART-base vs BART-large parser)
2. Can we distill AMR slot analysis into model weights, or is external parsing always needed?
3. Would adversarial facts (plausible but wrong) fool the slot matching?
4. Scale test: how does this perform on level 3-5 examples with 3+ hops?
5. Can this architecture handle non-wh questions where AMR doesn't produce `amr-unknown`? (34% of training data was "no wh-question detected")
6. Performance: AMR parsing adds ~1s per fact at inference. Can we cache or batch?

---

## Attention Residuals (AttnRes) — Depth-Selective Residual Connections

**Paper:** "Attention Residuals" (Kimi Team, 2025) — https://github.com/MoonshotAI/Attention-Residuals

**Motivation:** Standard transformer residual connections accumulate all layer outputs with fixed unit weights (`h_l = h_{l-1} + f_{l-1}(h_{l-1})`). This is depth-wise RNN-style accumulation — no mechanism to selectively forget or emphasize individual layer contributions. AttnRes replaces fixed accumulation with learned softmax attention over depth: each layer gets a single learned pseudo-query vector `w_l ∈ R^d`, attention weights `α_{i→l} = softmax(w_l^T · RMSNorm(v_i))`, and the input to layer l becomes `h_l = Σ α_{i→l} · v_i`. The paper validated this on a 48B MoE model (1.4T tokens), showing 1.25× compute advantage and biggest gains on compositional/multi-step reasoning — directly relevant to MultiBob's structured retrieval reasoning.

**Key design choices from paper ablations:**
- Single d-dim pseudo-query per layer (no multi-head — hurts performance)
- RMSNorm on keys (critical — prevents magnitude domination)
- softmax over depth (competitive normalization > sigmoid)
- Zero-init queries → uniform weights at start

**Implementation:** `reason/attn_res.py`. Hooks on each GPT-2 block: pre-hook composes input via depth attention, post-hook stores block output in layer bank. ~25K new parameters (24 pseudo-query vectors × 1024 + 24 blend scalars).

### Retrofit Problem: Sum→Mean Magnitude Shift

Applying AttnRes to a pretrained model (vs training from scratch) hits a magnitude issue. Standard residual gives a **sum** (magnitude ~L × avg layer output); AttnRes softmax gives a **weighted average** (magnitude ~1×). The pretrained layers expect cumulative-scale inputs.

**Three approaches tested:**

1. **Naive** (pure AttnRes, no correction): val_loss 0.4740 — never catches baseline (0.4363). The magnitude mismatch is too large for LoRA to compensate.

2. **Gain scaling** (learnable `gain[l]` initialized to `l+1`): val_loss 3.4+ — unstable, way too aggressive. Scaling layer 24 by 24× is wrong because the actual magnitude growth isn't linear.

3. **Blend gate** (sigmoid gate, initialized to −5 ≈ 0.7% AttnRes): **val_loss 0.4314** — wins. Starts as ~pure standard residual, learns to open the gate where depth attention helps.

### Training Results — Blend Gate

**Config:** AMR ReasonBob dataset (calibration_v1 + adversarial_v2, 3261 examples), 10 epochs, lr=2e-4, accum=4, max_length=512, lora_r=16.

| Epoch | Baseline val | AttnRes blend val | Winner |
|-------|-------------|-------------------|--------|
| 1 | 0.8444 | 0.8844 | baseline |
| 2 | 0.6339 | 0.6507 | baseline |
| 3 | 0.5371 | 0.5430 | baseline |
| 4 | 0.4903 | 0.5054 | baseline |
| 5 | 0.4672 | 0.4753 | baseline |
| **6** | **0.4532** | **0.4476** | **AttnRes** |
| 7 | 0.4422 | 0.4348 | AttnRes |
| 8 | 0.4378 | 0.4357 | AttnRes |
| 9 | 0.4368 | 0.4316 | AttnRes |
| **10** | **0.4363** | **0.4314** | **AttnRes** |

**Best val_loss:** baseline 0.4363, AttnRes blend **0.4314** (−0.005, crosses over at epoch 6)

**Generalization:** Overfit gap (val−train at epoch 10): baseline 0.0552, AttnRes **0.0468** (15% less overfitting).

### Inference Comparison

Both models produce the same retrieval patterns (queries, scores from embedder are identical). Differences appear in reasoning quality:

- **Single-hop (MongoDB):** Both correct, `certain` calibration
- **Multi-hop (Fire Scroll):** Both get 3-hop retrieval right with correct support judgments (strong→weak_against→strong). Both hallucinate on final answer synthesis — this is the dataset skew / calibration trust issue, not an AttnRes problem
- **Unanswerable (Mars):** Both correctly `insufficient`. AttnRes slightly more nuanced on step 0 (`weak_against` with vocabulary overlap reasoning vs baseline's `irrelevant`)

### Key Takeaways

1. **AttnRes works for retrofit** with the blend gate approach — the model starts as standard residual and smoothly learns where depth attention adds value
2. **Crossover at epoch 6** — AttnRes needs ~5 epochs to learn useful depth routing before outperforming standard residual. The paper notes the improvement "widens during the decay phase" — consistent with our results
3. **Generalization benefit** — 15% less overfitting suggests depth-selective routing acts as implicit regularization (the paper's Figure 5c shows more uniform gradient distribution)
4. **Dataset is the bottleneck** — both models hallucinate on multi-hop answers due to skewed training data, not architecture. The support/evidence judgments are where AttnRes helps most
5. **TurboQuant next** — the layer bank is a "depth KV cache" (paper §4.2). When parallel Bobs hit VRAM limits, apply PolarQuant + QJL for 6-8× compression

### Open Questions

1. Does the blend gate open unevenly across layers? (Which layers benefit most from depth attention?)
2. Would training longer (15-20 epochs) increase the AttnRes advantage, matching the paper's observation of widening gap during decay?
3. Can the blend gate be removed after training (bake AttnRes weights into a fixed routing pattern) for inference speed?
4. How does AttnRes interact with Context Bob? (Depth selectivity × sequence compression)

---

## Unified Dataset Generation + Training (2026-04-04)

### Problem

Previous training used only calibration_v1.jsonl (32 source examples) + adversarial_v2.jsonl (2263 examples). The calibration data was too small and skewed — both models hallucinated on multi-hop answers. Needed larger, more diverse unified schema dataset.

### Data Generation

Generated 499 unified examples via `generate_unified.py` using qwen3.5-35b-a3b (MoE, 3B active) through LM Studio API:

| Level | Count | Description |
|-------|-------|-------------|
| L1 | 200 | Single-hop retrieval |
| L2 | 199 | Multi-hop chained retrieval (1 failure) |
| L5 | 100 | Unanswerable questions |
| **Total** | **499** | Across 7 domains (fantasy, business, science, history, geography, daily_life, technology) |

Zero-shot generation with structured JSON output, auto-fix for retrieved_text (LLMs paraphrase instead of copying) and calibration (LLMs get support→calibration mapping wrong).

### Training: Unified vs AMR, both with AttnRes

| Run | Dataset type | Train/Val | Best val_loss | Epoch |
|-----|-------------|-----------|---------------|-------|
| `runs_unified_attnres` | unified | 450/49 | **1.0672** | 9 |
| `runs_amr_attnres` | amr_reason_bob | 1451/161 | **1.3179** | 10 |

AMR expands 499 sources to 1612 examples (3.2×) via evaluate/answer task types. Higher val_loss expected — AMR slot analysis is a harder task. Both still improving at epoch 10.

Note: losses are higher than old calibration_v1 runs (~0.43) because the dataset is 15× larger and more diverse. The small train/val gap indicates good generalization.

### Inference Comparison: AMR+AttnRes vs Baseline AMR Bob

Ran AMR+AttnRes (trained on new 499 examples) against baseline AMR Bob v3 (trained on old calibration+adversarial data) using DualModelOrchestrator with nomic-embed-text-v1.5 embedder.

| Example | AMR+AttnRes | Baseline AMR Bob |
|---------|-------------|------------------|
| L1 (business) | 1 step, strong_support (correct) | 5 steps, all weak_against/irrelevant (too skeptical) |
| L1 (science) | 1 step, strong_support | 1 step, strong_support (same) |
| L2 (geography) | weak→strong chain (correct) | weak→strong chain (same) |
| L2 (history) | weak→strong chain (correct) | weak→strong chain (same) |
| **L5 (unanswerable)** | **5 steps, all strong_support (wrong!)** | **irrelevant/neutral → insufficient (correct!)** |

**Key finding:** Baseline's adversarial-heavy training (2263 adversarial examples) made it better at saying "no" (L5 correct). AttnRes model trained on mostly-positive examples never learned skepticism. Dataset composition matters more than architecture for calibration accuracy.

---

## Architecture Reframe: Subconscious/Conscious (2026-04-04)

### Insight

GPT-2 Medium can't synthesize good answers — but it CAN learn retrieval loops (query formulation, relevance judgment, knowing when to stop). Reframed MultiBob as two tiers:

- **Subconscious** (GPT-2 + LoRA + AttnRes + Bobs): Fast retrieval agent. Runs multi-hop retrieval loops against FAISS/triple store. Produces a curated context brief.
- **Conscious** (bigger LLM via API, e.g. Qwen 4B): Receives the brief and does actual reasoning. One deliberate pass over curated evidence.

### Prototype

Built `reason/conscious.py` — converts BobTrace into a brief (queries + facts + evidence assessments), sends to LM Studio API. Tested with Qwen 3 4B as conscious model.

**Brief format** (support labels and calibration intentionally omitted — conscious model judges relevance itself):
```
Evidence gathered:
  [1] Query: ...
      Fact: ...
      Assessment: ...
```

### Results

| Example | Subconscious alone | Subconscious → Conscious |
|---------|-------------------|--------------------------|
| L1 (business) | "marketing dept has authority" | Correct: "Team leads have authority" |
| L1 (science) | "boils at different temp" | Full explanation: 71°C vs 100°C, atmospheric pressure |
| L2 (geography) | Generic restatement | Identifies Egypt, correctly notes city evidence missing |
| L2 (history) | Hallucinated war answer | "Evidence doesn't answer which country" (correct refusal) |
| **L5 (unanswerable)** | **Hallucinated "256 bits"** | **"Cannot be fully answered from available evidence"** |

**Critical validation:** Conscious model overrides subconscious's bad support judgments. Even when subconscious marks 5/5 facts as `strong_support` on the unanswerable L5 example, Qwen reads the actual facts and correctly says "none of these answer the question."

### Why support labels were dropped from the brief

The subconscious's support classifications are unreliable (marks irrelevant facts as strong_support). The conscious model ignores them anyway — it reads the raw facts and judges for itself. Removing support/calibration from the brief made responses cleaner and more focused.

### Architecture

```
User question
    │
    ▼
IntentBob (GPT-2)          ← parses intent, plans retrieval
    │
    ▼
AMR ReasonBob (GPT-2)      ← retrieval loops against FAISS/triple store
    │                         evaluates evidence per step
    ▼
Context Brief               ← queries + facts + assessments (no support labels)
    │
    ▼
Conscious Model (Qwen 4B)  ← reasons over curated evidence, answers
```

**Effective context = unlimited.** Triple store grows as data is ingested. Subconscious retrieves relevant pieces on demand. Conscious model only sees a small curated brief. The window limit only applies to the conscious model's single pass.

### IntentBob

New Bob contract for the input side — parses question into structured intent:
- **Type:** factual, causal, comparison, aggregation, procedural
- **Complexity:** single_hop, multi_hop, unanswerable
- **Entities:** key concepts needing resolution
- **Plan:** initial retrieval strategy

Training data: 499 intent labels generated from unified examples via Qwen 4B. Dataset class: `reason/intent_dataset.py`. Training integrated into `reason/train.py` with `--dataset-type intent`.

### Files Added/Modified

- `reason/conscious.py` — brief builder + conscious model API call
- `reason/bob.py` — added IntentBob class
- `reason/generate_intent.py` — intent label generation from unified examples
- `reason/intent_dataset.py` — dataset + collate_fn for IntentBob training
- `reason/train.py` — added `intent` dataset type
- `proto_conscious.py` — end-to-end prototype (subconscious → conscious)
- `compare_inference.py` — inference comparison tooling

### IntentBob v1 Training

**Config:** 499 examples (derived from unified dataset), AttnRes enabled, 10 epochs, batch_size=4, lr=2e-4.

| Epoch | Train | Val |
|-------|-------|-----|
| 1 | 3.63 | 3.12 |
| 5 | 0.97 | 0.91 |
| 10 | 0.83 | **0.87** |

Best val_loss **0.8679**. Small train/val gap (0.04) = good generalization.

### IntentBob v1 Inference — Problem

Tested on out-of-distribution questions. Entity extraction works well (picks out correct concepts), but type and complexity are heavily biased:

| Question | Expected | IntentBob output |
|----------|----------|-----------------|
| "Who is the CEO of Acme Corp?" | factual, single_hop | factual, multi_hop |
| "Why does ice float on water?" | causal | factual, multi_hop |
| "Which is bigger, Jupiter or Saturn?" | comparison | factual, multi_hop |
| "How many employees in London office?" | aggregation | factual, multi_hop |

**Diagnosis:** Training data was 499 examples derived from unified dataset which is ~80% factual + multi_hop. The model learned the majority class. Need diverse intent data covering all types and complexities.

### IntentBob v2 — Diverse Data Generation

Built `reason/generate_intent_diverse.py` — generates questions from scratch across 8 categories:

| Category | Description | Count |
|----------|-------------|-------|
| factual_single | Simple one-lookup questions | (from v1 data) |
| factual_multi | Multi-hop chained questions | (from v1 data) |
| causal | "Why" / "what causes" questions | 150 |
| comparison | "Which is better/bigger/faster" | 150 |
| nonsensical | Typos, incomplete, emoji, stream-of-consciousness | 150 |
| unanswerable | Too specific, hypothetical, future knowledge | 150 |
| procedural | "How to" / "how do I" | (next batch) |
| aggregation | "How many" / "list all" / "total" | (next batch) |

The nonsensical category is important — real humans type messy inputs. Examples from the prompt: "waht teh best way 2 fix my compter its making noises??", "so like if gravity but on mars would i weigh", "🤔 difference cats dogs which better". IntentBob needs to extract intent from noise.

Generation uses 15 domains × 30 seed topics, temperature 0.9 for diversity. Running 4 parallel batches via qwen3.5-35b-a3b.

Target: ~1100 total intent examples (499 existing + 600 diverse), balanced across all types and complexities. Then retrain IntentBob v2.

---

## Roadmap: Where We're Going

### What's Built

The complete subconscious/conscious pipeline has all its pieces:

```
┌─────────────────── SUBCONSCIOUS (GPT-2 Medium, on-device) ───────────────────┐
│                                                                               │
│  User input → IntentBob → type, complexity, entities, plan                    │
│                    │                                                          │
│                    ▼                                                          │
│  AMR ReasonBob ←→ FAISS / Triple Store                                       │
│  (retrieval loops, evidence evaluation, multi-hop chaining)                   │
│                    │                                                          │
│  AttnRes: learned depth attention across all 24 transformer layers            │
│  Context Bob: sequence compression for long contexts                          │
│  AMR decomposer: splits complex questions into parallel sub-problems          │
│                                                                               │
└───────────────────────────────┬───────────────────────────────────────────────┘
                                │ context brief (queries + facts + assessments)
                                ▼
┌─────────────────── CONSCIOUS (bigger LLM via API) ───────────────────────────┐
│                                                                               │
│  Receives curated brief, reasons over evidence, produces final answer         │
│  Judges relevance itself — subconscious support labels are omitted            │
│  Correctly refuses when evidence is insufficient                              │
│                                                                               │
└───────────────────────────────────────────────────────────────────────────────┘
```

### Key Properties

1. **Unlimited effective context** — triple store grows as data is ingested, subconscious retrieves on demand, conscious only sees a small brief
2. **Learned retrieval** — not just embed-and-nearest-neighbor, the Bobs learn query formulation, evidence evaluation, when to stop
3. **Graceful failure** — even when subconscious misjudges relevance, conscious model catches it from the raw evidence
4. **Modular** — each Bob is a LoRA adapter + contract, can be trained/swapped independently
5. **Fast** — subconscious runs on GPU (~100ms per Bob call), conscious is one API round-trip

### Immediate Next Steps

1. **Finish diverse intent data generation** — 4 batches running (causal, comparison, nonsensical, unanswerable), then add procedural + aggregation
2. **Retrain IntentBob v2** — balanced across all types/complexities
3. **Wire IntentBob into the orchestrator** — intent output drives retrieval strategy:
   - `complexity=single_hop` → max 2 retrieval steps
   - `complexity=multi_hop` → up to 5 steps
   - `complexity=unanswerable` → flag for conscious model
   - `type=comparison` → parallel retrieval for both sides
   - `type=causal` → chain-of-reasoning retrieval
4. **End-to-end integration test** — IntentBob → ReasonBob → conscious, full pipeline

### Medium-Term

5. **Multi-task Bob** — explore shared LoRA with task prefixes instead of separate adapters per Bob
6. **Adversarial intent training** — train on intentionally misleading/ambiguous inputs
7. **Conscious model routing** — use IntentBob complexity to pick conscious model size (simple factual → 1.5B, complex reasoning → 8B+)
8. **Live ingestion** — stream data into triple store, subconscious learns from new evidence without retraining
9. **TurboQuant** — depth cache compression when parallel Bobs hit VRAM limits
