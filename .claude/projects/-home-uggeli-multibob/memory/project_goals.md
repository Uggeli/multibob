---
name: MultiBob end goal
description: MultiBob aims to be a continuously learning LLM with unlimited context via external memory store
type: project
---

The end goal of MultiBob is not just retrieval-augmented generation — it's building a continuously learning LLM with unlimited context window. The external vector store acts as persistent memory that grows over time. New information is encoded and stored without retraining the base model. The system should "learn" by accumulating context, not by updating weights.

**Why:** Fixed context windows are a fundamental limitation. A system that can store and retrieve from unlimited past context would effectively have unbounded memory.

**How to apply:** Architecture decisions should prioritize: (1) embedding quality in the store so retrieval is meaningful, (2) scalability of the store, (3) content-dependent retrieval that adapts to the query. Prompt tuning shortcuts (fixed prefixes) defeat the purpose even if they improve loss.
