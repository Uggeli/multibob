# MultiBob

Multi-agent retrieval-augmented reasoning system built on frozen GPT-2 Medium with LoRA adapters.

## What It Does

A small fast model (GPT-2 Medium, 355M params) runs multi-hop retrieval loops against a FAISS store, evaluates evidence using AMR (Abstract Meaning Representation) for semantic role matching, and produces a curated context brief. A larger model receives the brief and does the actual reasoning.

## Architecture

```
┌──────── SUBCONSCIOUS (GPT-2 Medium + LoRA + AttnRes) ──────┐
│                                                              │
│  IntentBob ─── parses question type, complexity, entities    │
│       │                                                      │
│       ▼                                                      │
│  AMR ReasonBob ←→ FAISS (nomic-embed-text-v1.5)             │
│  • AMR slot analysis for semantic role matching              │
│  • Deterministic follow-up queries from AMR entities         │
│  • Discrete evaluate/answer modes                            │
│  • AttnRes depth-selective residual connections               │
│       │                                                      │
│       ▼                                                      │
│  Context brief (queries + facts + assessments)               │
└──────────────────────┬───────────────────────────────────────┘
                       ▼
┌──────── CONSCIOUS (larger LLM via API) ──────────────────────┐
│  Reasons over curated evidence, produces final answer        │
└──────────────────────────────────────────────────────────────┘
```

Each Bob is a LoRA adapter (~4.5M params) with its own isolated prompt format and a typed contract (`bob.py`). Hot-swapped on one GPU.

## Key Results

- **Multi-hop reasoning solved** via AMR semantic role matching — the system correctly chains "Fire Scroll discovered in Ashenvale 1847" → "who Ashenvale 1847" → "Professor Helena Ashworth led the expedition"
- **Unanswerable detection** — correctly refuses when evidence is insufficient
- **Embedder matters more than architecture** — swapping GPT-2 mid-layer embeddings for nomic-embed jumped support accuracy from 56% to 88%
- **Format isolation > masked loss** for specialist training — calibration accuracy 5/10 → 8/10

## Research Log

The full development history (30+ training runs across two phases) is in [RESEARCH_LOG.md](RESEARCH_LOG.md).

## Stack

- Python 3.10+
- PyTorch + LoRA (PEFT)
- FAISS for vector retrieval
- amrlib (BART-base AMR parser)
- nomic-embed-text-v1.5 for embeddings (via LM Studio / OpenAI-compatible API)
- Frozen GPT-2 Medium as base model

## Status

Research codebase, not a library. Active development — currently training IntentBob v2 with diverse intent data and preparing for HotpotQA/TruthfulQA benchmarks.