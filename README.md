# MultiBob

**Thesis:** A small model with curated context outperforms a larger model with raw context.

## Architecture

```
Input tokens
     │
     ▼
┌─────────────┐
│ Filter/Store │  ← Small attention head scores token importance
│              │  ← Writes high-signal embeddings to VectorStore
└──────┬──────┘
       │
       ▼
┌──────────────┐
│ Retrieve/Build│  ← Queries store with current input
│               │  ← Bayesian uncertainty loop: pull more if unsure
│               │  ← Outputs fixed-width curated context
└──────┬───────┘
       │
       ▼
┌──────────────┐
│   Reasoner   │  ← Frozen GPT-2 Small
│              │  ← Sees only curated context + current input
└──────────────┘
```

## Core Question

Does curated context from a trained pipeline make a small model punch above its weight class?

## Stack

- Python 3.10+
- PyTorch
- FAISS for vector store
- Frozen GPT-2 Small as reasoner
