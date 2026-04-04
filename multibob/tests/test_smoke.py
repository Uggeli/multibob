"""
Smoke test: verify the pipeline runs end-to-end on CPU with tiny inputs.
No GPU needed, no training, just shape checking.
"""

import torch
import sys
sys.path.insert(0, ".")


def test_store():
    from core.store import VectorStore
    import numpy as np

    store = VectorStore(dim=64)
    assert store.size == 0

    # Write
    vecs = np.random.randn(10, 64).astype(np.float32)
    store.write(vecs)
    assert store.size == 10

    # Query
    query = np.random.randn(2, 64).astype(np.float32)
    sims, indices, retrieved = store.query(query, k=3)
    assert sims.shape == (2, 3)
    assert retrieved.shape == (2, 3, 64)

    # Empty query
    store.clear()
    sims, indices, retrieved = store.query(query, k=3)
    assert retrieved.shape == (2, 0, 64)

    print("  store: OK")


def test_filter():
    from core.filter import Filter

    f = Filter(embed_dim=64, num_queries=4, threshold=0.3)
    x = torch.randn(2, 10, 64)

    scores, emb = f(x)
    assert scores.shape == (2, 10)
    assert (scores >= 0).all() and (scores <= 1).all()

    selected, selected_scores = f.get_important(scores, emb)
    assert selected.ndim == 2 and selected.shape[1] == 64

    print("  filter: OK")


def test_retriever():
    from core.retriever import RetrieverBuilder
    from core.filter import Filter
    from core.store import VectorStore
    import numpy as np

    store = VectorStore(dim=64)
    store.write(np.random.randn(20, 64).astype(np.float32))

    r = RetrieverBuilder(embed_dim=64, reasoner_dim=128, num_context_tokens=8, top_k=5)
    f = Filter(embed_dim=64, num_queries=4)
    query = torch.randn(2, 10, 64)

    # Without filter
    ctx = r(query, store)
    assert ctx.shape == (2, 8, 128)

    # With filter
    ctx = r(query, store, filter_module=f)
    assert ctx.shape == (2, 8, 128)

    print("  retriever: OK")


def test_pipeline():
    from core.pipeline import MultiBobPipeline

    pipe = MultiBobPipeline(
        model_name="gpt2",
        num_context_tokens=4,
        retriever_top_k=8,
    )

    # Ingest some context
    context = torch.randint(0, 1000, (1, 32))
    pipe.process_context(context)
    assert pipe.store.size > 0

    # Predict
    input_ids = torch.randint(0, 1000, (1, 16))
    labels = input_ids.clone()
    out = pipe(input_ids, labels=labels)

    assert "loss" in out
    assert "logits" in out

    print("  pipeline: OK")


def test_gradient_flow():
    from core.pipeline import MultiBobPipeline

    pipe = MultiBobPipeline(
        model_name="gpt2",
        num_context_tokens=4,
        retriever_top_k=8,
    )

    # Check that only filter + retriever have gradients
    trainable = list(pipe.trainable_parameters())
    assert len(trainable) > 0

    for p in pipe.reasoner.parameters():
        assert p.requires_grad is False

    for p in pipe.filter.parameters():
        assert p.requires_grad is True

    for p in pipe.retriever.parameters():
        assert p.requires_grad is True

    print("  gradient flow: OK")


if __name__ == "__main__":
    print("Running smoke tests...")
    test_store()
    test_filter()
    test_retriever()
    test_pipeline()
    test_gradient_flow()
    print("\nAll tests passed.")
