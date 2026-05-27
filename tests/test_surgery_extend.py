"""Tests for batch embedding initialization for new tokens (Phase 4)."""

from __future__ import annotations

import pytest
import torch

from tokopt.surgery import (
    init_new_tokens_flat_fvt,
    init_new_tokens_hierarchical,
)


def _base(d: int = 4) -> tuple[dict[str, int], torch.Tensor]:
    vocab = {"a": 0, "b": 1, "c": 2}
    embed = torch.tensor(
        [
            [1.0, 0.0, 0.0, 0.0],   # a
            [0.0, 1.0, 0.0, 0.0],   # b
            [0.0, 0.0, 1.0, 0.0],   # c
        ]
    )
    return vocab, embed


def test_hierarchical_simple_merge():
    """ab = (a + b) -> embedding is mean of E[a], E[b]."""
    vocab, embed = _base()
    out = init_new_tokens_hierarchical(
        new_merges=[("a", "b")],
        new_token_strs=["ab"],
        base_vocab=vocab,
        base_embed=embed,
    )
    expected = 0.5 * (embed[0] + embed[1])
    assert torch.allclose(out[0], expected)


def test_hierarchical_recursive():
    """abc = (ab, c) where ab is also new.

    E[ab] = 0.5*(a + b)
    E[abc] = 0.5*(E[ab] + E[c]) = 0.5*(0.5*(a+b) + c) = 0.25 a + 0.25 b + 0.5 c
    """
    vocab, embed = _base()
    out = init_new_tokens_hierarchical(
        new_merges=[("a", "b"), ("ab", "c")],
        new_token_strs=["ab", "abc"],
        base_vocab=vocab,
        base_embed=embed,
    )
    expected = 0.25 * embed[0] + 0.25 * embed[1] + 0.5 * embed[2]
    assert torch.allclose(out[1], expected)


def test_flat_fvt_recursive():
    """Same shapes as above, but FVT gives unweighted mean of LEAVES.

    leaves(abc) = [a, b, c]; E[abc]_FVT = (a + b + c) / 3
    """
    vocab, embed = _base()
    out = init_new_tokens_flat_fvt(
        new_merges=[("a", "b"), ("ab", "c")],
        new_token_strs=["ab", "abc"],
        base_vocab=vocab,
        base_embed=embed,
    )
    expected = (embed[0] + embed[1] + embed[2]) / 3
    assert torch.allclose(out[1], expected)


def test_hierarchical_vs_flat_diverge_on_recursion():
    """The two schemes should give different values for nested merges.

    With a left-deep tree, hierarchical weights recent merges more heavily;
    flat weights all leaves uniformly.
    """
    vocab, embed = _base()
    h = init_new_tokens_hierarchical(
        new_merges=[("a", "b"), ("ab", "c")],
        new_token_strs=["ab", "abc"],
        base_vocab=vocab,
        base_embed=embed,
    )
    f = init_new_tokens_flat_fvt(
        new_merges=[("a", "b"), ("ab", "c")],
        new_token_strs=["ab", "abc"],
        base_vocab=vocab,
        base_embed=embed,
    )
    assert not torch.allclose(h[1], f[1])


def test_unknown_token_raises():
    vocab, embed = _base()
    with pytest.raises(KeyError):
        init_new_tokens_hierarchical(
            new_merges=[("a", "z")],
            new_token_strs=["az"],
            base_vocab=vocab,
            base_embed=embed,
        )


def test_dtype_device_preserved():
    vocab, embed = _base()
    embed = embed.to(torch.float16)
    out = init_new_tokens_hierarchical(
        new_merges=[("a", "b")],
        new_token_strs=["ab"],
        base_vocab=vocab,
        base_embed=embed,
    )
    assert out.dtype == torch.float16
    assert out.device == embed.device


def test_extend_model_embeddings():
    """End-to-end smoke: extend a tiny model and verify shapes/tying."""
    from tokopt.surgery import extend_model_embeddings

    class _Cfg:
        vocab_size = 3

    class _Tied(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(3, 4)
            self.config = _Cfg()
            # Manually tie
            self.head = torch.nn.Linear(4, 3, bias=False)
            self.head.weight = self.embed.weight

        def get_input_embeddings(self):
            return self.embed

        def get_output_embeddings(self):
            return self.head

    m = _Tied()
    assert m.embed.weight.data_ptr() == m.head.weight.data_ptr()  # tied
    new_rows = torch.randn(5, 4)
    old, new = extend_model_embeddings(m, new_rows)
    assert old == 3
    assert new == 8
    assert m.embed.weight.shape == (8, 4)
    assert m.config.vocab_size == 8
    # Tying preserved
    assert m.embed.weight.data_ptr() == m.head.weight.data_ptr()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
