"""Tests for the emission rate harness orchestrator (Phase 3, Step 10).

The tally primitives are tested in test_smoke.py. Here we test:
1. find_opportunities — correct positional identification
2. measure_emission_rate end-to-end with a mock model
3. build_decomp_first_map with real tokenizers
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest


def test_find_opportunities_basic():
    from tokopt.emission import find_opportunities

    seq = [10, 20, 30, 40, 50, 60]
    new_ids = {30, 60}
    decomp_map = {30: 3, 60: 6}
    plan = find_opportunities(seq, new_token_ids=new_ids, decomp_first_map=decomp_map)
    assert plan.new_token_positions == [2, 5]
    assert plan.decomp_first_ids == [3, 6]


def test_find_opportunities_excludes_position_zero():
    from tokopt.emission import find_opportunities

    # New token at position 0 has no prefix to teacher-force on
    seq = [99, 10, 20]
    plan = find_opportunities(
        seq, new_token_ids={99, 20}, decomp_first_map={99: 1, 20: 2}
    )
    assert plan.new_token_positions == [2]  # 99 at p=0 excluded


def test_find_opportunities_empty_when_no_new():
    from tokopt.emission import find_opportunities

    seq = [1, 2, 3, 4]
    plan = find_opportunities(seq, new_token_ids=set(), decomp_first_map={})
    assert plan.new_token_positions == []


# ---------------------------------------------------------------------------
# Mock-model integration: prove the orchestrator wires the tally up correctly
# ---------------------------------------------------------------------------


@dataclass
class _MockOutput:
    logits: object  # torch.Tensor


class _MockLM:
    """A tiny mock that returns hand-crafted logits per position.

    next_token_table[position] is the id the mock will rank #1 for the
    prediction at that position (i.e., for predicting input_ids[:, position+1]).
    All other ids get score 0.
    """

    def __init__(self, vocab_size: int, next_token_table: dict[int, int]):
        import torch

        self._vocab = vocab_size
        self._table = next_token_table
        self._torch = torch
        self._device = torch.device("cpu")
        self._param = torch.nn.Parameter(torch.zeros(1))

    def parameters(self):
        yield self._param

    def __call__(self, *, input_ids, attention_mask):
        import torch

        B, T = input_ids.shape
        logits = torch.full((B, T, self._vocab), -100.0)
        for p in range(T):
            preferred = self._table.get(p)
            if preferred is not None:
                logits[:, p, preferred] = 100.0
            else:
                # uniform low — argmax falls on id 0
                logits[:, p, 0] = 1.0
        return _MockOutput(logits=logits)


def test_orchestrator_with_mock_model_all_hits():
    """Mock predicts the reference exactly at every position → 100% emission rate."""
    from tokopt.emission import measure_emission_rate

    seq = [1, 2, 50, 4, 60, 6]
    new_ids = {50, 60}
    decomp = {50: 5, 60: 7}
    # Mock predicts seq[p+1] correctly at position p, for the new-token positions.
    table = {1: 50, 3: 60}  # position 1 -> predict seq[2]=50; position 3 -> seq[4]=60
    model = _MockLM(vocab_size=100, next_token_table=table)
    tally = measure_emission_rate(
        model,
        sequences=[seq],
        new_token_ids=new_ids,
        decomp_first_map=decomp,
        k_values=(1, 5),
        batch_size=1,
        log_every=0,
    )
    assert tally.opportunities == 2
    assert tally.hits[1] == 2
    assert tally.misses[1] == 0
    assert tally.rate(1) == 1.0


def test_orchestrator_with_mock_model_all_misses():
    """Mock always predicts the decomp_first — 0% emission rate at k=1."""
    from tokopt.emission import measure_emission_rate

    seq = [1, 2, 50, 4, 60]
    new_ids = {50, 60}
    decomp = {50: 5, 60: 7}
    # Mock prefers decomp_first at the predicted position
    table = {1: 5, 3: 7}
    model = _MockLM(vocab_size=100, next_token_table=table)
    tally = measure_emission_rate(
        model,
        sequences=[seq],
        new_token_ids=new_ids,
        decomp_first_map=decomp,
        k_values=(1, 5),
        batch_size=1,
        log_every=0,
    )
    assert tally.opportunities == 2
    assert tally.hits[1] == 0
    assert tally.misses[1] == 2
    assert tally.rate(1) == 0.0


def test_orchestrator_chunking_long_sequence():
    """Sequences longer than max_seq_len are chunked, and opportunities
    in later chunks should still be counted (except at chunk-boundary p=0).
    """
    from tokopt.emission import measure_emission_rate

    # 10-token sequence, max_seq_len=5 -> 2 chunks
    seq = [1, 2, 3, 4, 50, 6, 7, 8, 9, 60]
    new_ids = {50, 60}
    decomp = {50: 0, 60: 0}
    # All "wrong" predictions
    model = _MockLM(vocab_size=100, next_token_table={})
    tally = measure_emission_rate(
        model,
        sequences=[seq],
        new_token_ids=new_ids,
        decomp_first_map=decomp,
        k_values=(1,),
        max_seq_len=5,
        batch_size=1,
        log_every=0,
    )
    # 50 is at index 4 of original (= index 4 of chunk 0); 60 at index 9 (= index 4 of chunk 1).
    # Both at p>=1 within their chunk -> both counted.
    assert tally.opportunities == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
