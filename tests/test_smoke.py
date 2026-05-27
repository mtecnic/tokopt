"""Phase 0 smoke test: package imports cleanly, basic primitives work."""

from __future__ import annotations


def test_imports():
    import tokopt  # noqa: F401
    from tokopt import (  # noqa: F401
        analyze,
        bench,
        calibrate,
        corpus,
        emission,
        extend,
        gguf_export,
        prune,
        quant_check,
        surgery,
        validate,
    )


def test_version():
    import tokopt

    assert tokopt.__version__ == "0.1.0"


def test_corpus_partition_deterministic():
    from tokopt.corpus import partition

    text = "def foo(x): return x + 1"
    bucket_a = partition(text, analysis=0.7, calibration=0.15)
    bucket_b = partition(text, analysis=0.7, calibration=0.15)
    assert bucket_a == bucket_b


def test_script_classification():
    from tokopt.analyze import classify_token

    assert classify_token("hello") == "ascii"
    assert classify_token("café") == "latin"
    assert classify_token("привет") == "cyrillic"
    assert classify_token("你好") == "cjk"
    assert classify_token("hello你好") == "mixed"


def test_emission_tally_argmax_hit():
    from tokopt.emission import EmissionTally, Opportunity, tally_argmax

    tally = EmissionTally()
    opp = Opportunity(prefix_ids=[1, 2, 3], new_token_id=42, decomp_first_id=7)
    tally_argmax(top_k_ids=[42, 7, 99, 100, 101], opportunity=opp, tally=tally, argmax=42)
    assert tally.hits[1] == 1
    assert tally.hits[2] == 1
    assert tally.hits[5] == 1
    assert tally.misses[1] == 0
    assert tally.rate(1) == 1.0
    assert tally.rate(5) == 1.0


def test_emission_tally_argmax_overrides_topk0_on_ties():
    """Explicit argmax should win for hit@1 even if topk[0] disagrees (ties)."""
    from tokopt.emission import EmissionTally, Opportunity, tally_argmax

    tally = EmissionTally()
    opp = Opportunity(prefix_ids=[1], new_token_id=42, decomp_first_id=7)
    # topk[0] says new token, but greedy decoding (argmax) would emit token 7
    tally_argmax(top_k_ids=[42, 7, 99, 100, 101], opportunity=opp, tally=tally, argmax=7)
    # NOT a hit@1: greedy would emit 7, not 42
    assert tally.hits[1] == 0
    assert tally.misses[1] == 1  # argmax == decomp_first
    # But still a hit at k>=2 (set membership: 42 is in top-2)
    assert tally.hits[2] == 1
    assert tally.hits[5] == 1


def test_emission_tally_argmax_miss_recovered_at_k5():
    from tokopt.emission import EmissionTally, Opportunity, tally_argmax

    tally = EmissionTally()
    opp = Opportunity(prefix_ids=[1, 2, 3], new_token_id=42, decomp_first_id=7)
    # Argmax is decomp; new token sits at rank 4 -> miss@1, miss@2, hit@5
    tally_argmax(top_k_ids=[7, 99, 100, 42, 101], opportunity=opp, tally=tally)
    assert tally.hits[1] == 0
    assert tally.hits[2] == 0
    assert tally.hits[5] == 1
    assert tally.misses[1] == 1
    assert tally.misses[2] == 1
    assert tally.misses[5] == 0
    assert tally.rate(1) == 0.0
    assert tally.rate(5) == 1.0


def test_emission_tally_divergence():
    from tokopt.emission import EmissionTally, Opportunity, tally_argmax

    tally = EmissionTally()
    opp = Opportunity(prefix_ids=[1, 2, 3], new_token_id=42, decomp_first_id=7)
    # Argmax is neither new nor decomp, and new token is nowhere -> divergence
    tally_argmax(top_k_ids=[200, 201, 202, 203, 204], opportunity=opp, tally=tally)
    assert tally.divergences[1] == 1
    assert tally.divergences[5] == 1
    assert tally.misses[1] == 0
    assert tally.hits[1] == 0


def test_emission_tally_rate_monotonic_in_k():
    """rate@k must be non-decreasing in k under the per-k semantics."""
    import random

    from tokopt.emission import EmissionTally, Opportunity, tally_argmax

    rng = random.Random(0)
    tally = EmissionTally(k_values=(1, 2, 5, 10))
    for _ in range(200):
        new_id = rng.randrange(1000)
        decomp_id = rng.randrange(1000)
        top_ids = rng.sample(range(2000), 10)
        opp = Opportunity(prefix_ids=[0], new_token_id=new_id, decomp_first_id=decomp_id)
        tally_argmax(top_k_ids=top_ids, opportunity=opp, tally=tally)
    rates = [tally.rate(k) for k in (1, 2, 5, 10)]
    rates = [r for r in rates if r == r]  # filter NaN
    assert rates == sorted(rates), f"rate@k not monotonic: {rates}"
