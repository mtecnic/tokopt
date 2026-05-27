"""Teacher-forced emission rate @k harness (Phase 3, Step 10).

Paper §3.7 Stage 3. The decisive validation metric.

Definitions
-----------
opportunity   : a position p in the reference (V_post-tokenized) sequence
                where ref[p] is a NEW token (in V_post \\ V_pre).

hit@k         : the reference new token appears in the model's top-k logits
                at position p, conditioned teacher-forced on ref[:p].

miss@k        : NOT hit@k AND the model's argmax equals the first token of
                the new token's decomposition under V_pre.

divergence@k  : NOT hit@k AND argmax is anything else (ordinary next-token
                uncertainty, not a tokenization-path preference).

emission_rate@k = hits@k / (hits@k + misses@k)

rate@k is non-decreasing in k (a higher-k hit only relaxes the in-top-k
condition; a lower-k miss may resolve to a higher-k hit).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path


# ---------------------------------------------------------------------------
# Tallying primitives (already unit-tested in tests/test_smoke.py)
# ---------------------------------------------------------------------------


@dataclass
class EmissionTally:
    k_values: tuple[int, ...] = (1, 2, 5)
    hits: dict[int, int] = field(default_factory=dict)
    misses: dict[int, int] = field(default_factory=dict)
    divergences: dict[int, int] = field(default_factory=dict)
    opportunities: int = 0

    def __post_init__(self):
        for k in self.k_values:
            self.hits.setdefault(k, 0)
            self.misses.setdefault(k, 0)
            self.divergences.setdefault(k, 0)

    def rate(self, k: int) -> float:
        denom = self.hits[k] + self.misses[k]
        return self.hits[k] / denom if denom else float("nan")

    def to_dict(self) -> dict:
        return {
            "opportunities": self.opportunities,
            "hits": {k: self.hits[k] for k in self.k_values},
            "misses": {k: self.misses[k] for k in self.k_values},
            "divergences": {k: self.divergences[k] for k in self.k_values},
            "rate": {k: self.rate(k) for k in self.k_values},
        }


@dataclass
class Opportunity:
    """One reference position to be evaluated."""

    prefix_ids: list[int]
    new_token_id: int
    decomp_first_id: int


def tally_argmax(
    *,
    top_k_ids: list[int],
    opportunity: Opportunity,
    tally: EmissionTally,
    argmax: int | None = None,
) -> None:
    """Update tally for one opportunity given the model's top-K predictions.

    `argmax` should be the result of `pred.argmax()` — this is what greedy
    decoding would actually emit. If omitted, it defaults to top_k_ids[0]
    (the legacy behavior, which can disagree with argmax on tied logits).
    For correct hit@1 accounting under realistic decoding semantics, ALWAYS
    pass argmax explicitly when the model can produce ties (which it can
    with bf16 logits and a large vocabulary).

    Hit semantics:
      hit@1:   new_token_id == argmax (strict; matches greedy decoding)
      hit@k>1: new_token_id in top_k_ids[:k] (set membership; tied entries
               are treated as in-set by topk's natural behavior)
    """
    tally.opportunities += 1
    if argmax is None:
        argmax = top_k_ids[0]
    for k in tally.k_values:
        if k == 1:
            in_top_k = (opportunity.new_token_id == argmax)
        else:
            in_top_k = opportunity.new_token_id in top_k_ids[:k]
        if in_top_k:
            tally.hits[k] += 1
        elif argmax == opportunity.decomp_first_id:
            tally.misses[k] += 1
        else:
            tally.divergences[k] += 1


# ---------------------------------------------------------------------------
# Opportunity finder
# ---------------------------------------------------------------------------


@dataclass
class OpportunityPlan:
    """All opportunities found for a single sequence under V_post."""

    sequence_ids: list[int]               # V_post token ids
    new_token_positions: list[int]        # positions p in sequence where seq[p] is new
    decomp_first_ids: list[int]           # decomp_first_id for each opportunity, aligned


def find_opportunities(
    sequence_ids: list[int],
    *,
    new_token_ids: set[int],
    decomp_first_map: dict[int, int],
    min_position: int = 1,
) -> OpportunityPlan:
    """Identify positions in `sequence_ids` where a new token appears.

    Position 0 is excluded by default (no prefix to teacher-force on).

    `decomp_first_map` maps each new token id to the first token id of its
    pre-extension decomposition (in V_post id space — this is fine when V_post
    is a strict superset of V_pre).
    """
    positions: list[int] = []
    decomps: list[int] = []
    for p in range(min_position, len(sequence_ids)):
        tid = sequence_ids[p]
        if tid in new_token_ids:
            positions.append(p)
            decomps.append(decomp_first_map[tid])
    return OpportunityPlan(
        sequence_ids=sequence_ids,
        new_token_positions=positions,
        decomp_first_ids=decomps,
    )


def build_decomp_first_map(
    *,
    new_token_ids: Iterable[int],
    post_tokenizer,
    pre_tokenizer,
) -> dict[int, int]:
    """For each new token id (in V_post), determine the first token id of
    its decomposition under V_pre.

    Both tokenizers share id space for all tokens in V_pre (V_post is a
    strict superset; the new tokens are appended). The returned ID is the
    pre-tokenizer's first encoded id for the new token's text.
    """
    out: dict[int, int] = {}
    for tid in new_token_ids:
        text = post_tokenizer.decode([tid], skip_special_tokens=False)
        if not text:
            continue
        decomp = pre_tokenizer.encode(text, add_special_tokens=False)
        if not decomp:
            continue
        out[tid] = decomp[0]
    return out


# ---------------------------------------------------------------------------
# Inference loop
# ---------------------------------------------------------------------------


def measure_emission_rate(
    model,
    *,
    sequences: list[list[int]],
    new_token_ids: set[int],
    decomp_first_map: dict[int, int],
    k_values: tuple[int, ...] = (1, 2, 5),
    max_seq_len: int = 4096,
    batch_size: int = 4,
    device: str | None = None,
    log_every: int = 100,
) -> EmissionTally:
    """Teacher-forced emission rate measurement.

    For each input sequence, run a full forward pass and read out the
    top-K predictions at every (p-1) position whose target ref[p] is a
    new token. Sequences longer than `max_seq_len` are chunked; chunks
    after the first lose the opportunity at p=0 of each chunk by design.

    The model's vocab size must be at least max(new_token_ids) + 1.
    """
    import torch

    tally = EmissionTally(k_values=k_values)
    if device is None:
        device = next(model.parameters()).device

    k_max = max(k_values)

    # Chunk long sequences
    chunks: list[list[int]] = []
    for seq in sequences:
        for i in range(0, len(seq), max_seq_len):
            chunks.append(seq[i : i + max_seq_len])

    pad_id = 0  # arbitrary; masked out by attention_mask

    processed_opps = 0
    for batch_start in range(0, len(chunks), batch_size):
        batch = chunks[batch_start : batch_start + batch_size]
        max_len = max(len(c) for c in batch)
        ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(batch), max_len), dtype=torch.long, device=device)
        for b, c in enumerate(batch):
            ids[b, : len(c)] = torch.tensor(c, dtype=torch.long, device=device)
            mask[b, : len(c)] = 1

        with torch.no_grad():
            out = model(input_ids=ids, attention_mask=mask)
            logits = out.logits  # [B, T, V]

        for b, chunk in enumerate(batch):
            plan = find_opportunities(
                chunk,
                new_token_ids=new_token_ids,
                decomp_first_map=decomp_first_map,
            )
            for p, decomp_id in zip(plan.new_token_positions, plan.decomp_first_ids, strict=True):
                pred = logits[b, p - 1]  # [V]
                top_ids = pred.topk(k_max).indices.tolist()
                argmax = int(pred.argmax())  # canonical greedy choice; lowest index on ties
                opp = Opportunity(
                    prefix_ids=chunk[:p],
                    new_token_id=chunk[p],
                    decomp_first_id=decomp_id,
                )
                tally_argmax(top_k_ids=top_ids, opportunity=opp, tally=tally, argmax=argmax)
                processed_opps += 1
                if log_every and processed_opps % log_every == 0:
                    print(
                        f"[emission] processed {processed_opps} opportunities, "
                        f"rate@1={tally.rate(1):.3f} rate@5={tally.rate(5):.3f}"
                    )

    return tally


# ---------------------------------------------------------------------------
# Free-generation emission rate (deployment-faithful, noisier)
# ---------------------------------------------------------------------------


def free_generation_emission_rate(
    *,
    n_new_in_generation: int,
    n_new_in_reference: int,
) -> float:
    """Ratio of new-token occurrences in unconstrained generation to the
    rate seen in the reference tokenization of matched text. 1.0 means the
    model emits new tokens at the same density as the ideal tokenization.

    The two counts must be on matched text quantities (e.g. both
    normalized per 1000 generated tokens or per same prompt set).
    """
    if n_new_in_reference == 0:
        return float("nan")
    return n_new_in_generation / n_new_in_reference


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def write_emission_report(
    path: Path,
    *,
    title: str,
    tally: EmissionTally,
    n_sequences: int,
    extra: dict | None = None,
) -> None:
    lines = [
        f"# {title}\n",
        "## Setup\n",
        f"- sequences evaluated: {n_sequences:,}",
        f"- opportunities found: **{tally.opportunities:,}**",
        "",
        "## Per-k emission rate\n",
        "| k | hits | misses | divergences | rate |",
        "|---:|---:|---:|---:|---:|",
    ]
    for k in tally.k_values:
        lines.append(
            f"| {k} | {tally.hits[k]:,} | {tally.misses[k]:,} | "
            f"{tally.divergences[k]:,} | **{tally.rate(k):.3f}** |"
        )
    if extra:
        lines += ["", "## Extra\n"]
        for k, v in extra.items():
            lines.append(f"- {k}: {v}")
    Path(path).write_text("\n".join(lines))
