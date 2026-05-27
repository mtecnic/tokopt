"""Zipf and script analysis of an existing tokenizer (Phase 1, Steps 3-4)."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

# Unicode script categories we explicitly distinguish. Anything not matching
# falls into "other"; multi-script tokens fall into "mixed".
SCRIPT_RANGES: dict[str, list[tuple[int, int]]] = {
    "latin": [(0x0000, 0x024F), (0x1E00, 0x1EFF)],
    "cyrillic": [(0x0400, 0x04FF), (0x0500, 0x052F)],
    "greek": [(0x0370, 0x03FF)],
    "hebrew": [(0x0590, 0x05FF)],
    "arabic": [(0x0600, 0x06FF), (0x0750, 0x077F)],
    "devanagari": [(0x0900, 0x097F)],
    "bengali": [(0x0980, 0x09FF)],
    "tamil": [(0x0B80, 0x0BFF)],
    "thai": [(0x0E00, 0x0E7F)],
    "hangul": [(0xAC00, 0xD7AF), (0x1100, 0x11FF)],
    "hiragana": [(0x3040, 0x309F)],
    "katakana": [(0x30A0, 0x30FF)],
    "cjk": [(0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0x20000, 0x2A6DF)],
    "math": [(0x2200, 0x22FF), (0x27C0, 0x27EF), (0x1D400, 0x1D7FF)],
    "box": [(0x2500, 0x257F), (0x2580, 0x259F)],
}

LATIN_CODE_SCRIPTS = {"latin", "ascii"}
DEFAULT_KEEP_FOR_CODE = LATIN_CODE_SCRIPTS


def char_script(cp: int) -> str:
    """Map a single codepoint to one of the known script labels, or 'other'."""
    if cp < 0x80:
        return "ascii"
    for label, ranges in SCRIPT_RANGES.items():
        for lo, hi in ranges:
            if lo <= cp <= hi:
                return label
    return "other"


def token_scripts(token_str: str) -> set[str]:
    """Return the set of script labels present in a decoded token string."""
    if not token_str:
        return {"empty"}
    return {char_script(ord(c)) for c in token_str}


def classify_token(token_str: str) -> str:
    """Single canonical label: 'ascii' | <script> | 'mixed' | 'empty'.

    ASCII letters are a subset of Latin, so ASCII+latin collapses to 'latin'.
    Otherwise any multi-script token is 'mixed'.
    """
    scripts = token_scripts(token_str)
    if len(scripts) == 1:
        return next(iter(scripts))
    if scripts == {"ascii", "latin"}:
        return "latin"
    return "mixed"


@dataclass
class ZipfStats:
    rank: list[int]
    freq: list[int]
    token_ids: list[int]  # parallel to rank: the token id at each rank
    n_tokens: int
    n_unique: int

    def elbow_rank(self, *, drop_threshold: float = 0.5) -> int:
        """Estimate the Zipfian elbow: rank at which log-freq drops sharply
        below the head-region slope.

        Uses log10 slopes; head slope measured across ranks [10, 100].
        """
        import math

        if len(self.freq) < 200:
            return len(self.freq)
        log_r = [math.log10(r) for r in self.rank]
        log_f = [math.log10(max(f, 1)) for f in self.freq]
        head_slope = (log_f[99] - log_f[9]) / (log_r[99] - log_r[9])
        for i in range(200, len(self.freq) - 50, 50):
            local = (log_f[i + 50] - log_f[i]) / (log_r[i + 50] - log_r[i])
            if local < head_slope - drop_threshold:
                return self.rank[i]
        return self.rank[-1]


def token_frequencies(token_ids_stream: Iterable[int]) -> ZipfStats:
    counter: Counter[int] = Counter()
    n = 0
    for tid in token_ids_stream:
        counter[tid] += 1
        n += 1
    ranked = counter.most_common()
    return ZipfStats(
        rank=list(range(1, len(ranked) + 1)),
        freq=[c for _, c in ranked],
        token_ids=[t for t, _ in ranked],
        n_tokens=n,
        n_unique=len(ranked),
    )


# ---------------------------------------------------------------------------
# Per-token + per-script aggregations
# ---------------------------------------------------------------------------


def script_breakdown(tokenizer, vocab_size: int) -> dict[str, int]:
    """Count tokens by script class across the full vocabulary."""
    counts: Counter[str] = Counter()
    for tid in range(vocab_size):
        try:
            token_str = tokenizer.decode([tid], skip_special_tokens=False)
        except Exception:
            counts["error"] += 1
            continue
        counts[classify_token(token_str)] += 1
    return dict(counts)


def script_usage(
    tokenizer,
    zipf: ZipfStats,
) -> dict[str, dict[str, int]]:
    """For each script class, how many distinct tokens are in vocab, and
    how many were *actually used* in the analysis corpus (with what total freq)."""
    used: dict[str, dict[str, int]] = {}
    for tid, freq in zip(zipf.token_ids, zipf.freq, strict=True):
        try:
            token_str = tokenizer.decode([tid], skip_special_tokens=False)
        except Exception:
            continue
        cls = classify_token(token_str)
        rec = used.setdefault(cls, {"distinct": 0, "total_freq": 0})
        rec["distinct"] += 1
        rec["total_freq"] += freq
    return used


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def write_zipf_plot(zipf: ZipfStats, path: Path, *, title: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.loglog(zipf.rank, zipf.freq, lw=0.7)
    elbow = zipf.elbow_rank()
    if elbow < zipf.rank[-1]:
        ax.axvline(elbow, color="red", ls="--", alpha=0.5, label=f"elbow @ rank {elbow:,}")
        ax.legend()
    ax.set_xlabel("rank")
    ax.set_ylabel("frequency")
    ax.set_title(title or "Token rank-frequency (log-log)")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_report(
    out_path: Path,
    *,
    model_name: str,
    vocab_size: int,
    zipf: ZipfStats,
    full_script_breakdown: dict[str, int],
    used_script_breakdown: dict[str, dict[str, int]],
    corpus_stats: dict,
    keep_scripts: set[str],
) -> None:
    elbow = zipf.elbow_rank()
    coverage = zipf.n_unique / vocab_size

    # pruning budget: tokens whose class is NOT in keep_scripts, AND tokens
    # past the elbow
    drop_by_script = sum(c for k, c in full_script_breakdown.items() if k not in keep_scripts)
    drop_by_elbow = max(0, vocab_size - elbow)

    lines = [
        f"# Phase 1 Analysis Report — {model_name}\n",
        "## Corpus\n",
        f"- analysis tokens: **{zipf.n_tokens:,}**",
        f"- unique tokens active: **{zipf.n_unique:,}** ({coverage:.1%} of {vocab_size:,})",
        f"- sources: {corpus_stats.get('source_counts', {})}",
        f"- documents: {sum(corpus_stats.get('bucket_counts', {}).values()):,} (post-dedup)",
        f"- duplicates dropped: {corpus_stats.get('dup_count', 0):,}",
        "",
        "## Zipf structure\n",
        f"- elbow rank: **{elbow:,}**",
        f"- vocabulary past elbow: **{vocab_size - elbow:,}** ({(vocab_size - elbow)/vocab_size:.1%})",
        f"- tokens with freq=1 in corpus: {sum(1 for f in zipf.freq if f == 1):,}",
        f"- top-10 most frequent token ids: {zipf.token_ids[:10]}",
        "",
        "## Script breakdown (full vocabulary)\n",
        "| script | count | % of vocab |",
        "|---|---:|---:|",
    ]
    for cls in sorted(full_script_breakdown, key=lambda k: -full_script_breakdown[k]):
        c = full_script_breakdown[cls]
        lines.append(f"| `{cls}` | {c:,} | {c/vocab_size:.1%} |")

    lines += [
        "",
        "## Script breakdown (tokens actually seen in corpus)\n",
        "| script | distinct used | total occurrences |",
        "|---|---:|---:|",
    ]
    for cls in sorted(used_script_breakdown, key=lambda k: -used_script_breakdown[k]["total_freq"]):
        rec = used_script_breakdown[cls]
        lines.append(f"| `{cls}` | {rec['distinct']:,} | {rec['total_freq']:,} |")

    lines += [
        "",
        "## Pruning budget proposal\n",
        f"- keep scripts: `{sorted(keep_scripts)}`",
        f"- drop by script: ~**{drop_by_script:,}** tokens ({drop_by_script/vocab_size:.1%})",
        f"- drop by Zipf elbow: ~**{drop_by_elbow:,}** tokens ({drop_by_elbow/vocab_size:.1%})",
        f"- estimated post-prune vocab: ~**{vocab_size - drop_by_script:,}** "
        f"(script only) / **{vocab_size - max(drop_by_script, drop_by_elbow):,}** (combined upper bound)",
        "",
        "## Next",
        "",
        "- If `drop_by_script + drop_by_elbow` exceeds ~30% of vocabulary,",
        "  proceed to Phase 2 (pruning + surgery).",
        "- If less, the framework's compression ceiling for this distribution",
        "  is lower than projected; reconsider corpus or domain scope.",
        "",
    ]

    out_path.write_text("\n".join(lines))


# ---------------------------------------------------------------------------
# Orchestrator (used by experiment scripts)
# ---------------------------------------------------------------------------


def run_phase1(
    *,
    model_name: str,
    analysis_jsonl: Path,
    out_dir: Path,
    keep_scripts: set[str],
    corpus_stats_path: Path | None = None,
    max_docs: int | None = None,
) -> None:
    """End-to-end Phase 1: tokenize + Zipf + scripts + report."""
    from transformers import AutoTokenizer

    from tokopt.corpus import iter_jsonl_text

    out_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    vocab_size = len(tokenizer)

    def id_stream():
        for n, text in enumerate(iter_jsonl_text(analysis_jsonl)):
            if max_docs is not None and n >= max_docs:
                break
            for tid in tokenizer.encode(text, add_special_tokens=False):
                yield tid

    print(f"[phase1] tokenizing analysis split ({analysis_jsonl})...")
    zipf = token_frequencies(id_stream())
    print(f"[phase1] {zipf.n_tokens:,} tokens, {zipf.n_unique:,} unique")

    print("[phase1] classifying full vocabulary by script...")
    full_breakdown = script_breakdown(tokenizer, vocab_size)
    print(f"[phase1] {full_breakdown}")

    print("[phase1] classifying used tokens by script...")
    used = script_usage(tokenizer, zipf)

    print("[phase1] plotting Zipf...")
    write_zipf_plot(zipf, out_dir / "zipf.png", title=f"{model_name} — analysis split")

    corpus_stats: dict = {}
    if corpus_stats_path and corpus_stats_path.exists():
        corpus_stats = json.loads(corpus_stats_path.read_text())

    print("[phase1] writing report...")
    write_report(
        out_dir / "01_analysis.md",
        model_name=model_name,
        vocab_size=vocab_size,
        zipf=zipf,
        full_script_breakdown=full_breakdown,
        used_script_breakdown=used,
        corpus_stats=corpus_stats,
        keep_scripts=keep_scripts,
    )

    # save raw stats for downstream phases
    (out_dir / "zipf.json").write_text(
        json.dumps(
            {
                "n_tokens": zipf.n_tokens,
                "n_unique": zipf.n_unique,
                "elbow": zipf.elbow_rank(),
                "rank": zipf.rank[:5000],   # cap for file size
                "freq": zipf.freq[:5000],
                "token_ids": zipf.token_ids[:5000],
                "full_script_breakdown": full_breakdown,
                "used_script_breakdown": used,
            }
        )
    )
    # Full per-token frequency map; downstream pruning needs every active token,
    # not just the top-5K.
    (out_dir / "freq.json").write_text(
        json.dumps({str(tid): f for tid, f in zip(zipf.token_ids, zipf.freq, strict=True)})
    )
    print(f"[phase1] done -> {out_dir}")
