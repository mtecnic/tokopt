"""Phase 2a — tokenizer pruning for Qwen3.5-4B code.

Loads Phase 1 frequency data, applies script-aware + low-frequency
leaf-aware pruning, validates round-trip, writes:
    experiments/qwen3.5-4b-code/tokenizers/pruned/tokenizer.json
    experiments/qwen3.5-4b-code/tokenizers/pruned/id_map.json
    experiments/qwen3.5-4b-code/reports/02_prune.md

The downstream surgery script (03_surgery_and_sanity.py) consumes id_map.json.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from huggingface_hub import try_to_load_from_cache
from transformers import AutoTokenizer

from tokopt.analyze import LATIN_CODE_SCRIPTS, classify_token
from tokopt.prune import (
    PruneConfig,
    apply_prune_to_tokenizer,
    iterative_leaf_prune,
    load_tokenizer_data,
    make_decoder,
    predicate_or,
    predicate_script,
    predicate_low_freq,
    rewrite_tokenizer_config,
)

EXP_ROOT = Path("/data/tokopt/experiments/qwen3.5-4b-code")
MODEL = "Qwen/Qwen3.5-4B"
TOKENIZERS_DIR = EXP_ROOT / "tokenizers" / "pruned"
REPORTS = EXP_ROOT / "reports"
FREQ_JSON = REPORTS / "freq.json"

FREQ_THRESHOLD = 0  # drop tokens with corpus freq exactly 0 (never seen)


def main() -> None:
    TOKENIZERS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Load Phase 1 freq data (full map) ---
    if not FREQ_JSON.exists():
        raise SystemExit(
            f"{FREQ_JSON} missing — re-run 01_build_and_analyze.py"
        )
    freq_map: dict[int, int] = {
        int(tid): int(f) for tid, f in json.loads(FREQ_JSON.read_text()).items()
    }
    n_active = len(freq_map)
    print(f"[prune] {n_active:,} active tokens from Phase 1")

    # --- Load tokenizer.json ---
    tok_json = try_to_load_from_cache(MODEL, "tokenizer.json")
    if tok_json is None:
        raise SystemExit(f"tokenizer.json for {MODEL} not in HF cache")
    td = load_tokenizer_data(Path(tok_json))
    print(
        f"[prune] loaded tokenizer: vocab={len(td.vocab):,} merges={len(td.merges):,} "
        f"special={len(td.special_ids)} byte_fb={len(td.byte_fallback_ids)}"
    )

    # --- Build drop predicate: (non-keep-script) OR (freq <= threshold) ---
    decode = make_decoder(td)
    pred_script_only = predicate_script(LATIN_CODE_SCRIPTS, decode_token=decode)
    pred_low_freq = predicate_low_freq(freq_map, FREQ_THRESHOLD)
    drop_pred = predicate_or(pred_script_only, pred_low_freq)

    cfg = PruneConfig(keep_scripts=LATIN_CODE_SCRIPTS)
    print("[prune] running iterative leaf-aware prune...")
    result = iterative_leaf_prune(td=td, drop_predicate=drop_pred, cfg=cfg)
    kept = len(result.kept_ids)
    dropped = len(result.dropped_ids)
    print(
        f"[prune] kept={kept:,} dropped={dropped:,} "
        f"merges_kept={len(result.kept_merges):,} iterations={result.iterations}"
    )
    print(f"[prune] reasons: {result.drop_reasons}")

    # --- Write new tokenizer.json + id_map.json ---
    out_tok = TOKENIZERS_DIR / "tokenizer.json"
    id_map = apply_prune_to_tokenizer(td, result, out_tok)
    print(f"[prune] wrote {out_tok}  ({out_tok.stat().st_size/1e6:.1f} MB)")

    # tokenizer_config.json needs ID remapping for added_tokens_decoder
    cfg_src = try_to_load_from_cache(MODEL, "tokenizer_config.json")
    if cfg_src:
        rewrite_tokenizer_config(Path(cfg_src), TOKENIZERS_DIR / "tokenizer_config.json", id_map)
    chat_src = try_to_load_from_cache(MODEL, "chat_template.jinja")
    if chat_src:
        shutil.copy(chat_src, TOKENIZERS_DIR / "chat_template.jinja")

    # --- Round-trip correctness check (Stage 1 of paper §3.7) ---
    print("[prune] loading new tokenizer for round-trip test...")
    new_tok = AutoTokenizer.from_pretrained(TOKENIZERS_DIR)
    base_tok = AutoTokenizer.from_pretrained(MODEL)

    # In-domain text
    in_domain_samples = [
        "def add(a, b):\n    return a + b\n",
        "for i in range(10):\n    print(i)\n",
        '{"tool": "search", "args": {"query": "python list comprehension"}}',
        "ls -la /usr/bin | grep python",
    ]
    # Out-of-domain (pruned-script) text — must fall back via byte-level
    oo_domain_samples = [
        "你好世界",          # Chinese
        "привет мир",       # Russian
        "مرحبا بالعالم",   # Arabic
    ]

    failures = []
    for s in in_domain_samples + oo_domain_samples:
        ids = new_tok.encode(s, add_special_tokens=False)
        rt = new_tok.decode(ids, skip_special_tokens=False)
        if rt != s:
            failures.append((s, rt))

    # Compression check: NSL ratio on in-domain
    base_lens = [len(base_tok.encode(s, add_special_tokens=False)) for s in in_domain_samples]
    new_lens = [len(new_tok.encode(s, add_special_tokens=False)) for s in in_domain_samples]
    nsl_in_domain = sum(new_lens) / sum(base_lens)
    oo_base = [len(base_tok.encode(s, add_special_tokens=False)) for s in oo_domain_samples]
    oo_new = [len(new_tok.encode(s, add_special_tokens=False)) for s in oo_domain_samples]
    nsl_oo_domain = sum(oo_new) / sum(oo_base)

    # --- Report ---
    lines = [
        f"# Phase 2a Prune Report — {MODEL}\n",
        "## Config",
        "",
        f"- keep scripts: `{sorted(LATIN_CODE_SCRIPTS)}`",
        f"- frequency threshold: drop tokens with corpus freq ≤ {FREQ_THRESHOLD}",
        f"- byte-fallback (256 tokens) and {len(td.special_ids)} special tokens always retained",
        "",
        "## Results",
        "",
        f"- original vocab: **{len(td.vocab):,}**",
        f"- kept: **{kept:,}** ({kept/len(td.vocab):.1%})",
        f"- dropped: **{dropped:,}** ({dropped/len(td.vocab):.1%})",
        f"- merges retained: **{len(result.kept_merges):,}** of {len(td.merges):,} "
        f"({len(result.kept_merges)/len(td.merges):.1%})",
        f"- prune iterations: {result.iterations}",
        f"- drop reasons: {result.drop_reasons}",
        "",
        "## Round-trip correctness",
        "",
        f"- in-domain samples passed: {len(in_domain_samples) - sum(1 for f in failures if f[0] in in_domain_samples)}/{len(in_domain_samples)}",
        f"- out-of-domain (pruned-script) samples passed: {len(oo_domain_samples) - sum(1 for f in failures if f[0] in oo_domain_samples)}/{len(oo_domain_samples)}",
        f"- total failures: **{len(failures)}**",
    ]
    if failures:
        lines.append("\n### Failures\n")
        for s, rt in failures[:10]:
            lines.append(f"- input: `{s!r}`\n  output: `{rt!r}`")
    lines += [
        "",
        "## Compression spot-check (NSL = new/base sequence length)",
        "",
        f"- in-domain NSL: **{nsl_in_domain:.3f}**  (per-sample: base={base_lens}, new={new_lens})",
        f"- pruned-script NSL: **{nsl_oo_domain:.3f}**  (per-sample: base={oo_base}, new={oo_new})",
        "",
        "Pruned-script NSL should be much higher than 1 (byte-fallback inflates length).",
        "In-domain NSL should be ~1.0 (pruning alone removes unused tokens; doesn't compress).",
        "",
        "## Next",
        "",
        "- 03_surgery_and_sanity.py: slice embedding + LM head, save model, sanity inference.",
    ]
    (REPORTS / "02_prune.md").write_text("\n".join(lines))
    print(f"[prune] report -> {REPORTS / '02_prune.md'}")
    if failures:
        print(f"[prune] WARNING: {len(failures)} round-trip failures (see report)")


if __name__ == "__main__":
    main()
