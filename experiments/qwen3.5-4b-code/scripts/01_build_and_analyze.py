"""Phase 1 for the Qwen3.5-4B code experiment.

1. Assemble corpus from evol-codealpaca-v1 + xlam-function-calling-60k
2. Deterministic 3-way partition by content hash
3. Tokenize analysis split with Qwen3.5-4B tokenizer
4. Zipf log-log + elbow detection
5. Script classification (full vocab + used-in-corpus)
6. Write reports/01_analysis.md + reports/zipf.png + reports/zipf.json
"""

from __future__ import annotations

from pathlib import Path

from tokopt.analyze import LATIN_CODE_SCRIPTS, run_phase1
from tokopt.corpus import assemble

EXP_ROOT = Path("/data/tokopt/experiments/qwen3.5-4b-code")
CORPUS_DIR = Path("/data/tokopt/data/code-corpus")
REPORTS = EXP_ROOT / "reports"
MODEL = "Qwen/Qwen3.5-4B"


def main() -> None:
    print(f"[exp] corpus -> {CORPUS_DIR}")
    if not (CORPUS_DIR / "stats.json").exists():
        stats = assemble(
            sources=("evol-codealpaca", "xlam-fc-60k"),
            out_dir=CORPUS_DIR,
            analysis_frac=0.70,
            calibration_frac=0.15,
        )
        print(f"[exp] assembled: {stats}")
    else:
        print("[exp] corpus already assembled (delete stats.json to rebuild)")

    print(f"[exp] phase 1 analysis -> {REPORTS}")
    run_phase1(
        model_name=MODEL,
        analysis_jsonl=CORPUS_DIR / "analysis.jsonl",
        out_dir=REPORTS,
        keep_scripts=LATIN_CODE_SCRIPTS,
        corpus_stats_path=CORPUS_DIR / "stats.json",
    )


if __name__ == "__main__":
    main()
