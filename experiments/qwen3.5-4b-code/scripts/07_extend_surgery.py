"""Phase 4b — apply merge-tree init AND flat-FVT to the pruned model.

Produces TWO extended-model checkpoints:
    experiments/qwen3.5-4b-code/checkpoints/ext10k-mergetree/
    experiments/qwen3.5-4b-code/checkpoints/ext10k-flatfvt/

Both share the same extended tokenizer (tokenizers/ext10k/) but differ in
how new-token embeddings are initialized. This pair feeds the Step 17
initialization ablation (Phase 7).

Runs CPU-only (no GPU needed); peak ~16 GB RAM.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from tokopt.surgery import (
    extend_model_embeddings,
    init_new_tokens_flat_fvt,
    init_new_tokens_hierarchical,
)

EXP_ROOT = Path("/data/tokopt/experiments/qwen3.5-4b-code")
PRUNED_CKPT = EXP_ROOT / "checkpoints" / "pruned"
EXT_TOK = EXP_ROOT / "tokenizers" / "ext10k"
OUT_MERGETREE = EXP_ROOT / "checkpoints" / "ext10k-mergetree"
OUT_FLATFVT = EXP_ROOT / "checkpoints" / "ext10k-flatfvt"


def _load_new_merges_and_tokens() -> tuple[list[tuple[str, str]], list[str]]:
    new_merges = [tuple(m) for m in json.loads((EXT_TOK / "new_merges.json").read_text())]
    # Recover the new token strings (concatenation of left + right)
    new_token_strs = [a + b for a, b in new_merges]
    return new_merges, new_token_strs


def _do_extension(out_dir: Path, init_fn) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n[{out_dir.name}] loading pruned checkpoint on CPU...")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        PRUNED_CKPT,
        dtype=torch.bfloat16,
        device_map={"": "cpu"},
        low_cpu_mem_usage=True,
    )
    print(f"[{out_dir.name}]   loaded in {time.time()-t0:.1f}s")

    # Pull the BASE BPE vocab (NOT the extended one) — these are the rows
    # currently present in the model's embedding.
    pruned_tok_json = json.loads((PRUNED_CKPT / "tokenizer.json").read_text())
    base_vocab: dict[str, int] = dict(pruned_tok_json["model"]["vocab"])
    base_embed = model.get_input_embeddings().weight
    print(f"[{out_dir.name}] base vocab: {len(base_vocab):,}, embed shape: {tuple(base_embed.shape)}")

    new_merges, new_token_strs = _load_new_merges_and_tokens()
    print(f"[{out_dir.name}] new tokens to initialize: {len(new_token_strs):,}")

    t0 = time.time()
    new_rows = init_fn(
        new_merges=new_merges,
        new_token_strs=new_token_strs,
        base_vocab=base_vocab,
        base_embed=base_embed,
    )
    print(f"[{out_dir.name}] computed init in {time.time()-t0:.1f}s, shape {tuple(new_rows.shape)}")

    # Diagnostics: how does the norm distribution of new embeddings compare to base?
    base_norms = base_embed.float().norm(dim=1)
    new_norms = new_rows.float().norm(dim=1)
    print(
        f"[{out_dir.name}] base embed norm: mean={base_norms.mean():.3f} std={base_norms.std():.3f}; "
        f"new embed norm: mean={new_norms.mean():.3f} std={new_norms.std():.3f}"
    )

    # IMPORTANT: extending shifts the *order* of added_tokens by n_new, so the
    # model.config.vocab_size after extend = old + n_new. But the tokenizer
    # places added_tokens AFTER the new tokens. So model row layout is:
    #   [0 .. n_ord)              ordinary pruned BPE
    #   [n_ord .. n_ord+n_new)    new tokens (just appended)
    #   [n_ord+n_new .. end)      shifted added_tokens
    # The pruned model currently has rows [0 .. n_ord+n_added). We need to
    # INSERT n_new rows BETWEEN ordinary and added_tokens, not at the end.
    n_ord = max(base_vocab.values()) + 1
    n_added = base_embed.shape[0] - n_ord  # currently appended after ordinary
    print(f"[{out_dir.name}] layout: n_ord={n_ord}, n_added={n_added}")

    # Split base_embed into [ordinary | added]
    ord_rows = base_embed[:n_ord]
    added_rows = base_embed[n_ord:n_ord + n_added]
    # New embedding layout
    extended = torch.cat([ord_rows, new_rows.to(base_embed.dtype), added_rows], dim=0).contiguous()
    new_total = extended.shape[0]
    print(f"[{out_dir.name}] extended embed shape: {tuple(extended.shape)}")

    # Replace the embedding parameter in place
    in_emb = model.get_input_embeddings()
    in_emb.num_embeddings = new_total
    in_emb.weight = torch.nn.Parameter(extended, requires_grad=in_emb.weight.requires_grad)
    # Re-tie head
    out_emb = model.get_output_embeddings()
    if out_emb is not None:
        out_emb.weight = in_emb.weight
        if hasattr(out_emb, "out_features"):
            out_emb.out_features = new_total

    # Update config
    cfg = model.config
    if hasattr(cfg, "vocab_size"):
        cfg.vocab_size = new_total
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "vocab_size"):
        cfg.text_config.vocab_size = new_total

    print(f"[{out_dir.name}] saving model...")
    t0 = time.time()
    model.save_pretrained(out_dir, safe_serialization=True)
    print(f"[{out_dir.name}] saved in {time.time()-t0:.1f}s")

    # Copy extended tokenizer alongside for self-contained loading
    for f in EXT_TOK.glob("*"):
        shutil.copy(f, out_dir / f.name)

    # Verify
    print(f"[{out_dir.name}] verifying load round-trip...")
    cfg2 = AutoConfig.from_pretrained(out_dir)
    tok2 = AutoTokenizer.from_pretrained(out_dir)
    vs = cfg2.vocab_size if hasattr(cfg2, "vocab_size") else cfg2.text_config.vocab_size
    print(f"[{out_dir.name}]   config.vocab_size={vs}, len(tokenizer)={len(tok2)}")
    sample = "def fibonacci(n):\n    return n if n < 2 else fibonacci(n-1) + fibonacci(n-2)"
    ids = tok2.encode(sample, add_special_tokens=False)
    assert max(ids) < vs, f"tokenizer produced id {max(ids)} >= vocab_size {vs}"
    print(f"[{out_dir.name}]   sample encode max id: {max(ids)} (vs vocab_size {vs}) OK")

    del model
    import gc
    gc.collect()


def main() -> None:
    if not (EXT_TOK / "new_merges.json").exists():
        raise SystemExit(f"{EXT_TOK / 'new_merges.json'} missing — run 06_extend.py first")

    _do_extension(OUT_MERGETREE, init_new_tokens_hierarchical)
    _do_extension(OUT_FLATFVT, init_new_tokens_flat_fvt)

    print("\n[extend-surgery] done.")
    for d in (OUT_MERGETREE, OUT_FLATFVT):
        total = sum(f.stat().st_size for f in d.glob("*") if f.is_file()) / 1e9
        print(f"  {d.name}: {total:.2f} GB")


if __name__ == "__main__":
    main()
