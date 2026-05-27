"""Embedding + LM head surgery.

Phase 2 (Step 8): slice embedding + LM head along vocab axis. Handle tied
embeddings explicitly — Qwen3.5 ties, and independent slicing would silently
desync the two.

Phase 4 (Step 13): hierarchical merge-tree init for newly-added tokens.
Flat-FVT is retained as the ablation baseline (paper §4.3).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal

InitMode = Literal["merge_tree", "flat_fvt"]


# ---------------------------------------------------------------------------
# Slicing (pruning surgery)
# ---------------------------------------------------------------------------


@dataclass
class SurgeryResult:
    new_vocab_size: int
    old_vocab_size: int
    tied: bool
    saved_to: Path


def _resolve_modules(model):
    """Return (input_embed_module, output_head_module, tied_bool)."""
    # transformers convention: model.get_input_embeddings() and
    # model.get_output_embeddings() return the right modules across architectures.
    in_emb = model.get_input_embeddings()
    out_emb = model.get_output_embeddings()
    if out_emb is None:
        # Tied models sometimes report None for get_output_embeddings
        # if the head is implemented as a tied weight via embed_tokens.
        out_emb = in_emb
    tied_weight = in_emb.weight.data_ptr() == out_emb.weight.data_ptr()
    return in_emb, out_emb, tied_weight


def slice_embeddings(
    model,
    id_map: dict[int, int],
) -> SurgeryResult:
    """Slice input embeddings + output head in-place by `id_map`.

    id_map: {old_id: new_id}. new_ids must be contiguous [0, len(id_map)).
    """
    import torch

    in_emb, out_emb, tied = _resolve_modules(model)
    old_size = in_emb.weight.shape[0]
    new_size = len(id_map)
    if new_size == 0:
        raise ValueError("id_map empty")

    # Build the index gather: new_id -> old_id
    inv = [0] * new_size
    for old, new in id_map.items():
        inv[new] = old
    idx = torch.tensor(inv, dtype=torch.long, device=in_emb.weight.device)

    new_in_weight = in_emb.weight.data.index_select(0, idx).clone().contiguous()
    in_emb.num_embeddings = new_size
    in_emb.weight = torch.nn.Parameter(new_in_weight, requires_grad=in_emb.weight.requires_grad)

    if tied:
        # Re-tie: point the head at the new input embedding.
        out_emb.weight = in_emb.weight
        if hasattr(out_emb, "out_features"):
            out_emb.out_features = new_size
    else:
        new_out_weight = out_emb.weight.data.index_select(0, idx).clone().contiguous()
        out_emb.weight = torch.nn.Parameter(
            new_out_weight, requires_grad=out_emb.weight.requires_grad
        )
        if hasattr(out_emb, "out_features"):
            out_emb.out_features = new_size

    # Update model config (in both top-level and text_config if present)
    cfg = model.config
    if hasattr(cfg, "vocab_size"):
        cfg.vocab_size = new_size
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "vocab_size"):
        cfg.text_config.vocab_size = new_size

    return SurgeryResult(
        new_vocab_size=new_size,
        old_vocab_size=old_size,
        tied=tied,
        saved_to=Path("<in-memory>"),
    )


def save_sliced_model(model, out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    return out_dir


def load_id_map(path: Path) -> dict[int, int]:
    return {int(k): int(v) for k, v in json.loads(Path(path).read_text()).items()}


# ---------------------------------------------------------------------------
# Hierarchical merge-tree init (Phase 4)
# ---------------------------------------------------------------------------


@dataclass
class MergeNode:
    """A new token: leaf (existing token_id) or binary merge of two children."""

    left: "MergeNode | int"
    right: "MergeNode | int"

    def leaves(self) -> list[int]:
        out: list[int] = []
        for child in (self.left, self.right):
            if isinstance(child, int):
                out.append(child)
            else:
                out.extend(child.leaves())
        return out


def build_merge_tree(
    new_token: str,
    *,
    base_vocab: dict[str, int],
    merges: list[tuple[str, str]],
) -> MergeNode | int:
    """Reconstruct the binary merge tree for `new_token`.

    A merge (a,b) produces a+b. Search reversed(merges) so we find the last
    merge that produced new_token (matches BPE training order).
    """
    if new_token in base_vocab:
        return base_vocab[new_token]
    for a, b in reversed(merges):
        if a + b == new_token:
            left = build_merge_tree(a, base_vocab=base_vocab, merges=merges)
            right = build_merge_tree(b, base_vocab=base_vocab, merges=merges)
            return MergeNode(left=left, right=right)
    raise ValueError(f"No merge path found for token {new_token!r}")


def init_embedding_hierarchical(
    node: MergeNode | int,
    base_embed,
    mean: Callable | None = None,
):
    """Bottom-up: each internal node is the mean of its two children."""
    if isinstance(node, int):
        return base_embed[node].clone()
    e_left = init_embedding_hierarchical(node.left, base_embed, mean=mean)
    e_right = init_embedding_hierarchical(node.right, base_embed, mean=mean)
    return 0.5 * (e_left + e_right)


def init_embedding_flat_fvt(
    leaves: list[int],
    base_embed,
):
    """Flat unweighted mean over all leaf embeddings (Gee 2022 baseline)."""
    if not leaves:
        raise ValueError("flat-FVT requires at least one leaf")
    return base_embed[leaves].mean(dim=0)


# ---------------------------------------------------------------------------
# Batch extension: initialize many new tokens in continued-BPE order
# ---------------------------------------------------------------------------


def init_new_tokens_hierarchical(
    *,
    new_merges: list[tuple[str, str]],
    new_token_strs: list[str],
    base_vocab: dict[str, int],
    base_embed,
):
    """Initialize embeddings for all new tokens via hierarchical (binary
    merge-tree) averaging. `new_merges[i]` produced `new_token_strs[i]`,
    and they MUST be in the order continued BPE added them: each new merge
    references either base vocab tokens or earlier-indexed new tokens.

    Returns a tensor of shape (len(new_token_strs), hidden_size) on the
    same device/dtype as base_embed.
    """
    import torch

    n_new = len(new_token_strs)
    if n_new != len(new_merges):
        raise ValueError("new_merges and new_token_strs must be parallel")
    out = torch.empty(n_new, base_embed.shape[1], dtype=base_embed.dtype, device=base_embed.device)
    # Map from token string -> embedding row in either base or out
    new_tok_to_idx: dict[str, int] = {s: i for i, s in enumerate(new_token_strs)}

    def lookup(tok: str):
        if tok in base_vocab:
            return base_embed[base_vocab[tok]]
        if tok in new_tok_to_idx:
            return out[new_tok_to_idx[tok]]
        raise KeyError(f"token {tok!r} not found in base or new vocab during init")

    for i, (a, b) in enumerate(new_merges):
        e_left = lookup(a)
        e_right = lookup(b)
        out[i] = 0.5 * (e_left + e_right)
    return out


def init_new_tokens_flat_fvt(
    *,
    new_merges: list[tuple[str, str]],
    new_token_strs: list[str],
    base_vocab: dict[str, int],
    base_embed,
):
    """Initialize embeddings for all new tokens via flat-FVT: each new
    token's embedding is the unweighted mean of its LEAF (base-vocab)
    constituents. Leaves are found by recursively expanding any new-token
    children through the merge list.

    Same shape/dtype/device contract as init_new_tokens_hierarchical.
    """
    import torch

    n_new = len(new_token_strs)
    if n_new != len(new_merges):
        raise ValueError("new_merges and new_token_strs must be parallel")
    out = torch.empty(n_new, base_embed.shape[1], dtype=base_embed.dtype, device=base_embed.device)

    new_tok_to_idx: dict[str, int] = {s: i for i, s in enumerate(new_token_strs)}
    leaves_cache: dict[str, list[int]] = {}

    def leaves_of(tok: str) -> list[int]:
        if tok in leaves_cache:
            return leaves_cache[tok]
        if tok in base_vocab:
            result = [base_vocab[tok]]
        else:
            idx = new_tok_to_idx[tok]
            a, b = new_merges[idx]
            result = leaves_of(a) + leaves_of(b)
        leaves_cache[tok] = result
        return result

    for i, tok in enumerate(new_token_strs):
        leaves = leaves_of(tok)
        out[i] = base_embed[leaves].mean(dim=0)
    return out


def extend_model_embeddings(model, new_rows) -> tuple[int, int]:
    """Append `new_rows` to the model's input embedding (and LM head if
    untied). Returns (old_vocab_size, new_vocab_size).

    new_rows: tensor of shape (n_new, hidden_size), same dtype/device as
    the model's embedding.
    """
    import torch

    in_emb, out_emb, tied = _resolve_modules(model)
    old_size = in_emb.weight.shape[0]
    n_new = new_rows.shape[0]
    new_size = old_size + n_new

    extended_in = torch.cat([in_emb.weight.data, new_rows.to(in_emb.weight.dtype)], dim=0).contiguous()
    in_emb.num_embeddings = new_size
    in_emb.weight = torch.nn.Parameter(extended_in, requires_grad=in_emb.weight.requires_grad)

    if tied:
        out_emb.weight = in_emb.weight
        if hasattr(out_emb, "out_features"):
            out_emb.out_features = new_size
    else:
        extended_out = torch.cat(
            [out_emb.weight.data, new_rows.to(out_emb.weight.dtype)], dim=0
        ).contiguous()
        out_emb.weight = torch.nn.Parameter(
            extended_out, requires_grad=out_emb.weight.requires_grad
        )
        if hasattr(out_emb, "out_features"):
            out_emb.out_features = new_size

    cfg = model.config
    if hasattr(cfg, "vocab_size"):
        cfg.vocab_size = new_size
    if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "vocab_size"):
        cfg.text_config.vocab_size = new_size

    return old_size, new_size
