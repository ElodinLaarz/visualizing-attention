"""GPT-2 introspection: load the model once, run forward passes, return reduced view-models.

The rule for this whole service: never return raw vocab-size or full-tensor blobs. Reduce to what
a view needs (top-k, a single layer's per-head matrices) and round floats for the wire.
"""

from __future__ import annotations

import math
import os
import threading
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_NAME: str = os.getenv("MODEL_NAME", "gpt2")
MAX_TOKENS: int = int(os.getenv("MAX_TOKENS", "48"))
TOP_K: int = 20
ROUND: int = 4
PROJ_ROWS: int = 24
PROJ_COLS: int = 16
GEN_STEPS: int = int(os.getenv("GEN_STEPS", "8"))  # tokens to greedily decode for the KV-cache view
KV_STRIP: int = 16  # a cached K/V vector (d_head dims) downsamples to this many signed cells

# /embed (query-geometry) tolerance. This little total PCA variance means the Q/K cloud
# has no useful two-dimensional structure.
EMBED_DEGEN_TOL: float = 1e-6

_tokenizer: Any = None
_model: Any = None
# Greedily-decoded sequences, keyed by (prompt ids, n_new) -> (full ids, stopped_on_eos).
# Layer/head-independent, so this re-slices a different layer/head without re-decoding.
_gen_cache: dict[tuple[tuple[int, ...], int], tuple[list[int], bool]] = {}
# Serializes every model forward. The Q/K/V hooks live on modules SHARED across requests, so a
# concurrent forward (the UI fires several panels at once) would otherwise fire — and overwrite
# — another request's capture. Forwards are cheap and the Go BFF caches results, so a single
# user never feels this; it just makes the shared-module captures correct under concurrency.
_model_lock = threading.Lock()
# Guards the lazy model build so two cold requests don't both load it (double-checked in load()).
_load_lock = threading.Lock()


def load() -> tuple[Any, Any]:
    """Lazily load tokenizer + model (downloaded on first call) and cache them."""
    global _tokenizer, _model
    if _model is None:
        with _load_lock:
            if _model is None:
                tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
                # eager attention guarantees output_attentions returns real matrices;
                # SDPA/flash backends (default in recent transformers) may not.
                model = AutoModelForCausalLM.from_pretrained(
                    MODEL_NAME, attn_implementation="eager"
                )
                model.tie_weights()
                if tokenizer.pad_token is None:
                    tokenizer.pad_token = tokenizer.eos_token
                model.eval()
                _tokenizer = tokenizer
                _model = model
    return _tokenizer, _model


def _encode(text: str) -> tuple[torch.Tensor, bool]:
    tokenizer, _ = load()
    ids: torch.Tensor = tokenizer(text, return_tensors="pt")["input_ids"][0]
    truncated = ids.shape[0] > MAX_TOKENS
    if truncated:
        ids = ids[:MAX_TOKENS]
    return ids, truncated


def _decode_each(ids: list[int]) -> list[str]:
    tokenizer, _ = load()
    return [tokenizer.decode([i]) for i in ids]


def _meta() -> dict[str, Any]:
    _, model = load()
    cfg = model.config
    return {
        "model": MODEL_NAME,
        "n_layers": cfg.n_layer,
        "n_heads": cfg.n_head,
        "d_model": cfg.n_embd,
        "d_head": cfg.n_embd // cfg.n_head,
    }


def _round(x: torch.Tensor | float) -> float:
    return round(float(x), ROUND)


@torch.no_grad()
def _run(ids: torch.Tensor) -> Any:
    _, model = load()
    with _model_lock:
        return model(ids.unsqueeze(0), output_attentions=True)


@torch.no_grad()
def _hooked_forward(
    layer: int, ids: torch.Tensor, output_attentions: bool = False
) -> tuple[Any, torch.Tensor]:
    """Forward `ids` with a c_attn capture hook on `layer`, returning (out, qkv_tensor).

    The whole register → forward → read happens under _model_lock as one critical section, so a
    concurrent request's forward can't fire our hook (the hook is on a shared module). The
    captured fused-QKV tensor is read inside the lock for the same reason, then returned.
    """
    _, model = load()
    captured: dict[str, torch.Tensor] = {}

    def capture(_module: Any, _inp: Any, out: torch.Tensor) -> None:
        captured["qkv"] = out.detach()

    block = model.transformer.h[layer]
    with _model_lock:
        handle = block.attn.c_attn.register_forward_hook(capture)
        try:
            out = model(ids.unsqueeze(0), output_attentions=output_attentions)
        finally:
            handle.remove()
        return out, captured["qkv"]


def base_bundle(text: str) -> dict[str, Any]:
    """Tokens + meta + next-token distribution. Small; the Go BFF caches this by text."""
    ids, truncated = _encode(text)
    out = _run(ids)

    logits = out.logits[0, -1]
    probs = torch.softmax(logits, dim=-1)
    top_p, top_idx = probs.topk(TOP_K)
    next_topk = [
        {"tok": _decode_each([j])[0], "p": round(float(v), ROUND)}
        for v, j in zip(top_p.tolist(), top_idx.tolist(), strict=True)
    ]

    return {
        "tokens": _decode_each(ids.tolist()),
        "token_ids": ids.tolist(),
        "meta": _meta(),
        "next_topk": next_topk,
        "truncated": truncated,
    }


def attention(text: str, layer: int) -> dict[str, Any]:
    """One layer's per-head attention: attn[head][query][key]. No averaging across heads."""
    ids, truncated = _encode(text)
    out = _run(ids)

    n_layers = len(out.attentions)
    layer = max(0, min(layer, n_layers - 1))

    # out.attentions[layer]: [batch, head, query, key] -> drop batch
    head_qk = out.attentions[layer][0]
    attn = [[[round(float(x), ROUND) for x in row] for row in head] for head in head_qk.tolist()]

    return {
        "layer": layer,
        "n_layers": n_layers,
        "n_heads": head_qk.shape[0],
        "tokens": _decode_each(ids.tolist()),
        "attn": attn,
        "truncated": truncated,
    }


def _projection_summary(
    name: str, label: str, weight: torch.Tensor, bias: torch.Tensor
) -> dict[str, Any]:
    """Return a compact signed heatmap for one head's projection slice."""
    in_dim, out_dim = weight.shape
    raw_cells: list[float] = []
    for r in range(PROJ_ROWS):
        r0 = math.floor(r * in_dim / PROJ_ROWS)
        r1 = math.floor((r + 1) * in_dim / PROJ_ROWS)
        for c in range(PROJ_COLS):
            c0 = math.floor(c * out_dim / PROJ_COLS)
            c1 = math.floor((c + 1) * out_dim / PROJ_COLS)
            raw_cells.append(float(weight[r0:r1, c0:c1].mean()))

    scale = max((abs(v) for v in raw_cells), default=1.0)
    if scale == 0:
        scale = 1.0

    return {
        "name": name,
        "label": label,
        "in_dim": in_dim,
        "out_dim": out_dim,
        "rows": PROJ_ROWS,
        "cols": PROJ_COLS,
        "cells": [round(v / scale, ROUND) for v in raw_cells],
        "mean_abs": _round(weight.abs().mean()),
        "max_abs": _round(weight.abs().max()),
        "bias_mean": _round(bias.mean()),
    }


@torch.no_grad()
def qkv(text: str, layer: int, head: int, query: int) -> dict[str, Any]:
    """Q/K/V mechanics for one selected layer/head/query token.

    GPT-2 stores W_Q, W_K, and W_V fused in one c_attn projection. This endpoint
    splits that projection, returns a small signed projection-matrix summary for
    the selected head, and computes the score row that forms attention for one
    query token.
    """
    ids, truncated = _encode(text)
    _, model = load()
    cfg = model.config
    n_layers = cfg.n_layer
    n_heads = cfg.n_head
    d_model = cfg.n_embd
    d_head = d_model // n_heads
    layer = max(0, min(layer, n_layers - 1))
    head = max(0, min(head, n_heads - 1))

    _out, qkv_cap = _hooked_forward(layer, ids)
    qkv_out = qkv_cap[0]
    n = qkv_out.shape[0]
    if query < 0:
        query = n - 1
    else:
        query = max(0, min(query, n - 1))
    q_raw, k_raw, v_raw = qkv_out.split(d_model, dim=-1)
    q = q_raw.reshape(n, n_heads, d_head)[:, head, :]
    k = k_raw.reshape(n, n_heads, d_head)[:, head, :]
    v = v_raw.reshape(n, n_heads, d_head)[:, head, :]

    q_vec = q[query]
    key_vecs = k[: query + 1]
    value_vecs = v[: query + 1]
    dots = (key_vecs * q_vec).sum(dim=-1)
    scale = math.sqrt(d_head)
    scaled = dots / scale
    if getattr(cfg, "scale_attn_by_inverse_layer_idx", False):
        scaled = scaled / float(layer + 1)
    weights = torch.softmax(scaled, dim=-1)
    weighted_values = weights.unsqueeze(-1) * value_vecs
    output_vec = weighted_values.sum(dim=0)

    tokens = _decode_each(ids.tolist())
    rows = [
        {
            "key": i,
            "tok": tokens[i],
            "dot": _round(dots[i]),
            "scaled": _round(scaled[i]),
            "weight": _round(weights[i]),
            "v_norm": _round(value_vecs[i].norm()),
            "contrib_norm": _round(weighted_values[i].norm()),
        }
        for i in range(query + 1)
    ]

    c_attn = model.transformer.h[layer].attn.c_attn
    wq, wk, wv = c_attn.weight.detach().split(d_model, dim=1)
    bq, bk, bv = c_attn.bias.detach().split(d_model)
    h0, h1 = head * d_head, (head + 1) * d_head
    projections = [
        _projection_summary("q", "W_Q", wq[:, h0:h1], bq[h0:h1]),
        _projection_summary("k", "W_K", wk[:, h0:h1], bk[h0:h1]),
        _projection_summary("v", "W_V", wv[:, h0:h1], bv[h0:h1]),
    ]

    return {
        "layer": layer,
        "head": head,
        "query": query,
        "query_tok": tokens[query],
        "n_layers": n_layers,
        "n_heads": n_heads,
        "d_model": d_model,
        "d_head": d_head,
        "scale": _round(scale),
        "tokens": tokens,
        "rows": rows,
        "projections": projections,
        "q_norm": _round(q_vec.norm()),
        "output_norm": _round(output_vec.norm()),
        "truncated": truncated,
    }


def _fixed_perp(u: torch.Tensor) -> torch.Tensor:
    """A deterministic unit vector orthogonal to u (for degenerate second axes).

    Pick the canonical axis least aligned with u, Gram-Schmidt it against u, normalize.
    """
    e = torch.zeros_like(u)
    e[int(u.abs().argmin())] = 1.0
    w = e - (e @ u) * u
    nrm = float(w.norm())
    if nrm < 1e-8:  # u was essentially axis-aligned; fall back to the next axis
        e.zero_()
        e[(int(u.abs().argmin()) + 1) % u.shape[0]] = 1.0
        w = e - (e @ u) * u
        nrm = float(w.norm())
    return w / nrm


def _orient_axis(axis: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Make SVD's arbitrary sign deterministic for stable rendering."""
    coords = rows @ axis
    if coords.numel() == 0:
        return axis
    i = int(coords.abs().argmax())
    if float(coords[i]) < 0:
        return -axis
    return axis


def _qk_pca_axes(rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, float | None, str | None]:
    """Top-2 PCA axes for a stable all-token Q/K map.

    The axes are learned from centered rows, but coordinates are raw dot products onto
    those axes so the zero vector still lands at the visible origin.
    """
    d = rows.shape[-1]
    u = torch.zeros(d, dtype=rows.dtype, device=rows.device)
    u[0] = 1.0
    v = _fixed_perp(u)
    if rows.shape[0] < 2:
        return u, v, None, "need at least two vectors for a 2D Q/K map"

    centered = rows - rows.mean(dim=0, keepdim=True)
    total_var = float((centered * centered).sum())
    if total_var < EMBED_DEGEN_TOL:
        return u, v, None, "all Q/K vectors overlap at this scale"

    try:
        _uu, s, vh = torch.linalg.svd(centered, full_matrices=False)
    except Exception:  # pragma: no cover - SVD non-convergence is vanishingly rare
        return u, v, None, "PCA did not converge for this Q/K map"

    if vh.shape[0] >= 1 and float(vh[0].norm()) > 1e-8:
        u = vh[0] / float(vh[0].norm())
    if vh.shape[0] >= 2 and float(s[1]) > 1e-8 and float(vh[1].norm()) > 1e-8:
        v = vh[1] - (vh[1] @ u) * u
        if float(v.norm()) > 1e-8:
            v = v / float(v.norm())
    else:
        v = _fixed_perp(u)

    u = _orient_axis(u, rows)
    v = _orient_axis(v, rows)
    denom = float((s * s).sum())
    captured = None
    if denom > 1e-30:
        top2 = float((s[: min(2, s.shape[0])] ** 2).sum())
        captured = round(min(1.0, top2 / denom), ROUND)
    return u, v, captured, None


@torch.no_grad()
def embed_projection(text: str, layer: int, head: int, query: int) -> dict[str, Any]:
    """Project every query/key into one stable 2D Q/K map.

    The projection basis is the top-2 PCA plane of all query and key vectors for the chosen
    text/layer/head. It does not depend on the selected query token. Selection only changes
    the query vector overlay, causal mask, and most-attended key highlight.
    """
    ids, truncated = _encode(text)
    _, model = load()
    cfg = model.config
    n_layers = cfg.n_layer
    n_heads = cfg.n_head
    d_model = cfg.n_embd
    d_head = d_model // n_heads
    layer = max(0, min(layer, n_layers - 1))
    head = max(0, min(head, n_heads - 1))

    _out, qkv_cap = _hooked_forward(layer, ids)
    qkv_out = qkv_cap[0]
    n = qkv_out.shape[0]
    if query < 0:
        query = n - 1
    else:
        query = max(0, min(query, n - 1))
    q_raw, k_raw, _v_raw = qkv_out.split(d_model, dim=-1)
    q = q_raw.reshape(n, n_heads, d_head)[:, head, :]
    k = k_raw.reshape(n, n_heads, d_head)[:, head, :]

    q_vec = q[query]  # (d_head,)

    # Raw score row + softmax weights — reuse the exact qkv() arithmetic so the plotted
    # selected answer reconciles with the Q/K/V table's "dot" column to the rounded digit.
    causal_keys = k[: query + 1]
    dots = (causal_keys * q_vec).sum(dim=-1)
    scale = math.sqrt(d_head)
    scaled = dots / scale
    if getattr(cfg, "scale_attn_by_inverse_layer_idx", False):
        scaled = scaled / float(layer + 1)
    weights = torch.softmax(scaled, dim=-1)
    q_norm = float(q_vec.norm())

    # One shared plane for all Q and K vectors. Centering happens only to learn the plane;
    # raw vector coordinates still place the true zero vector at (0, 0).
    u, v, variance_captured, degenerate_reason = _qk_pca_axes(torch.cat([q, k], dim=0))
    degenerate = variance_captured is None
    qxs, qys = q @ u, q @ v
    kxs, kys = k @ u, k @ v

    # Keep per-key selected-query scores on the all-token points. Future keys stay visible
    # but masked out of the row softmax.
    dot_by_key = torch.zeros(n, dtype=q.dtype, device=q.device)
    scaled_by_key = torch.zeros(n, dtype=q.dtype, device=q.device)
    weight_by_key = torch.zeros(n, dtype=q.dtype, device=q.device)
    dot_by_key[: query + 1] = dots
    scaled_by_key[: query + 1] = scaled
    weight_by_key[: query + 1] = weights

    # The centroid is no longer a visual element, but keeping it in the payload helps older
    # clients tolerate the shape change.
    kbar = (weights.unsqueeze(-1) * causal_keys).sum(dim=0)

    tokens = _decode_each(ids.tolist())
    points = [
        {
            "key": j,
            "tok": tokens[j],
            "x": _round(kxs[j]),
            "y": _round(kys[j]),
            "dot": _round(dot_by_key[j]),
            "scaled": _round(scaled_by_key[j]),
            "weight": _round(weight_by_key[j]),
            "masked": j > query,
        }
        for j in range(n)
    ]
    queries = [
        {
            "query": i,
            "tok": tokens[i],
            "x": _round(qxs[i]),
            "y": _round(qys[i]),
        }
        for i in range(n)
    ]
    amax = int(weights.argmax())

    return {
        "layer": layer,
        "head": head,
        "query": query,
        "query_tok": tokens[query],
        "tokens": tokens,
        "d_head": d_head,
        "scale": _round(scale),
        "n_layers": n_layers,
        "n_heads": n_heads,
        "q_norm": _round(q_norm),
        "query_point": {"x": _round(qxs[query]), "y": _round(qys[query])},
        "centroid": {"x": _round(kbar @ u), "y": _round(kbar @ v)},
        "points": points,
        "queries": queries,
        "argmax_key": {"key": amax, "tok": tokens[amax], "weight": _round(weights[amax])},
        "variance_captured": variance_captured,
        "x_axis_share": None,
        "degenerate": degenerate,
        "degenerate_reason": degenerate_reason,
        "truncated": truncated,
    }


def _bin_vec(vec: torch.Tensor, n_bins: int) -> list[float]:
    """Mean-pool a vector into n_bins contiguous bins (a compact, signed fingerprint)."""
    d = vec.shape[0]
    out: list[float] = []
    for c in range(n_bins):
        c0 = (c * d) // n_bins
        c1 = ((c + 1) * d) // n_bins
        out.append(float(vec[c0:c1].mean()))
    return out


def _cache_strips(mat: torch.Tensor) -> tuple[list[list[float]], list[float]]:
    """Per-row signed KV_STRIP-cell fingerprints + L2 norms for a (n, d_head) cache matrix.

    Cells are normalized by one shared max-abs across the whole matrix, so a high-magnitude
    key's strip reads brighter than a faint one (row-to-row magnitude stays comparable).
    """
    binned = [_bin_vec(mat[j], KV_STRIP) for j in range(mat.shape[0])]
    scale = max((abs(x) for row in binned for x in row), default=1.0) or 1.0
    cells = [[round(x / scale, ROUND) for x in row] for row in binned]
    norms = [_round(mat[j].norm()) for j in range(mat.shape[0])]
    return cells, norms


@torch.no_grad()
def _greedy_ids(ids: torch.Tensor, n_new: int) -> tuple[torch.Tensor, bool]:
    """Greedily decode up to n_new tokens, returning (full_ids, stopped_on_eos).

    Decodes with PLAIN argmax over raw logits — the exact rule generate() uses per frame —
    rather than model.generate(). model.generate applies the model's generation_config logits
    processors (repetition_penalty, no_repeat_ngram_size, min_length) even under do_sample=False,
    which would let the decoded sequence diverge from the per-frame argmax for any non-trivial
    MODEL_NAME and silently break the "predicted token == next cached token" claim. Decoding here
    with the same argmax makes that equivalence hold by construction for any model. Stops early
    (stopped_on_eos=True) if the argmax is the EOS token. Cached by (ids, n_new); layer/head-
    independent, so one decode serves every slice of a prompt.
    """
    _, model = load()
    if n_new <= 0:
        return ids, False
    key = (tuple(int(x) for x in ids.tolist()), n_new)
    if key not in _gen_cache:
        eos = model.config.eos_token_id
        cur = ids
        stopped = False
        # One lock for the whole decode: these hookless forwards must not overlap another
        # request's hooked window on a shared c_attn module.
        with _model_lock:
            for _ in range(n_new):
                nxt = int(model(cur.unsqueeze(0)).logits[0, -1].argmax())
                if nxt == eos:
                    stopped = True
                    break
                cur = torch.cat([cur, torch.tensor([nxt], dtype=ids.dtype)])
        _gen_cache[key] = (cur.tolist(), stopped)
    seq, stopped = _gen_cache[key]
    return torch.tensor(seq, dtype=ids.dtype), stopped


@torch.no_grad()
def generate(text: str, layer: int, head: int, steps: int | None = None) -> dict[str, Any]:
    """Autoregressive KV-cache view: greedily decode, then expose the growing cache.

    The teaching claim is that K and V for a token are computed ONCE and reused at every
    later step. We honor that literally: decode greedily, then run a SINGLE forward over the
    full sequence. In a causal model position j's hidden state (hence K_j, V_j) depends only
    on tokens 0..j, so this one pass yields exactly the K/V each step would have cached and,
    at each position q, exactly the attention row + next-token logits that step would produce.

    Returns the cache (per-token K/V fingerprints, computed once) plus one frame per decoding
    step: the new query's attention over the cache so far and the token it predicts.
    """
    ids, truncated = _encode(text)
    _, model = load()
    cfg = model.config
    n_layers = cfg.n_layer
    n_heads = cfg.n_head
    d_model = cfg.n_embd
    d_head = d_model // n_heads
    layer = max(0, min(layer, n_layers - 1))
    head = max(0, min(head, n_heads - 1))

    p = int(ids.shape[0])
    if p == 0:
        # Empty input (GPT-2 prepends no BOS): no query position exists, so there is nothing to
        # decode or attend over. Return a well-formed empty view instead of indexing into nothing.
        return {
            "layer": layer,
            "head": head,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "d_head": d_head,
            "scale": _round(math.sqrt(d_head)),
            "prompt_len": 0,
            "n_generated": 0,
            "n_tokens": 0,
            "tokens": [],
            "token_ids": [],
            "cache": [],
            "frames": [],
            "truncated": truncated,
            "capped": False,
            "stopped_on_eos": False,
        }

    want = GEN_STEPS if steps is None else max(0, steps)
    n_new = max(0, min(want, MAX_TOKENS - p))  # never exceed the token cap
    capped = want > n_new

    full, stopped_on_eos = _greedy_ids(ids, n_new)
    full = full[:MAX_TOKENS]
    n = int(full.shape[0])

    out, qkv_out = _hooked_forward(layer, full, output_attentions=True)
    qkv_out = qkv_out[0]
    _q_raw, k_raw, v_raw = qkv_out.split(d_model, dim=-1)
    k = k_raw.reshape(n, n_heads, d_head)[:, head, :]
    v = v_raw.reshape(n, n_heads, d_head)[:, head, :]

    attn = out.attentions[layer][0][head]  # (n, n) causal: row q nonzero only for keys 0..q
    logits = out.logits[0]
    eos = model.config.eos_token_id
    tokens = _decode_each(full.tolist())

    k_cells, k_norms = _cache_strips(k)
    v_cells, v_norms = _cache_strips(v)
    cache = [
        {
            "key": j,
            "tok": tokens[j],
            "generated": j >= p,
            "k_cells": k_cells[j],
            "v_cells": v_cells[j],
            "k_norm": k_norms[j],
            "v_norm": v_norms[j],
        }
        for j in range(n)
    ]

    # One frame per query position p-1 .. n-1: the prompt's last token predicts the first
    # generated token (frame 0), each generated token predicts the next (frames 1..), and the
    # final frame predicts the next (still-unknown) token.
    frames = []
    for q in range(p - 1, n):
        row = attn[q][: q + 1]  # this query's attention over the cache so far (keys 0..q)
        amax = int(row.argmax())
        probs = torch.softmax(logits[q], dim=-1)
        top = int(probs.argmax())
        frames.append(
            {
                "step": q - (p - 1),
                "pos": q,
                "query_tok": tokens[q],
                "appended": q >= p,  # this step appended a freshly-generated K/V row
                "weights": [round(float(x), ROUND) for x in row],
                "argmax_key": amax,
                "pred_tok": _decode_each([top])[0],
                "pred_p": round(float(probs[top]), ROUND),
                "pred_is_eot": top == eos,
            }
        )

    return {
        "layer": layer,
        "head": head,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "d_head": d_head,
        "scale": _round(math.sqrt(d_head)),
        "prompt_len": p,
        "n_generated": n - p,
        "n_tokens": n,
        "tokens": tokens,
        "token_ids": full.tolist(),
        "cache": cache,
        "frames": frames,
        "truncated": truncated,
        "capped": capped,
        "stopped_on_eos": stopped_on_eos,
    }


@torch.no_grad()
def logit_lens(text: str, query: int) -> dict[str, Any]:
    """Logit-lens trajectory: read the residual stream after every decoder block at one position.

    The teaching claim is that a prediction does not appear at the end — it forms gradually with
    depth. We make that visible. After each block the residual stream is projected through the SAME
    final LayerNorm + unembedding the model uses for its real output (GPT-2 ties the unembedding to
    the token embedding — see test_lm_head_is_tied_for_predictions), giving the distribution the
    model *would* emit if it stopped there. For one query position we return, per stage (the
    embedding, then each block's output): the lens's own top-1 token (the evolving guess) and the
    probability + vocabulary rank the model's *eventual* top-1 token already holds (how the answer
    locks in).

    Layer/head-independent — this is the whole residual stream, not one head — so the Go BFF caches
    it by (text, query) and stepping layer/head never re-runs it.
    """
    ids, truncated = _encode(text)
    _, model = load()
    n_layers = model.config.n_layer

    n = int(ids.shape[0])
    if n == 0:
        # GPT-2 prepends no BOS, so "" encodes to zero tokens: no query position exists. Return a
        # well-formed empty view instead of indexing into nothing (mirrors generate()).
        return {
            "query": -1,
            "query_tok": "",
            "tokens": [],
            "n_layers": n_layers,
            "final_tok": "",
            "final_id": -1,
            "final_p": 0.0,
            "layers": [],
            "truncated": truncated,
        }

    if query < 0:
        query = n - 1
    else:
        query = max(0, min(query, n - 1))

    with _model_lock:
        out = model(ids.unsqueeze(0), output_hidden_states=True)

    # hidden_states: (n_layers + 1) tensors of shape [1, n, d_model]. Index 0 is the token +
    # positional embedding; index i (1..n_layers) is the output of block i-1. The model passes ONLY
    # the last one through ln_f before unembedding, so it arrives already normed — verified:
    # lm_head(hidden_states[-1]) reproduces out.logits, while re-norming it double-applies ln_f and
    # diverges by ~100 in logit space. So apply ln_f to every earlier stage and leave the last as
    # is; the result is the uniform sequence ln_f(embeddings), ln_f(block0_out), …, ln_f(last_out).
    hs = out.hidden_states
    stream = torch.stack([h[0, query] for h in hs])  # (n_layers+1, d_model)
    normed = torch.cat([model.transformer.ln_f(stream[:-1]), stream[-1:]], dim=0)
    stage_logits = model.lm_head(normed)  # (n_layers + 1, vocab)

    # The "eventual" answer is the output stage's own top-1, so it reconciles with /forward's
    # next-token top-1 and the last row is locked-in (rank 1) by construction — no cross-tensor
    # float tie can flip it.
    final_id = int(stage_logits[-1].argmax())
    final_tok = _decode_each([final_id])[0]

    layers: list[dict[str, Any]] = []
    for s in range(stage_logits.shape[0]):
        row = stage_logits[s]
        probs = torch.softmax(row, dim=-1)
        pred_id = int(row.argmax())
        # Rank of the eventual answer at this stage (1 = top): how many tokens still beat it, + 1.
        final_rank = int((row > row[final_id]).sum()) + 1
        is_embed = s == 0
        layers.append(
            {
                "block": -1 if is_embed else s - 1,
                "label": "emb" if is_embed else str(s - 1),
                "is_embed": is_embed,
                "pred_tok": _decode_each([pred_id])[0],
                "pred_id": pred_id,
                "pred_p": _round(probs[pred_id]),
                "final_p": _round(probs[final_id]),
                "final_rank": final_rank,
                "is_final": pred_id == final_id,
            }
        )

    tokens = _decode_each(ids.tolist())
    return {
        "query": query,
        "query_tok": tokens[query],
        "tokens": tokens,
        "n_layers": n_layers,
        "final_tok": final_tok,
        "final_id": final_id,
        "final_p": layers[-1]["pred_p"],  # output stage: pred == final, so this is its locked-in p
        "layers": layers,
        "truncated": truncated,
    }
