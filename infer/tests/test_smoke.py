"""Integration smoke tests. These download gpt2 on first run (~500 MB) and run a real forward pass.

Run with: pytest -q   (from the infer/ directory)
"""

import pytest
import torch

import introspect


def test_base_bundle_shape() -> None:
    bundle = introspect.base_bundle("Hello world")
    assert len(bundle["tokens"]) == len(bundle["token_ids"]) > 0
    assert bundle["meta"]["n_layers"] == 12
    assert bundle["meta"]["n_heads"] == 12
    assert len(bundle["next_topk"]) == introspect.TOP_K
    assert all(0.0 <= c["p"] <= 1.0 for c in bundle["next_topk"])
    assert bundle["next_topk"][0]["p"] > 0.01


def test_lm_head_is_tied_for_predictions() -> None:
    _, model = introspect.load()
    assert model.config.tie_word_embeddings is True
    assert model.lm_head.weight.data_ptr() == model.transformer.wte.weight.data_ptr()


def test_attention_is_per_head_and_square() -> None:
    result = introspect.attention("Hello world how are you", 0)
    n = len(result["tokens"])
    assert result["n_heads"] == 12
    assert len(result["attn"]) == 12  # heads NOT averaged
    assert len(result["attn"][0]) == n  # query rows
    assert len(result["attn"][0][0]) == n  # key columns


def test_qkv_mechanics_shape() -> None:
    result = introspect.qkv("Hello world how are you", 0, 1, 2)
    default_query = introspect.qkv("Hello world how are you", 0, 1, -1)
    assert result["layer"] == 0
    assert result["head"] == 1
    assert result["query"] == 2
    assert default_query["query"] == len(default_query["tokens"]) - 1
    assert len(result["rows"]) == 3  # causal keys: 0..query
    assert len(result["projections"]) == 3
    assert {p["label"] for p in result["projections"]} == {"W_Q", "W_K", "W_V"}
    assert all(len(p["cells"]) == p["rows"] * p["cols"] for p in result["projections"])
    assert sum(r["weight"] for r in result["rows"]) == pytest.approx(1.0, abs=1e-3)


def test_embed_projection_shape_and_identity() -> None:
    text = "The cat sat on the mat"
    r = introspect.embed_projection(text, 0, 1, 2)
    n = len(r["tokens"])
    assert r["query"] == 2
    # every key stays on the stable map; future keys are present but masked.
    assert len(r["points"]) == n
    assert len(r["queries"]) == n
    assert all(p["masked"] == (p["key"] > r["query"]) for p in r["points"])
    assert any(p["masked"] for p in r["points"])
    assert r["query_point"] == {
        "x": r["queries"][r["query"]]["x"],
        "y": r["queries"][r["query"]]["y"],
    }
    qn = r["q_norm"]
    assert qn > 0
    causal = [p for p in r["points"] if not p["masked"]]
    future = [p for p in r["points"] if p["masked"]]
    # softmax weights form a distribution over causal keys only; argmax matches.
    assert sum(p["weight"] for p in causal) == pytest.approx(1.0, abs=1e-3)
    assert all(p["weight"] == 0 for p in future)
    assert r["argmax_key"]["key"] == max(causal, key=lambda p: p["weight"])["key"]
    # plane variance fraction is a valid probability.
    assert 0.0 <= r["variance_captured"] <= 1.0
    assert r["x_axis_share"] is None
    assert r["degenerate"] is False


def test_embed_projection_default_query_is_last() -> None:
    r = introspect.embed_projection("Hello world", 0, 0, -1)
    assert r["query"] == len(r["tokens"]) - 1
    assert len(r["points"]) == len(r["tokens"])
    assert not any(p["masked"] for p in r["points"])


def test_generate_kv_cache_shape() -> None:
    r = introspect.generate("The cat sat on the", layer=5, head=4, steps=6)
    p = r["prompt_len"]
    n = r["n_tokens"]
    assert r["n_generated"] == n - p
    assert len(r["tokens"]) == len(r["token_ids"]) == n
    # cache: one row per token, each with KV_STRIP-cell fingerprints
    assert len(r["cache"]) == n
    assert all(len(c["k_cells"]) == introspect.KV_STRIP for c in r["cache"])
    assert all(len(c["v_cells"]) == introspect.KV_STRIP for c in r["cache"])
    # prompt rows aren't "generated"; tail rows are
    assert r["cache"][0]["generated"] is False
    assert r["cache"][-1]["generated"] is True
    # one frame per query position p-1 .. n-1
    assert len(r["frames"]) == n - p + 1
    for i, f in enumerate(r["frames"]):
        assert f["pos"] == p - 1 + i
        assert f["step"] == i
        assert len(f["weights"]) == f["pos"] + 1  # causal: keys 0..pos
        assert sum(f["weights"]) == pytest.approx(1.0, abs=1e-3)
        assert 0 <= f["argmax_key"] <= f["pos"]
    assert "stopped_on_eos" in r
    # the load-bearing claim: the single full-sequence forward reproduces step-by-step
    # greedy decoding — each frame's predicted token IS the next cached token. This now holds by
    # construction (decode uses the same plain argmax as the per-frame prediction).
    for i, f in enumerate(r["frames"][:-1]):
        assert f["pred_tok"] == r["tokens"][p + i]


def test_generate_empty_prompt_is_well_formed() -> None:
    # GPT-2 prepends no BOS, so "" encodes to zero tokens: no query position exists. The view must
    # come back empty rather than indexing into nothing (range(-1, n) / argmax over an empty row).
    r = introspect.generate("", layer=0, head=0, steps=4)
    assert r["prompt_len"] == 0
    assert r["n_tokens"] == 0
    assert r["n_generated"] == 0
    assert r["frames"] == []
    assert r["cache"] == []


def test_generate_respects_token_cap() -> None:
    # a prompt that fills the cap leaves no room to decode -> one frame, no new rows.
    long_prompt = "word " * 60
    r = introspect.generate(long_prompt, layer=0, head=0, steps=8)
    assert r["n_tokens"] <= introspect.MAX_TOKENS
    assert r["n_generated"] == 0
    assert r["capped"] is True
    assert len(r["frames"]) == 1


def test_logit_lens_shape_and_reconciles() -> None:
    text = "Hello world how are you"
    r = introspect.logit_lens(text, -1)
    n_layers = r["n_layers"]
    layers = r["layers"]
    # one stage per (embedding + each block)
    assert len(layers) == n_layers + 1
    # default query is the last position
    assert r["query"] == len(r["tokens"]) - 1
    # stage 0 is the embedding baseline; the rest are blocks 0..n_layers-1 in order
    assert layers[0]["is_embed"] is True
    assert layers[0]["label"] == "emb"
    assert layers[0]["block"] == -1
    for i, lyr in enumerate(layers[1:]):
        assert lyr["is_embed"] is False
        assert lyr["block"] == i
        assert lyr["label"] == str(i)
    # every stage's probabilities and rank are well-formed
    for lyr in layers:
        assert 0.0 <= lyr["pred_p"] <= 1.0
        assert 0.0 <= lyr["final_p"] <= 1.0
        assert lyr["final_rank"] >= 1
    # the output stage IS the eventual answer: locked in, rank 1, and its own top-1
    out_stage = layers[-1]
    assert out_stage["is_final"] is True
    assert out_stage["final_rank"] == 1
    assert out_stage["pred_id"] == r["final_id"]
    assert out_stage["pred_tok"] == r["final_tok"]
    # the lens at the output stage reconciles with /forward's next-token top-1
    bundle = introspect.base_bundle(text)
    assert r["final_tok"] == bundle["next_topk"][0]["tok"]
    assert r["final_p"] == pytest.approx(bundle["next_topk"][0]["p"], abs=1e-3)


def test_logit_lens_reads_the_selected_position() -> None:
    # Not enough to echo `query` back — the lens must actually read THAT residual-stream position.
    text = "The cat sat on the"
    r2 = introspect.logit_lens(text, 2)
    assert r2["query"] == 2
    assert r2["query_tok"] == r2["tokens"][2]  # the read position, not just the echoed int
    last = introspect.logit_lens(text, -1)
    assert last["query"] == len(last["tokens"]) - 1
    # a different position is a genuinely different read (would fail if `query` were ignored)
    assert r2["query_tok"] != last["query_tok"]
    # out-of-range clamps into the valid range rather than indexing past the end
    assert introspect.logit_lens(text, 999)["query"] == len(last["tokens"]) - 1


def test_logit_lens_applies_ln_f_to_every_stage() -> None:
    # The load-bearing claim: each stage is the residual stream read through the SAME ln_f the model
    # uses — including the EARLIER stages, not only the (already-normed) output. Reconstruct each
    # stage's logits the way logit_lens must and assert the reported top-1 matches.
    text = "The capital of France is"
    r = introspect.logit_lens(text, -1)
    _, model = introspect.load()
    ids, _ = introspect._encode(text)
    pos = r["query"]
    with torch.no_grad():
        out = model(ids.unsqueeze(0), output_hidden_states=True)
    hs = out.hidden_states
    ln_f = model.transformer.ln_f
    lm_head = model.lm_head
    last = len(hs) - 1
    for s, lyr in enumerate(r["layers"]):
        vec = hs[s][0, pos]
        normed = vec if s == last else ln_f(vec)  # model already normed the last stage
        assert lyr["pred_id"] == int(lm_head(normed).argmax()), f"stage {s} not ln_f-projected"
    # ln_f must actually change the answer: the RAW (un-normed) embedding argmax differs from the
    # lens's normed embedding prediction — so dropping ln_f on non-last stages would fail the loop.
    assert int(lm_head(hs[0][0, pos]).argmax()) != r["layers"][0]["pred_id"]


def test_logit_lens_empty_prompt_is_well_formed() -> None:
    # GPT-2 prepends no BOS, so "" encodes to zero tokens: no position to lens. Return empty.
    r = introspect.logit_lens("", -1)
    assert r["layers"] == []
    assert r["tokens"] == []
    assert r["query"] == -1
    assert r["final_id"] == -1
    assert r["n_layers"] == 12


def test_truncation_flag() -> None:
    long_text = "word " * 200
    bundle = introspect.base_bundle(long_text)
    assert bundle["truncated"] is True
    assert len(bundle["tokens"]) == introspect.MAX_TOKENS
