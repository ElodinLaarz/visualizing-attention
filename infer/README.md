# infer — GPT-2 introspection service

FastAPI + torch + transformers. Owns the model; returns reduced view-models. The Go BFF is the only
caller (the browser never hits this directly).

## Run

Python **3.10–3.13** (torch has no 3.14 wheels yet).

```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app:app --reload --port 8000      # first run downloads gpt2 (~500 MB)
```

## Endpoints

| Method | Path        | Body                          | Returns |
| ------ | ----------- | ----------------------------- | ------- |
| GET    | `/healthz`  | —                             | `{ok, model, max_tokens}` |
| POST   | `/forward`  | `{text}`                      | tokens, meta, `next_topk` (top-20), `truncated` |
| POST   | `/attn`     | `{text, layer}`               | per-head `attn[head][q][k]` for one layer |
| POST   | `/qkv`      | `{text, layer, head, query}`  | Q·K score row + W_Q/W_K/W_V projection summaries for one query |
| POST   | `/embed`    | `{text, layer, head, query}`  | stable 2D PCA map of all Q/K vectors for the text/layer/head; selected query adds the query vector, causal mask, and top-key highlight |

Floats are rounded to 4 decimals. Input is capped at `MAX_TOKENS` (default 48) with a `truncated` flag.

## Config

`MODEL_NAME` (default `gpt2`), `MAX_TOKENS` (default `48`).

## Test / lint

```powershell
pip install -r requirements-dev.txt
pytest -q          # integration: downloads gpt2, runs real forward passes
ruff check .
mypy .
```
