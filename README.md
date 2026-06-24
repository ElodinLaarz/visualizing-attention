# attn-viz

Interactive visualization of the Transformer attention mechanism — built to actually
_understand_ the [Attention Is All You Need](https://arxiv.org/abs/1706.03762) paper, end to end.

GPT-2 is the model under the microscope. The app exposes the parts a typical attention demo
hides: **per-head** attention (not averaged), the **Q/K/V** mechanics behind each weight, the
**residual stream**, the **logit lens**, and the **KV cache** as it grows during decoding.

---

## TL;DR — where's the visualization?

Once both services are running, open the **Go BFF** in your browser:

> **http://localhost:8080**

That's the web page. The Go server prints the exact URL it bound to on startup:

```
attn-viz BFF listening on :8080 (inference at http://localhost:8000)
```

The port after the `:` is the one to open. It's **8080** unless you overrode `PORT` (see
[Configuration](#configuration)). You do **not** open the Python service (`:8000`) directly —
the browser only ever talks to the Go BFF.

---

## Architecture

Three tiers. The big tensors never leave Python.

```
Browser  ──①──▶  Go BFF  ──②──▶  Python inference
(htmx,   ◀──④──  (chi,    ◀──③──  (FastAPI, torch,
 Alpine,         caches +          transformers,
 SVG)            renders SVG)      GPT-2 introspection)
```

- **Python (`infer/`)** — owns the model. FastAPI on **port 8000**. Returns _reduced view-models_
  (top-k, per-layer slices), never raw vocab-size or full-tensor blobs.
- **Go (`server/`)** — backend-for-frontend on **port 8080**. Caches forward passes, renders
  HTML/SVG fragments, serves the htmx page. Does **no** ML. **This is the one you open in a browser.**
- **Browser** — htmx swaps fragments on selection (layer / head / token / step); Alpine handles
  micro-interactions (hover, playback). One compact slice over the wire at a time.

Why this shape: full attention for 48 tokens is ~75 MB (12×12×48×48). Keeping it server-side and
shipping rendered slices is the whole point — see [PLAN.md](PLAN.md) for the first-principles writeup.

---

## Prerequisites

- **Python 3.10–3.13** (torch has no 3.14 wheels yet)
- **Go 1.22+**
- ~500 MB free disk for the GPT-2 weights (downloaded on first run, then cached)
- Free TCP ports **8000** (inference) and **8080** (web) — or override them, see below

---

## Running the server

Two processes, two terminals. Start the Python inference service **first** (the Go BFF expects it
to answer), then the Go BFF.

### Terminal A — Python inference service

```powershell
cd infer
python -m venv .venv
.venv\Scripts\Activate.ps1          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload --port 8000   # first run downloads gpt2 (~500 MB)
```

When it's up you'll see uvicorn report `Uvicorn running on http://127.0.0.1:8000`. Sanity-check it:

```powershell
curl http://localhost:8000/healthz     # -> {"ok":true,"model":"gpt2","max_tokens":48}
```

### Terminal B — Go BFF (the web server)

```powershell
cd server
go mod tidy
go run .
```

Watch the log line — **it tells you the exact port the web page is on**:

```
attn-viz BFF listening on :8080 (inference at http://localhost:8000)
```

### Open the page

> **http://localhost:8080**

Type some text, hit analyze, and explore the layers / heads / Q·K·V panels.

### Makefile shortcuts

From the repo root (each in its own terminal):

```bash
make infer    # cd infer && uvicorn app:app --reload --port 8000
make server   # cd server && go run .
```

---

## Docker path (one command)

Heavier image, but no local Python/Go toolchain needed:

```bash
docker compose up --build
```

This brings up both services with the same fixed ports — inference on **8000**, web on **8080**.
The GPT-2 weights are cached in a named volume (`hf-cache`) so they download once and survive
container recreation. Open the same page:

> **http://localhost:8080**

---

## Configuration

Both services read environment variables; defaults match the [`.env.example`](.env.example) file.

| Variable     | Service | Default                 | Effect                                                        |
|--------------|---------|-------------------------|---------------------------------------------------------------|
| `PORT`       | Go BFF  | `8080`                  | Port the web page is served on. **This sets the URL you open.** |
| `INFER_URL`  | Go BFF  | `http://localhost:8000` | Where the BFF reaches the Python service.                     |
| `MODEL_NAME` | Python  | `gpt2`                  | HuggingFace model id to load.                                 |
| `MAX_TOKENS` | Python  | `48`                    | Cap on tokens per analysis (keeps tensors small).             |

### Changing the web port

The port in the URL is whatever `PORT` is set to — the startup log always prints the real one.
Example, serving the page on 9090 instead:

```powershell
# Terminal B
$env:PORT = "9090"
go run .
# -> attn-viz BFF listening on :9090 (inference at http://localhost:8000)
# open http://localhost:9090
```

If you move the Python service off 8000, set `INFER_URL` on the Go BFF to match, e.g.
`$env:INFER_URL = "http://localhost:8001"`.

---

## How to find the running port (quick reference)

1. **Read the Go log** — `attn-viz BFF listening on :<PORT>` is authoritative.
2. **Check `PORT`** — unset means `8080`.
3. **List the listener** if a terminal scrolled away:
   - Windows: `netstat -ano | findstr :8080`
   - macOS/Linux: `lsof -iTCP -sTCP:LISTEN -P | grep 8080`

The page lives on the **Go BFF** port (`8080`), never the Python port (`8000`).

---

## Troubleshooting

- **Page loads but analyze errors / 502-style messages** — the Go BFF can't reach Python. Confirm
  Terminal A is up (`curl http://localhost:8000/healthz`) and `INFER_URL` points at it.
- **`address already in use` on 8080 or 8000** — another process holds the port. Free it or set
  `PORT` / `--port` to a different value (and update `INFER_URL` to match if you moved 8000).
- **First analyze is slow** — first run downloads GPT-2 (~500 MB) and loads it into memory. Later
  requests are cached by the BFF.
- **Python won't install torch** — you're probably on 3.14; use a 3.10–3.13 interpreter for the venv.

---

## Layout

```
infer/    Python FastAPI inference service (the model lives here, port 8000)
server/   Go BFF — routes, cache, fragment rendering, serves the web page (port 8080)
PLAN.md   full implementation plan + stack rationale + phased roadmap
```

## Status

Per-head attention, the Q/K/V mechanics panel, and the architecture rail are in. Roadmap
(residual stream / logit lens, pipeline, KV-cache animation) lives in [PLAN.md](PLAN.md).

## License

MIT — see [LICENSE](LICENSE).
