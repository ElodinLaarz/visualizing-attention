"""FastAPI inference service. Stateless over HTTP; the Go BFF caches results.

Endpoints return reduced view-models (see introspect.py). The browser never talks to this directly.
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

import introspect

app = FastAPI(title="attn-viz inference", version="0.1.0")


class TextIn(BaseModel):
    text: str


class AttnIn(BaseModel):
    text: str
    layer: int = 0


class QKVIn(BaseModel):
    text: str
    layer: int = 0
    head: int = 0
    query: int = -1


class EmbedIn(BaseModel):
    text: str
    layer: int = 0
    head: int = 0
    query: int = -1


class GenerateIn(BaseModel):
    text: str
    layer: int = 0
    head: int = 0
    steps: int | None = None


class LensIn(BaseModel):
    text: str
    query: int = -1


@app.get("/healthz")
def healthz() -> dict[str, object]:
    return {"ok": True, "model": introspect.MODEL_NAME, "max_tokens": introspect.MAX_TOKENS}


@app.post("/forward")
def forward(inp: TextIn) -> dict[str, object]:
    return introspect.base_bundle(inp.text)


@app.post("/attn")
def attn(inp: AttnIn) -> dict[str, object]:
    return introspect.attention(inp.text, inp.layer)


@app.post("/qkv")
def qkv(inp: QKVIn) -> dict[str, object]:
    return introspect.qkv(inp.text, inp.layer, inp.head, inp.query)


@app.post("/embed")
def embed(inp: EmbedIn) -> dict[str, object]:
    return introspect.embed_projection(inp.text, inp.layer, inp.head, inp.query)


@app.post("/generate")
def generate(inp: GenerateIn) -> dict[str, object]:
    return introspect.generate(inp.text, inp.layer, inp.head, inp.steps)


@app.post("/lens")
def lens(inp: LensIn) -> dict[str, object]:
    return introspect.logit_lens(inp.text, inp.query)
