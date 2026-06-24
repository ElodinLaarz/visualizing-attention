# server — Go BFF

chi + htmx + (Alpine, client-side). Serves the UI, caches forward passes, renders fragments from
view-models fetched from the Python inference service. No ML here.

## Run

```powershell
go mod tidy        # first time: resolves chi, writes go.sum
go run .           # http://localhost:8080
```

Requires the inference service on `INFER_URL` (default `http://localhost:8000`).

## Config

`PORT` (default `8080`), `INFER_URL` (default `http://localhost:8000`).

## Layout

```
main.go              chi router + htmx routes
internal/infer/      typed client for the Python service + in-memory cache
internal/render/     html/template wrapper (page + fragments)
web/templates/       index.html (page), fragments.html ({{define "result"}})
web/static/          app.css  (htmx + Alpine loaded via CDN in index.html)
```

## Notes

- Templates are loaded from `web/templates` relative to the working dir — run from `server/`.
- `templ` is a planned upgrade (Phase 1); stdlib `html/template` keeps the first build tool-free.
