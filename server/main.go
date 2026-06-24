// Command server is the attn-viz backend-for-frontend: it serves the htmx UI, caches forward
// passes, and renders HTML/SVG fragments from view-models fetched from the Python inference service.
// It does no ML itself.
package main

import (
	"log"
	"net/http"
	"os"
	"strconv"

	"github.com/go-chi/chi/v5"
	"github.com/go-chi/chi/v5/middleware"

	"attnviz/internal/infer"
	"attnviz/internal/render"
)

func env(key, def string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return def
}

func main() {
	inferURL := env("INFER_URL", "http://localhost:8000")
	port := env("PORT", "8080")

	client := infer.New(inferURL)
	views, err := render.New("web/templates")
	if err != nil {
		log.Fatalf("loading templates: %v", err)
	}

	r := chi.NewRouter()
	r.Use(middleware.Logger)
	r.Use(middleware.Recoverer)

	r.Get("/", func(w http.ResponseWriter, _ *http.Request) {
		views.Page(w, "index.html", nil)
	})
	r.Post("/analyze", analyze(client, views))
	r.Post("/attn", attnView(client, views))
	r.Post("/qkv", qkvView(client, views))
	r.Post("/embed", embedView(client, views))
	r.Post("/generate", genView(client, views))
	r.Post("/lens", lensView(client, views))
	r.Handle("/static/*", http.StripPrefix("/static/", noCache(http.FileServer(http.Dir("web/static")))))

	log.Printf("attn-viz BFF listening on :%s (inference at %s)", port, inferURL)
	log.Fatal(http.ListenAndServe(":"+port, r))
}

// analyze handles the htmx form post: fetch the base bundle, render the result fragment.
func analyze(client *infer.Client, views *render.Views) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		text := r.FormValue("text")
		if text == "" {
			views.Fragment(w, "result", map[string]any{"Error": "Enter some text."})
			return
		}
		bundle, err := client.Forward(text)
		if err != nil {
			views.Fragment(w, "result", map[string]any{"Error": err.Error()})
			return
		}
		views.Fragment(w, "result", map[string]any{"Bundle": bundle, "Text": text})
	}
}

// attnView handles the htmx attention requests (initial load, layer slider, head
// picker). It fetches the whole layer, then renders the panel for the selected head.
func attnView(client *infer.Client, views *render.Views) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		text := r.FormValue("text")
		if text == "" {
			views.Fragment(w, "attn", map[string]any{"Error": "No text to analyze."})
			return
		}
		layer := atoiOr(r.FormValue("layer"), 0)
		head := atoiOr(r.FormValue("head"), 0)
		query := atoiOr(r.FormValue("query"), -1)

		a, err := client.Attn(text, layer)
		if err != nil {
			views.Fragment(w, "attn", map[string]any{"Error": err.Error()})
			return
		}
		v := render.BuildAttnView(text, a.Tokens, a.Attn, a.Layer, head, a.NLayers, a.NHeads, a.Truncated, query)
		views.Fragment(w, "attn", map[string]any{"V": v})
	}
}

// qkvView handles the Phase 2 mechanics panel: projection slices plus the Q·K
// score row for one selected query token.
func qkvView(client *infer.Client, views *render.Views) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		text := r.FormValue("text")
		if text == "" {
			views.Fragment(w, "qkv", map[string]any{"Error": "No text to analyze."})
			return
		}
		layer := atoiOr(r.FormValue("layer"), 0)
		head := atoiOr(r.FormValue("head"), 0)
		query := atoiOr(r.FormValue("query"), -1)

		q, err := client.QKV(text, layer, head, query)
		if err != nil {
			views.Fragment(w, "qkv", map[string]any{"Error": err.Error()})
			return
		}
		views.Fragment(w, "qkv", map[string]any{"Q": q})
	}
}

// embedView handles the query-geometry panel: project all queries and keys into one
// stable 2D map, then render the selected query vector and causal answer highlight.
func embedView(client *infer.Client, views *render.Views) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		text := r.FormValue("text")
		if text == "" {
			views.Fragment(w, "embed", map[string]any{"Error": "No text to analyze."})
			return
		}
		layer := atoiOr(r.FormValue("layer"), 0)
		head := atoiOr(r.FormValue("head"), 0)
		query := atoiOr(r.FormValue("query"), -1)

		e, err := client.Embed(text, layer, head, query)
		if err != nil {
			views.Fragment(w, "embed", map[string]any{"Error": err.Error()})
			return
		}
		views.Fragment(w, "embed", map[string]any{"V": render.BuildEmbedView(e)})
	}
}

// genView handles the Phase 4 KV-cache panel: greedily decode, then render the cache (built
// once) plus the per-step frames the Alpine player animates. Layer/head select the slice.
func genView(client *infer.Client, views *render.Views) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		text := r.FormValue("text")
		if text == "" {
			views.Fragment(w, "gen", map[string]any{"Error": "No text to analyze."})
			return
		}
		layer := atoiOr(r.FormValue("layer"), 0)
		head := atoiOr(r.FormValue("head"), 0)

		g, err := client.Generate(text, layer, head)
		if err != nil {
			views.Fragment(w, "gen", map[string]any{"Error": err.Error()})
			return
		}
		views.Fragment(w, "gen", map[string]any{"V": render.BuildGenView(g)})
	}
}

// lensView handles the logit-lens panel: for the selected query token, render the prediction read
// off the residual stream after every decoder block. Layer/head-independent, so it takes only the
// query; the inference service caches it by (text, query) and stepping layer/head reuses it.
func lensView(client *infer.Client, views *render.Views) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		text := r.FormValue("text")
		if text == "" {
			views.Fragment(w, "lens", map[string]any{"Error": "No text to analyze."})
			return
		}
		query := atoiOr(r.FormValue("query"), -1)

		l, err := client.Lens(text, query)
		if err != nil {
			views.Fragment(w, "lens", map[string]any{"Error": err.Error()})
			return
		}
		views.Fragment(w, "lens", map[string]any{"V": render.BuildLensView(l)})
	}
}

// noCache stops browsers from serving stale CSS/JS during local development,
// where assets change far more often than a cache TTL would allow.
func noCache(h http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Cache-Control", "no-cache, no-store, must-revalidate")
		h.ServeHTTP(w, r)
	})
}

func atoiOr(s string, def int) int {
	if n, err := strconv.Atoi(s); err == nil {
		return n
	}
	return def
}
