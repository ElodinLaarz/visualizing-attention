package render

// View-model builder for the Phase 4 KV-cache panel. The inference service returns the cache
// (each token's K/V computed once) plus one frame per decoding step. This file passes the cache
// rows through for static rendering and serializes the per-step frames as a compact JSON blob
// the Alpine playback component reads — the cache strips are drawn once in HTML, and stepping
// only re-binds attention bars + reveals freshly-cached rows, so the DOM stays cheap.

import (
	"encoding/json"
	"html/template"
	"strings"

	"attnviz/internal/infer"
)

// vizTok makes whitespace control characters in a token visible: a newline/tab token would
// otherwise render as a blank line or collapse in HTML (and read as nothing in the prediction
// readout). Show the literal escape instead — e.g. a "\n" token prints as \n.
func vizTok(s string) string {
	s = strings.ReplaceAll(s, "\n", `\n`)
	s = strings.ReplaceAll(s, "\r", `\r`)
	s = strings.ReplaceAll(s, "\t", `\t`)
	return s
}

// GenRow is one cached token: its position, text, K/V fingerprints, and whether it was a
// generated (vs. prompt) token. The fingerprints are signed, normalized cells (reuse projFill).
type GenRow struct {
	Key       int
	Tok       string
	Generated bool
	KCells    []float64
	VCells    []float64
	KNorm     float64
	VNorm     float64
}

// GenView is the fully-prepared view-model for the "gen" fragment.
type GenView struct {
	Layer, Head               int
	NLayers, NHeads, MaxLayer int
	DHead                     int
	Scale                     float64
	PromptLen, NGenerated     int
	NTokens                   int
	StripCols                 int         // cells per K/V fingerprint strip
	DimsPerCell               int         // d_head dims mean-pooled into each strip cell
	Rows                      []GenRow    // every cached token, in order
	FramesJSON                template.JS // {promptLen, frames:[…]} for the Alpine player
	NFrames                   int         // number of decoding steps (frames)
	FirstPred                 string      // frame 0's predicted token (for the static, no-JS readout)
	Truncated                 bool
	Capped                    bool
	StoppedOnEot              bool // decoding ended early on ⟨eot⟩ (fewer rows than requested)
}

// BuildGenView turns the /generate result into the gen fragment's view-model.
func BuildGenView(g *infer.Generation) GenView {
	v := GenView{
		Layer: g.Layer, Head: g.Head,
		NLayers: g.NLayers, NHeads: g.NHeads, MaxLayer: g.NLayers - 1,
		DHead: g.DHead, Scale: g.Scale,
		PromptLen: g.PromptLen, NGenerated: g.NGenerated, NTokens: g.NTokens,
		NFrames:   len(g.Frames),
		Truncated: g.Truncated, Capped: g.Capped, StoppedOnEot: g.StoppedOnEot,
	}
	if len(g.Cache) > 0 {
		v.StripCols = len(g.Cache[0].KCells)
	}
	if v.StripCols > 0 {
		v.DimsPerCell = g.DHead / v.StripCols
	}

	v.Rows = make([]GenRow, len(g.Cache))
	for i, c := range g.Cache {
		v.Rows[i] = GenRow{
			Key: c.Key, Tok: vizTok(c.Tok), Generated: c.Generated,
			KCells: c.KCells, VCells: c.VCells, KNorm: c.KNorm, VNorm: c.VNorm,
		}
	}

	if len(g.Frames) > 0 {
		v.FirstPred = vizTok(g.Frames[0].PredTok)
	}

	// Compact payload for the Alpine player. Frames already carry snake_case json tags, so the
	// component reads f.pos / f.weights / f.argmax_key / f.pred_tok directly. Visualize the
	// token strings (query/prediction) so a newline token shows as \n in the readout.
	frames := make([]infer.GenFrame, len(g.Frames))
	for i, f := range g.Frames {
		f.QueryTok = vizTok(f.QueryTok)
		f.PredTok = vizTok(f.PredTok)
		frames[i] = f
	}
	payload := struct {
		PromptLen int              `json:"promptLen"`
		Frames    []infer.GenFrame `json:"frames"`
	}{PromptLen: g.PromptLen, Frames: frames}
	if b, err := json.Marshal(payload); err == nil {
		v.FramesJSON = template.JS(b)
	} else {
		v.FramesJSON = template.JS(`{"promptLen":0,"frames":[]}`)
	}

	return v
}
