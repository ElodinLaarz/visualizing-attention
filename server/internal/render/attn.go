package render

// View-model builders for the Phase 1 attention panel. All geometry (cell rects,
// arc paths, axis-label coordinates) is precomputed here so the templates stay dumb
// — they only range and emit. Per-head only: nothing is ever averaged across heads.

import (
	"fmt"
	"math"
)

// Heatmap / arc canvas geometry, in SVG user units.
const (
	mainDim  = 460.0 // main heatmap is mainDim x mainDim
	gridX    = 92.0  // left margin for query labels
	gridY    = 82.0  // top margin for (rotated) key labels
	predPad  = 40.0  // right margin for the ⟨?⟩ next-token marker
	thumbDim = 72.0  // per-head thumbnail is thumbDim x thumbDim
	arcW     = 680.0
	arcH     = 210.0

	thumbThresh = 0.04 // skip near-zero weights in thumbnails (DOM budget)
	arcThresh   = 0.03 // skip near-zero edges in the arc view (clutter)
	heatGamma   = 0.6  // <1 lifts small weights so faint attention is still visible
	arcGamma    = 0.85 // higher -> weak arcs fade faster (more contrast, less clutter)

	predTok = "⟨?⟩" // ⟨?⟩ — the next (unknown) token being predicted
)

// Cell is one heatmap square: query row Q attends to key col K with weight W.
// Q/K/QTok/KTok/W are emitted as data-* attributes for the hover tooltip.
type Cell struct {
	X, Y, S    float64
	Fill       string
	Q, K       int
	QTok, KTok string
	W          float64
	Pred       bool // on the last query row (the one that predicts the next token)
}

// Thumb is one head's mini heatmap in the head-grid picker.
type Thumb struct {
	Head  int
	Sel   bool
	Cells []Cell
}

// Arc is one attention edge (query -> key) in the arc view.
type Arc struct {
	Path       string
	Opacity    float64
	SW         float64 // stroke width, scaled by weight
	Q, K       int
	QTok, KTok string
	W          float64
	Pred       bool // edge out of the last query token (feeds the prediction)
}

// Lbl is a positioned axis/token label (or bare dot, when Tok is empty).
// I carries the token index for arc baseline labels/dots (hover-to-isolate).
type Lbl struct {
	X, Y float64
	Tok  string
	I    int
}

// Box is a positioned rectangle (used to outline the prediction row).
type Box struct {
	X, Y, W, H float64
}

// ArcHit is a transparent per-token hover zone over the arc baseline; hovering it
// isolates that token's edges and dims the rest.
type ArcHit struct {
	X, Y, W, H float64
	I          int
}

// AttnView is the full view-model for the "attn" fragment.
type AttnView struct {
	Text                      string
	Layer, Head               int
	Query                     int // selected query token (-1 = last); threaded so it survives layer/head swaps
	NLayers, NHeads, MaxLayer int
	Tokens                    []string

	Cells   []Cell   // main heatmap (selected head)
	Thumbs  []Thumb  // every head, mini
	Arcs    []Arc    // selected head
	KeyLbls []Lbl    // top axis (keys), rotated in template
	QryLbls []Lbl    // left axis (queries)
	ArcLbls []Lbl    // arc baseline token labels
	ArcDots []Lbl    // arc baseline points
	ArcHits []ArcHit // per-token hover zones (isolate a token's edges)

	// Next-token prediction markers: the last query row is the attention that
	// feeds the next-token (⟨?⟩) distribution.
	HasPred    bool
	PredBox    Box // outline around the last heatmap row
	PredLbl    Lbl // ⟨?⟩ marker to the right of that row
	ArcPredDot Lbl // ⟨?⟩ point past the last token on the arc baseline
	ArcPredLbl Lbl // ⟨?⟩ text under that point

	SvgW, SvgH, GridX, GridY float64
	ArcW, ArcH, ThumbDim     float64
	ArcVBW, ArcVBH           float64 // arc viewBox (wider/taller than ArcW/H for rotated labels + ⟨?⟩)
	QkvMinH                  int     // reserved px height for the lazy-loaded Q/K/V panel (anti-jump)
	GenMinH                  int     // reserved px height for the lazy-loaded KV-cache panel (anti-jump)
	LensMinH                 int     // reserved px height for the lazy-loaded logit-lens panel (anti-jump)
	Truncated                bool
}

// genDefaultSteps mirrors the inference service's GEN_STEPS (introspect.py): how many tokens the
// KV-cache view decodes by default. Used only to reserve the panel's height before it lazy-loads
// (anti-jump). If GEN_STEPS is raised via env without bumping this, a long prompt could under-
// reserve and the panel would grow after load — keep the two in sync.
const genDefaultSteps = 8

// heatFill maps a weight in [0,1] to a themed translucent fill. Accent = #7f77dd.
func heatFill(w float64) string {
	a := math.Pow(w, heatGamma)
	if a > 1 {
		a = 1
	}
	return fmt.Sprintf("rgba(127,119,221,%.3f)", a)
}

// BuildAttnView turns one layer's per-head attention (attn[head][query][key]) into a
// fully-positioned view-model for the selected head. Causal models fill only the lower
// triangle (key <= query); the zero upper triangle is skipped, not drawn.
func BuildAttnView(text string, tokens []string, attn [][][]float64, layer, head, nLayers, nHeads int, truncated bool, query int) AttnView {
	n := len(tokens)
	if head < 0 || head >= len(attn) {
		head = 0
	}

	v := AttnView{
		Text: text, Layer: layer, Head: head, Query: query,
		NLayers: nLayers, NHeads: nHeads, MaxLayer: nLayers - 1,
		Tokens:    tokens,
		SvgW:      gridX + mainDim + predPad,
		SvgH:      gridY + mainDim + 12,
		GridX:     gridX,
		GridY:     gridY,
		ArcW:      arcW,
		ArcH:      arcH,
		ArcVBW:    arcW + 36, // room for the right-most rotated label + ⟨?⟩
		ArcVBH:    arcH + 16, // room for rotated baseline labels
		ThumbDim:  thumbDim,
		Truncated: truncated,
	}
	// Reserve a height for the Q/K/V panel that loads lazily under the matrix, so
	// switching layer/head (which re-fetches it) doesn't collapse then re-expand the
	// page. The panel is now intrinsically height-linear in n: the query-token picker
	// is a fixed-height scroll box (.query-pick) so the only n-dependent part is the
	// score table at ~34px/row; everything else (header/legend/projections/caps) is a
	// constant ~432px. Calibrated against the rendered panel (431 + 34n measured) and
	// rounded up so the reserved box sits at/above the loaded height for every input
	// from n=1 to the MAX_TOKENS=48 cap — it never grows after the swap, so no jump.
	v.QkvMinH = 432 + 34*n
	// Reserve for the KV-cache panel too: header/controls/readout/legend/caption (~360px) plus
	// one ~34px row per cached token (prompt + up to genDefaultSteps generated, capped). Measured
	// at ~731px for 13 rows; this sits above the loaded height so the panel never grows post-swap.
	rows := n + genDefaultSteps
	if rows > 48 {
		rows = 48
	}
	v.GenMinH = 360 + 34*rows
	// Logit-lens panel: header/picker/readout/legend/caption (~360px constant) plus one ~31px row
	// per stage — the embedding baseline + each decoder block = nLayers+1. Unlike the other panels
	// this is independent of token count, but it scales with model DEPTH, so compute it from
	// nLayers instead of hardcoding a gpt2-sized constant in CSS (keeps it jump-free for a deeper
	// MODEL_NAME). Calibrated against the rendered panel (~760px at gpt2's 12 layers).
	v.LensMinH = 360 + 31*(nLayers+1)
	if n == 0 || len(attn) == 0 {
		return v
	}

	s := mainDim / float64(n)
	mh := attn[head]
	last := n - 1

	// Main heatmap + axis labels (centered on each row/col).
	for q := 0; q < n; q++ {
		if q < len(mh) {
			row := mh[q]
			for k := 0; k <= q && k < len(row); k++ {
				w := row[k]
				if w <= 0 {
					continue
				}
				v.Cells = append(v.Cells, Cell{
					X: float64(k) * s, Y: float64(q) * s, S: s,
					Fill: heatFill(w),
					Q:    q, K: k, QTok: tokens[q], KTok: tokens[k], W: w,
					Pred: q == last,
				})
			}
		}
		c := float64(q)*s + s/2
		v.KeyLbls = append(v.KeyLbls, Lbl{X: c, Y: -6, Tok: tokens[q]}) // X = column center
		v.QryLbls = append(v.QryLbls, Lbl{X: -8, Y: c, Tok: tokens[q]}) // Y = row center
	}

	// Prediction markers: outline the last row, label the next position ⟨?⟩.
	v.HasPred = true
	v.PredBox = Box{X: 0, Y: float64(last) * s, W: mainDim, H: s}
	v.PredLbl = Lbl{X: mainDim + 8, Y: float64(last)*s + s/2, Tok: predTok}

	// Per-head thumbnails (overview / picker). No tooltip data — they are tiny.
	ts := thumbDim / float64(n)
	for h := 0; h < len(attn); h++ {
		t := Thumb{Head: h, Sel: h == head}
		hd := attn[h]
		for q := 0; q < n && q < len(hd); q++ {
			for k := 0; k <= q && k < len(hd[q]); k++ {
				if w := hd[q][k]; w >= thumbThresh {
					t.Cells = append(t.Cells, Cell{
						X: float64(k) * ts, Y: float64(q) * ts, S: ts, Fill: heatFill(w),
					})
				}
			}
		}
		v.Thumbs = append(v.Thumbs, t)
	}

	// Arc view for the selected head. n+1 slots: tokens occupy 0..n-1 and the ⟨?⟩
	// prediction marker takes slot n, so it lands inside the pane instead of clipping.
	pad := 26.0
	var step float64
	if n >= 1 {
		step = (arcW - 2*pad) / float64(n)
	}
	y0 := arcH - 44
	hitTop := y0 - 12
	for i := 0; i < n; i++ {
		x := pad + float64(i)*step
		v.ArcDots = append(v.ArcDots, Lbl{X: x, Y: y0, I: i})
		v.ArcLbls = append(v.ArcLbls, Lbl{X: x, Y: y0 + 16, Tok: tokens[i], I: i})
		v.ArcHits = append(v.ArcHits, ArcHit{X: math.Max(0, x-step/2), Y: hitTop, W: step, H: arcH - hitTop, I: i})
	}
	px := pad + float64(n)*step // ⟨?⟩ in the n-th slot
	v.ArcPredDot = Lbl{X: px, Y: y0}
	v.ArcPredLbl = Lbl{X: px, Y: y0 + 16, Tok: predTok}
	for q := 0; q < n && q < len(mh); q++ {
		row := mh[q]
		for k := 0; k <= q && k < len(row); k++ {
			w := row[k]
			if w < arcThresh {
				continue
			}
			xq := pad + float64(q)*step
			xk := pad + float64(k)*step
			dip := math.Min(140, 14+math.Abs(xq-xk)*0.55)
			cx := (xq + xk) / 2
			v.Arcs = append(v.Arcs, Arc{
				Path:    fmt.Sprintf("M %.1f %.1f Q %.1f %.1f %.1f %.1f", xk, y0, cx, y0-dip, xq, y0),
				Opacity: math.Min(1, math.Pow(w, arcGamma)),
				SW:      0.6 + 1.9*w,
				Q:       q, K: k, QTok: tokens[q], KTok: tokens[k], W: w,
				Pred: q == last,
			})
		}
	}

	return v
}
