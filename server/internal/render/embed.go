package render

// View-model builder for the query/key geometry panel. The inference service returns a
// stable all-token Q/K projection for the current text/layer/head; this layer only maps
// those world coordinates into a centered square SVG.

import (
	"fmt"
	"math"

	"attnviz/internal/infer"
)

// Plot geometry, in SVG user units (the viewBox is square).
const (
	embedDim   = 380.0
	embedPad   = 30.0
	embedInfl  = 1.12
	embedMaxGr = 6
)

// EmbedDot is one key, positioned in pixels. Weight fields belong to the selected query
// row; masked dots are future keys shown for spatial continuity but excluded from softmax.
type EmbedDot struct {
	CX, CY, R   float64
	Fill        string
	Top, Masked bool
	Label       string
	LX, LY      float64
	Anchor      string
	Q, K        int
	QTok, KTok  string
	W           float64
}

// EmbedGrid is one light gridline in the centered Q/K map.
type EmbedGrid struct {
	X1, Y1, X2, Y2 float64
}

// EmbedView is the fully-positioned view-model for the "embed" fragment.
type EmbedView struct {
	Layer, Head, Query        int
	QueryTok                  string
	NLayers, NHeads, MaxLayer int
	Tokens                    []string

	SvgW, SvgH            float64
	AxisX1, AxisX2, AxisY float64
	AxisY1, AxisY2, AxisX float64
	OriginX, OriginY      float64
	QueryX, QueryY        float64
	HasQuerySeg           bool
	QueryMark             string
	Dots                  []EmbedDot
	Grids                 []EmbedGrid
	QNorm                 float64
	Scale                 float64
	DHead                 int
	ArgmaxKey             int
	ArgmaxTok             string
	ArgmaxWeight          float64
	PlanePct              string
	Degenerate            bool
	DegenerateReason      string
	Truncated             bool
	PxPerUnit             float64 // single shared scale; exposed so tests can assert 1:1
}

func embedFill(w float64) string {
	a := 0.28 + 0.48*math.Pow(math.Max(w, 0), 0.55)
	if a > 0.9 {
		a = 0.9
	}
	return fmt.Sprintf("rgba(127,119,221,%.3f)", a)
}

func fmtPct(p *float64) string {
	if p == nil {
		return "n/a"
	}
	return fmt.Sprintf("%.0f%%", *p*100)
}

func finite(x float64) bool {
	return !math.IsNaN(x) && !math.IsInf(x, 0)
}

// BuildEmbedView positions the /embed projection in a square SVG at a strict 1:1 aspect.
func BuildEmbedView(e *infer.EmbedProjection) EmbedView {
	v := EmbedView{
		Layer: e.Layer, Head: e.Head, Query: e.Query, QueryTok: e.QueryTok,
		NLayers: e.NLayers, NHeads: e.NHeads, MaxLayer: e.NLayers - 1,
		Tokens: e.Tokens,
		SvgW:   embedDim, SvgH: embedDim,
		QNorm: e.QNorm, Scale: e.Scale, DHead: e.DHead,
		ArgmaxKey: e.ArgmaxKey.Key, ArgmaxTok: e.ArgmaxKey.Tok, ArgmaxWeight: e.ArgmaxKey.Weight,
		PlanePct:   fmtPct(e.VarianceCaptured),
		Degenerate: e.Degenerate,
		Truncated:  e.Truncated,
	}
	if e.DegenerateReason != nil {
		v.DegenerateReason = *e.DegenerateReason
	}

	maxAbs := 0.0
	include := func(x, y float64) {
		if !finite(x) || !finite(y) {
			return
		}
		maxAbs = math.Max(maxAbs, math.Abs(x))
		maxAbs = math.Max(maxAbs, math.Abs(y))
	}
	include(0, 0)
	include(e.QueryPoint.X, e.QueryPoint.Y)
	for _, p := range e.Points {
		include(p.X, p.Y)
	}
	for _, q := range e.Queries {
		include(q.X, q.Y)
	}
	if maxAbs < 1e-6 {
		maxAbs = 1
	}
	maxAbs *= embedInfl

	inner := embedDim - 2*embedPad
	scale := inner / (2 * maxAbs)
	v.PxPerUnit = scale
	mid := embedDim / 2

	px := func(x float64) float64 { return mid + x*scale }
	py := func(y float64) float64 { return mid - y*scale }

	v.OriginX, v.OriginY = px(0), py(0)
	v.AxisX1, v.AxisX2, v.AxisY = embedPad, embedDim-embedPad, v.OriginY
	v.AxisY1, v.AxisY2, v.AxisX = embedPad, embedDim-embedPad, v.OriginX
	v.QueryX, v.QueryY = px(e.QueryPoint.X), py(e.QueryPoint.Y)
	v.QueryMark = diamondPath(v.QueryX, v.QueryY, 6)
	v.HasQuerySeg = e.QNorm > 1e-6

	step := niceStep(maxAbs / 2)
	start := math.Ceil(-maxAbs/step) * step
	for t, count := start, 0; t <= maxAbs+1e-9 && count < embedMaxGr*2+1; t, count = t+step, count+1 {
		if math.Abs(t) < 1e-9 {
			continue
		}
		x, y := px(t), py(t)
		if x >= embedPad-1 && x <= embedDim-embedPad+1 {
			v.Grids = append(v.Grids, EmbedGrid{X1: x, Y1: embedPad, X2: x, Y2: embedDim - embedPad})
		}
		if y >= embedPad-1 && y <= embedDim-embedPad+1 {
			v.Grids = append(v.Grids, EmbedGrid{X1: embedPad, Y1: y, X2: embedDim - embedPad, Y2: y})
		}
	}

	for _, p := range e.Points {
		cxp, cyp := px(p.X), py(p.Y)
		top := !p.Masked && p.Key == e.ArgmaxKey.Key
		r := 4.0 + 4.5*math.Pow(math.Max(p.Weight, 0), 0.55)
		fill := embedFill(p.Weight)
		if p.Masked {
			r = 3.4
			fill = "rgba(153,160,178,0.22)"
		}
		if top {
			r = math.Max(r, 8.0)
			fill = "rgba(230,180,80,0.96)"
		}
		d := EmbedDot{
			CX: cxp, CY: cyp, R: r,
			Fill: fill, Top: top, Masked: p.Masked,
			Q: e.Query, K: p.Key, QTok: e.QueryTok, KTok: p.Tok, W: p.Weight,
			Anchor: "start",
		}
		if top {
			d.Label = fmt.Sprintf("k%d %s", p.Key, p.Tok)
			d.LX = cxp + r + 5
			d.LY = cyp + 3
			if cxp > embedDim-110 {
				d.Anchor = "end"
				d.LX = cxp - r - 5
			}
		}
		v.Dots = append(v.Dots, d)
	}

	return v
}

// niceStep rounds a raw interval up to the nearest 1/2/5 x 10^n for clean grid spacing.
func niceStep(raw float64) float64 {
	if raw <= 0 || math.IsNaN(raw) || math.IsInf(raw, 0) {
		return 1
	}
	mag := math.Pow(10, math.Floor(math.Log10(raw)))
	switch n := raw / mag; {
	case n < 1.5:
		return mag
	case n < 3.5:
		return 2 * mag
	case n < 7.5:
		return 5 * mag
	default:
		return 10 * mag
	}
}

// diamondPath returns an SVG path for a diamond (rotated square) of half-extent h.
func diamondPath(cx, cy, h float64) string {
	return fmt.Sprintf("M %.1f %.1f L %.1f %.1f L %.1f %.1f L %.1f %.1f Z",
		cx, cy-h, cx+h, cy, cx, cy+h, cx-h, cy)
}
