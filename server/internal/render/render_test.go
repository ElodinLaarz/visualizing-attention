package render

import (
	"bytes"
	"math"
	"strings"
	"testing"

	"attnviz/internal/infer"
)

// TestTemplatesParse ensures every template under web/templates parses (catches
// syntax errors in the result + attn fragments without needing the inference service).
func TestTemplatesParse(t *testing.T) {
	if _, err := New("../../web/templates"); err != nil {
		t.Fatalf("parse templates: %v", err)
	}
}

// TestAttnFragmentExecutes builds a small per-head view and renders the "attn"
// fragment end to end, exercising the SVG ranges, head picker, and scope vars.
func TestAttnFragmentExecutes(t *testing.T) {
	v, err := New("../../web/templates")
	if err != nil {
		t.Fatalf("parse templates: %v", err)
	}

	// 2 tokens, 2 heads, one layer. Lower-triangle (causal) weights.
	attn := [][][]float64{
		{{1, 0}, {0.4, 0.6}},
		{{1, 0}, {0.7, 0.3}},
	}
	av := BuildAttnView("hi there", []string{"hi", " there"}, attn, 0, 1, 1, 2, false, -1)

	if av.Head != 1 {
		t.Fatalf("Head = %d, want 1", av.Head)
	}
	if len(av.Thumbs) != 2 {
		t.Fatalf("Thumbs = %d, want 2 (one per head)", len(av.Thumbs))
	}
	if !av.Thumbs[1].Sel || av.Thumbs[0].Sel {
		t.Fatalf("selected thumbnail should be head 1")
	}
	// Main heatmap for head 1: weights 1, 0.7, 0.3 are non-zero (the 0 is skipped).
	if len(av.Cells) != 3 {
		t.Fatalf("Cells = %d, want 3 non-zero lower-triangle cells", len(av.Cells))
	}

	var b bytes.Buffer
	if err := v.tpl.ExecuteTemplate(&b, "attn", map[string]any{"V": av}); err != nil {
		t.Fatalf("execute attn: %v", err)
	}
	out := b.String()
	for _, want := range []string{"<svg", "Heatmap", "Arcs", "thumb", `type="range"`} {
		if !strings.Contains(out, want) {
			t.Fatalf("attn output missing %q", want)
		}
	}
}

// TestQKVFragmentExecutes exercises the Phase 2 mechanism fragment: query picker,
// projection grids, and the Q/K/V score table.
func TestQKVFragmentExecutes(t *testing.T) {
	v, err := New("../../web/templates")
	if err != nil {
		t.Fatalf("parse templates: %v", err)
	}

	type row struct {
		Key         int
		Tok         string
		Dot         float64
		Scaled      float64
		Weight      float64
		VNorm       float64
		ContribNorm float64
	}
	type projection struct {
		Name     string
		Label    string
		InDim    int
		OutDim   int
		Rows     int
		Cols     int
		Cells    []float64
		MeanAbs  float64
		MaxAbs   float64
		BiasMean float64
	}
	type qkv struct {
		Layer       int
		Head        int
		Query       int
		QueryTok    string
		DHead       int
		Scale       float64
		Tokens      []string
		Rows        []row
		Projections []projection
		QNorm       float64
		OutputNorm  float64
		Truncated   bool
	}

	q := qkv{
		Layer:    0,
		Head:     1,
		Query:    1,
		QueryTok: " there",
		DHead:    64,
		Scale:    8,
		Tokens:   []string{"hi", " there"},
		Rows: []row{
			{Key: 0, Tok: "hi", Dot: 0.2, Scaled: 0.025, Weight: 0.4, VNorm: 1.2, ContribNorm: 0.48},
			{Key: 1, Tok: " there", Dot: 0.3, Scaled: 0.0375, Weight: 0.6, VNorm: 1.4, ContribNorm: 0.84},
		},
		Projections: []projection{
			{Name: "q", Label: "W_Q", InDim: 768, OutDim: 64, Rows: 2, Cols: 2, Cells: []float64{1, -0.5, 0, 0.25}, MeanAbs: 0.01, MaxAbs: 0.1},
			{Name: "k", Label: "W_K", InDim: 768, OutDim: 64, Rows: 2, Cols: 2, Cells: []float64{-1, 0.5, 0, -0.25}, MeanAbs: 0.02, MaxAbs: 0.2},
			{Name: "v", Label: "W_V", InDim: 768, OutDim: 64, Rows: 2, Cols: 2, Cells: []float64{0.2, 0.4, -0.2, -0.4}, MeanAbs: 0.03, MaxAbs: 0.3},
		},
		QNorm:      2.3,
		OutputNorm: 1.1,
	}

	var b bytes.Buffer
	if err := v.tpl.ExecuteTemplate(&b, "qkv", map[string]any{"Q": q}); err != nil {
		t.Fatalf("execute qkv: %v", err)
	}
	out := b.String()
	for _, want := range []string{"Q/K/V mechanism", "W_Q", "softmax", "qtoken", "mini-track"} {
		if !strings.Contains(out, want) {
			t.Fatalf("qkv output missing %q", want)
		}
	}
}

func vptr(f float64) *float64 { return &f }

// TestEmbedAspectRatioIsOneToOne is the load-bearing check: the Q/K map is only honest
// if a unit right equals a unit up. Probe points at (2,0) and (0,2) must map to equal
// pixel distances, and the origin must stay centered.
func TestEmbedAspectRatioIsOneToOne(t *testing.T) {
	vc := vptr(0.4)
	e := &infer.EmbedProjection{
		Layer: 0, Head: 0, Query: 2, QueryTok: "c", DHead: 64, Scale: 8,
		NLayers: 12, NHeads: 12, QNorm: 3.0,
		QueryPoint: infer.XY{X: 1.5, Y: -1},
		Points: []infer.EmbedPoint{
			{Key: 0, Tok: "a", X: 0, Y: 0, Dot: 0, Weight: 0.2}, // origin
			{Key: 1, Tok: "b", X: 2, Y: 0, Dot: 6, Weight: 0.3}, // +2 in x
			{Key: 2, Tok: "c", X: 0, Y: 2, Dot: 0, Weight: 0.5}, // +2 in y
		},
		Queries: []infer.EmbedQuery{
			{Query: 0, Tok: "a", X: -2, Y: 0},
			{Query: 1, Tok: "b", X: 0, Y: -2},
			{Query: 2, Tok: "c", X: 1.5, Y: -1},
		},
		ArgmaxKey:        infer.EmbedArgmax{Key: 2, Tok: "c", Weight: 0.5},
		VarianceCaptured: vc,
	}
	v := BuildEmbedView(e)
	if len(v.Dots) != 3 {
		t.Fatalf("Dots = %d, want 3", len(v.Dots))
	}
	pxPerUnitX := (v.Dots[1].CX - v.Dots[0].CX) / 2 // world dx = 2
	pxPerUnitY := (v.Dots[0].CY - v.Dots[2].CY) / 2 // world dy = 2 (SVG y flips, so subtract)
	if math.Abs(pxPerUnitX-pxPerUnitY) > 1e-9 {
		t.Fatalf("aspect not 1:1: px/unit x=%.6f y=%.6f", pxPerUnitX, pxPerUnitY)
	}
	if math.Abs(pxPerUnitX-v.PxPerUnit) > 1e-9 {
		t.Fatalf("PxPerUnit=%.6f disagrees with measured %.6f", v.PxPerUnit, pxPerUnitX)
	}
	if math.Abs(v.OriginX-190) > 1e-9 || math.Abs(v.OriginY-190) > 1e-9 {
		t.Fatalf("origin not centered: got (%.3f, %.3f)", v.OriginX, v.OriginY)
	}
}

// TestEmbedFragmentExecutes renders the embed fragment end to end (gridlines, dots,
// tooltip data-* contract, query marker, muted future key).
func TestEmbedFragmentExecutes(t *testing.T) {
	views, err := New("../../web/templates")
	if err != nil {
		t.Fatalf("parse templates: %v", err)
	}
	e := &infer.EmbedProjection{
		Layer: 3, Head: 5, Query: 2, QueryTok: " sat", DHead: 64, Scale: 8,
		NLayers: 12, NHeads: 12, QNorm: 8.9,
		QueryPoint: infer.XY{X: 1.7, Y: -0.5},
		Points: []infer.EmbedPoint{
			{Key: 0, Tok: "The", X: -0.4, Y: 0.9, Dot: -3.6, Scaled: -0.45, Weight: 0.1},
			{Key: 1, Tok: " cat", X: 1.2, Y: -0.6, Dot: 10.7, Scaled: 1.34, Weight: 0.3},
			{Key: 2, Tok: " sat", X: 2.4, Y: 0.2, Dot: 21.4, Scaled: 2.67, Weight: 0.6},
			{Key: 3, Tok: " down", X: -1.1, Y: -1.3, Masked: true},
		},
		Queries: []infer.EmbedQuery{
			{Query: 0, Tok: "The", X: -0.8, Y: 0.4},
			{Query: 1, Tok: " cat", X: 0.4, Y: -0.2},
			{Query: 2, Tok: " sat", X: 1.7, Y: -0.5},
			{Query: 3, Tok: " down", X: -1.4, Y: 1.1},
		},
		ArgmaxKey:        infer.EmbedArgmax{Key: 2, Tok: " sat", Weight: 0.6},
		VarianceCaptured: vptr(0.37),
	}
	var b bytes.Buffer
	if err := views.tpl.ExecuteTemplate(&b, "embed", map[string]any{"V": BuildEmbedView(e)}); err != nil {
		t.Fatalf("execute embed: %v", err)
	}
	out := b.String()
	for _, want := range []string{"Q/K map", "q2", `class="dot"`, `data-w="0.6000"`, "future key", "37%"} {
		if !strings.Contains(out, want) {
			t.Fatalf("embed output missing %q", want)
		}
	}
}

// TestEmbedDegenerateRenders ensures a degenerate map renders a note and the lone dot
// without panicking or emitting NaN coordinates.
func TestEmbedDegenerateRenders(t *testing.T) {
	views, err := New("../../web/templates")
	if err != nil {
		t.Fatalf("parse templates: %v", err)
	}
	reason := "single key (the token itself)"
	e := &infer.EmbedProjection{
		Layer: 0, Head: 0, Query: 0, QueryTok: "Hi", DHead: 64, Scale: 8,
		NLayers: 12, NHeads: 12, QNorm: 4.3,
		QueryPoint: infer.XY{X: 4.3, Y: 0},
		Points:     []infer.EmbedPoint{{Key: 0, Tok: "Hi", X: 1.5, Y: 0, Dot: 6.45, Weight: 1.0}},
		Queries:    []infer.EmbedQuery{{Query: 0, Tok: "Hi", X: 4.3, Y: 0}},
		ArgmaxKey:  infer.EmbedArgmax{Key: 0, Tok: "Hi", Weight: 1.0},
		Degenerate: true, DegenerateReason: &reason,
	}
	v := BuildEmbedView(e)
	if math.IsNaN(v.PxPerUnit) || math.IsInf(v.PxPerUnit, 0) || v.PxPerUnit <= 0 {
		t.Fatalf("degenerate PxPerUnit invalid: %v", v.PxPerUnit)
	}
	var b bytes.Buffer
	if err := views.tpl.ExecuteTemplate(&b, "embed", map[string]any{"V": v}); err != nil {
		t.Fatalf("execute embed (degenerate): %v", err)
	}
	if out := b.String(); !strings.Contains(out, "single key") || !strings.Contains(out, "n/a") {
		t.Fatalf("degenerate note/n-a missing")
	}
}

// TestGenFragmentExecutes renders the KV-cache fragment end to end: cache rows with K/V
// strips, the player controls, and the frames JSON embedded for the Alpine component.
func TestGenFragmentExecutes(t *testing.T) {
	views, err := New("../../web/templates")
	if err != nil {
		t.Fatalf("parse templates: %v", err)
	}
	g := &infer.Generation{
		Layer: 5, Head: 4, NLayers: 12, NHeads: 12, DHead: 64, Scale: 8,
		PromptLen: 2, NGenerated: 1, NTokens: 3,
		Tokens:   []string{"The", " cat", " sat"},
		TokenIDs: []int{464, 3797, 3332},
		Cache: []infer.GenCacheRow{
			{Key: 0, Tok: "The", Generated: false, KCells: []float64{0.5, -0.2}, VCells: []float64{0.1, 0.3}, KNorm: 1.2, VNorm: 0.9},
			{Key: 1, Tok: " cat", Generated: false, KCells: []float64{-0.4, 0.6}, VCells: []float64{0.2, -0.1}, KNorm: 1.1, VNorm: 1.0},
			{Key: 2, Tok: " sat", Generated: true, KCells: []float64{0.3, 0.3}, VCells: []float64{-0.3, 0.4}, KNorm: 1.3, VNorm: 1.1},
		},
		Frames: []infer.GenFrame{
			{Step: 0, Pos: 1, QueryTok: " cat", Appended: false, Weights: []float64{0.7, 0.3}, ArgmaxKey: 0, PredTok: " sat", PredP: 0.42, PredIsEot: false},
			{Step: 1, Pos: 2, QueryTok: " sat", Appended: true, Weights: []float64{0.6, 0.1, 0.3}, ArgmaxKey: 0, PredTok: " on", PredP: 0.31, PredIsEot: false},
		},
	}
	v := BuildGenView(g)
	if v.StripCols != 2 {
		t.Fatalf("StripCols = %d, want 2", v.StripCols)
	}
	if v.DimsPerCell != 32 {
		t.Fatalf("DimsPerCell = %d, want 32 (64/2)", v.DimsPerCell)
	}
	if len(v.Rows) != 3 {
		t.Fatalf("Rows = %d, want 3", len(v.Rows))
	}

	var b bytes.Buffer
	if err := views.tpl.ExecuteTemplate(&b, "gen", map[string]any{"V": v}); err != nil {
		t.Fatalf("execute gen: %v", err)
	}
	out := b.String()
	for _, want := range []string{"KV cache", "kvCache(", "kv-controls", "kv-row", "rowClass(", `data-key="2"`, "g2"} {
		if !strings.Contains(out, want) {
			t.Fatalf("gen output missing %q", want)
		}
	}
	// The frames payload must survive into the x-data attribute intact (not blanked to
	// ZgotmplZ): the browser de-escapes the entity-encoded quotes before Alpine evaluates.
	if strings.Contains(out, "ZgotmplZ") {
		t.Fatalf("frames JSON was blanked to ZgotmplZ in the x-data attribute")
	}
	if !strings.Contains(out, "promptLen") || !strings.Contains(out, "argmax_key") {
		t.Fatalf("frames payload not embedded in x-data")
	}
}

// TestGenVisualizesWhitespaceTokens checks that newline/tab tokens become literal \n / \t in both
// the cache rows and the frames payload (so they don't render as blank lines / collapse in HTML).
func TestGenVisualizesWhitespaceTokens(t *testing.T) {
	g := &infer.Generation{
		Layer: 0, Head: 0, NLayers: 12, NHeads: 12, DHead: 64, Scale: 8,
		PromptLen: 1, NGenerated: 1, NTokens: 2,
		Tokens: []string{"A", "\n"},
		Cache: []infer.GenCacheRow{
			{Key: 0, Tok: "A", KCells: []float64{0.1}, VCells: []float64{0.1}},
			{Key: 1, Tok: "\n", Generated: true, KCells: []float64{0.2}, VCells: []float64{0.2}},
		},
		Frames: []infer.GenFrame{
			{Step: 0, Pos: 0, QueryTok: "A", Weights: []float64{1}, ArgmaxKey: 0, PredTok: "\n", PredP: 0.5},
			{Step: 1, Pos: 1, QueryTok: "\n", Appended: true, Weights: []float64{0.6, 0.4}, ArgmaxKey: 0, PredTok: "\t", PredP: 0.3},
		},
	}
	v := BuildGenView(g)
	if v.Rows[1].Tok != `\n` {
		t.Fatalf("row newline tok = %q, want literal \\n", v.Rows[1].Tok)
	}
	if v.FirstPred != `\n` {
		t.Fatalf("FirstPred = %q, want literal \\n", v.FirstPred)
	}
	// The marshaled frames JSON must carry the escaped forms, and NOT a raw newline byte.
	js := string(v.FramesJSON)
	if strings.Contains(js, "\n") {
		t.Fatalf("frames JSON contains a raw newline byte: %q", js)
	}
	if !strings.Contains(js, `\\n`) || !strings.Contains(js, `\\t`) {
		t.Fatalf("frames JSON missing escaped \\n / \\t: %s", js)
	}
}

// TestLensFragmentExecutes renders the logit-lens fragment end to end: the per-block trajectory
// table, both probability bars, the lock-in highlight, and the query picker. Also checks that
// BuildLensView reports the earliest stage where the lens locks onto the eventual answer.
func TestLensFragmentExecutes(t *testing.T) {
	views, err := New("../../web/templates")
	if err != nil {
		t.Fatalf("parse templates: %v", err)
	}
	l := &infer.LogitLens{
		Query: 2, QueryTok: " sat", NLayers: 2,
		FinalTok: " mat", FinalID: 6772, FinalP: 0.42,
		Tokens: []string{"The", " cat", " sat"},
		Layers: []infer.LensLayer{
			{Block: -1, Label: "emb", IsEmbed: true, PredTok: " the", PredID: 10, PredP: 0.3, FinalP: 0.0001, FinalRank: 900, IsFinal: false},
			{Block: 0, Label: "0", PredTok: " mat", PredID: 6772, PredP: 0.5, FinalP: 0.5, FinalRank: 1, IsFinal: true},
			{Block: 1, Label: "1", PredTok: " mat", PredID: 6772, PredP: 0.42, FinalP: 0.42, FinalRank: 1, IsFinal: true},
		},
	}
	v := BuildLensView(l)
	if len(v.Rows) != 3 {
		t.Fatalf("Rows = %d, want 3", len(v.Rows))
	}
	if v.LockLabel != "0" || !v.LockEarly {
		t.Fatalf("lock = (%q, %v), want (\"0\", true) — first IsFinal stage is block 0", v.LockLabel, v.LockEarly)
	}

	var b bytes.Buffer
	if err := views.tpl.ExecuteTemplate(&b, "lens", map[string]any{"V": v}); err != nil {
		t.Fatalf("execute lens: %v", err)
	}
	out := b.String()
	for _, want := range []string{"Logit lens", "lens-grid", "lens-row", "lens-locked", "rank 1", "rank 900", " mat", "block 0"} {
		if !strings.Contains(out, want) {
			t.Fatalf("lens output missing %q", want)
		}
	}
}

// TestLensWhitespaceEmptyAndLateLock covers three edges: whitespace prediction tokens become
// literal \n / \t, an empty prompt renders the no-tokens note (not a panic), and a lens that only
// resolves at the output stage reports LockEarly=false and the matching caption.
func TestLensWhitespaceEmptyAndLateLock(t *testing.T) {
	views, err := New("../../web/templates")
	if err != nil {
		t.Fatalf("parse templates: %v", err)
	}

	// whitespace + late lock (only the output stage is the final answer)
	l := &infer.LogitLens{
		Query: 1, QueryTok: "A", NLayers: 1,
		FinalTok: "\n", FinalID: 198, FinalP: 0.5,
		Tokens: []string{"A", "B"},
		Layers: []infer.LensLayer{
			{Block: -1, Label: "emb", IsEmbed: true, PredTok: "\t", PredP: 0.2, FinalP: 0.01, FinalRank: 40, IsFinal: false},
			{Block: 0, Label: "0", PredTok: "\n", PredP: 0.5, FinalP: 0.5, FinalRank: 1, IsFinal: true},
		},
	}
	v := BuildLensView(l)
	if v.Rows[0].PredTok != `\t` || v.Rows[1].PredTok != `\n` {
		t.Fatalf("whitespace pred toks not visualized: %q, %q", v.Rows[0].PredTok, v.Rows[1].PredTok)
	}
	if v.FinalTok != `\n` {
		t.Fatalf("FinalTok = %q, want literal \\n", v.FinalTok)
	}
	if v.LockEarly {
		t.Fatalf("LockEarly = true, want false — the answer only resolves at the output stage")
	}
	var b bytes.Buffer
	if err := views.tpl.ExecuteTemplate(&b, "lens", map[string]any{"V": v}); err != nil {
		t.Fatalf("execute lens (whitespace): %v", err)
	}
	if out := b.String(); !strings.Contains(out, "only reaches rank") {
		t.Fatalf("late-lock caption missing")
	}

	// empty prompt: no layers -> the no-tokens note, no panic
	empty := BuildLensView(&infer.LogitLens{Query: -1, NLayers: 12, Layers: nil})
	if !empty.Empty {
		t.Fatalf("Empty = false, want true for a lens with no layers")
	}
	var eb bytes.Buffer
	if err := views.tpl.ExecuteTemplate(&eb, "lens", map[string]any{"V": empty}); err != nil {
		t.Fatalf("execute lens (empty): %v", err)
	}
	if out := eb.String(); !strings.Contains(out, "No tokens") {
		t.Fatalf("empty lens missing no-tokens note")
	}
}

// TestLensEmbeddingLockCaption guards the edge where the embedding baseline (not a decoder block)
// is the earliest stage that locks onto the eventual answer: the caption must call it "the
// embedding", never "block emb".
func TestLensEmbeddingLockCaption(t *testing.T) {
	views, err := New("../../web/templates")
	if err != nil {
		t.Fatalf("parse templates: %v", err)
	}
	// Contrived: the embedding already tops out on the eventual answer (Block -1, IsEmbed).
	l := &infer.LogitLens{
		Query: 0, QueryTok: "Hi", NLayers: 1,
		FinalTok: " there", FinalID: 612, FinalP: 0.9,
		Tokens: []string{"Hi"},
		Layers: []infer.LensLayer{
			{Block: -1, Label: "emb", IsEmbed: true, PredTok: " there", PredP: 0.4, FinalP: 0.4, FinalRank: 1, IsFinal: true},
			{Block: 0, Label: "0", PredTok: " there", PredP: 0.9, FinalP: 0.9, FinalRank: 1, IsFinal: true},
		},
	}
	v := BuildLensView(l)
	if !v.LockIsEmbed || v.LockLabel != "emb" || !v.LockEarly {
		t.Fatalf("emb-lock flags: LockIsEmbed=%v LockLabel=%q LockEarly=%v", v.LockIsEmbed, v.LockLabel, v.LockEarly)
	}
	var b bytes.Buffer
	if err := views.tpl.ExecuteTemplate(&b, "lens", map[string]any{"V": v}); err != nil {
		t.Fatalf("execute lens (emb-lock): %v", err)
	}
	out := b.String()
	if !strings.Contains(out, "the embedding") {
		t.Fatalf("emb-lock caption should name \"the embedding\"")
	}
	if strings.Contains(out, "block emb") {
		t.Fatalf("caption wrongly called the embedding a block")
	}
}

// TestHeadClampedWhenOutOfRange guards the head-picker bounds.
func TestHeadClampedWhenOutOfRange(t *testing.T) {
	attn := [][][]float64{{{1}}}
	av := BuildAttnView("x", []string{"x"}, attn, 0, 9, 1, 1, false, -1)
	if av.Head != 0 {
		t.Fatalf("out-of-range head should clamp to 0, got %d", av.Head)
	}
}
