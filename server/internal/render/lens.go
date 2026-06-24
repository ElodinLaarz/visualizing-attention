package render

// View-model builder for the logit-lens panel. The inference service returns, for one query
// position, the prediction read off the residual stream after every decoder block (ln_f + the
// tied unembedding). This file passes those rows through for a static table — there is no SVG and
// nothing animates — and precomputes the "lock-in" stage (the earliest block where the lens's
// top-1 first becomes the model's eventual answer) for the caption. Token strings are run through
// vizTok (shared with gen.go) so a newline/tab prediction shows as \n / \t instead of vanishing.

import "attnviz/internal/infer"

// LensRow is one stage of the trajectory: the embedding (IsEmbed, Block = -1) or a decoder block's
// output. PredTok/PredP are the lens's own top-1 here; FinalP/FinalRank track the eventual answer's
// strength at this stage; IsFinal marks the stages where the lens already predicts that answer.
type LensRow struct {
	Block     int
	Label     string
	IsEmbed   bool
	PredTok   string
	PredP     float64
	FinalP    float64
	FinalRank int
	IsFinal   bool
}

// LensView is the fully-prepared view-model for the "lens" fragment.
type LensView struct {
	Query       int
	QueryTok    string
	Tokens      []string // for the query-token picker (vizTok'd)
	NLayers     int
	FinalTok    string
	FinalP      float64
	Rows        []LensRow
	LockLabel   string // label of the earliest stage where the lens top-1 == the final answer
	LockEarly   bool   // that lock happened before the output stage (the answer formed mid-stack)
	LockIsEmbed bool   // the earliest lock is the embedding baseline, not a decoder block
	Empty       bool   // empty prompt: no query position, nothing to lens
	Truncated   bool
}

// BuildLensView turns the /lens result into the lens fragment's view-model.
func BuildLensView(l *infer.LogitLens) LensView {
	v := LensView{
		Query:     l.Query,
		QueryTok:  vizTok(l.QueryTok),
		NLayers:   l.NLayers,
		FinalTok:  vizTok(l.FinalTok),
		FinalP:    l.FinalP,
		Empty:     len(l.Layers) == 0,
		Truncated: l.Truncated,
	}

	v.Tokens = make([]string, len(l.Tokens))
	for i, t := range l.Tokens {
		v.Tokens[i] = vizTok(t)
	}

	v.Rows = make([]LensRow, len(l.Layers))
	firstLock := -1
	for i, row := range l.Layers {
		v.Rows[i] = LensRow{
			Block:     row.Block,
			Label:     row.Label,
			IsEmbed:   row.IsEmbed,
			PredTok:   vizTok(row.PredTok),
			PredP:     row.PredP,
			FinalP:    row.FinalP,
			FinalRank: row.FinalRank,
			IsFinal:   row.IsFinal,
		}
		if firstLock < 0 && row.IsFinal {
			firstLock = i
		}
	}
	if firstLock >= 0 {
		v.LockLabel = l.Layers[firstLock].Label
		v.LockEarly = firstLock < len(l.Layers)-1 // locked before the final (output) stage
		v.LockIsEmbed = l.Layers[firstLock].IsEmbed
	}

	return v
}
