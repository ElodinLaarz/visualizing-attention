// Package infer is a typed client for the Python inference service, with a small in-memory cache.
// Forward passes are deterministic per (model, text), so caching by text is safe and high-hit.
package infer

import (
	"bytes"
	"encoding/json"
	"fmt"
	"net/http"
	"sync"
	"time"
)

// TokProb is one candidate in a probability distribution.
type TokProb struct {
	Tok string  `json:"tok"`
	P   float64 `json:"p"`
}

// Meta describes the model behind a forward pass.
type Meta struct {
	Model   string `json:"model"`
	NLayers int    `json:"n_layers"`
	NHeads  int    `json:"n_heads"`
	DModel  int    `json:"d_model"`
	DHead   int    `json:"d_head"`
}

// Bundle is the base view-model returned by /forward.
type Bundle struct {
	Tokens    []string  `json:"tokens"`
	TokenIDs  []int     `json:"token_ids"`
	Meta      Meta      `json:"meta"`
	NextTopK  []TokProb `json:"next_topk"`
	Truncated bool      `json:"truncated"`
}

// AttnLayer is one layer's per-head attention from /attn: attn[head][query][key].
// Never averaged across heads — that averaging was the original prototype's central flaw.
type AttnLayer struct {
	Layer     int           `json:"layer"`
	NLayers   int           `json:"n_layers"`
	NHeads    int           `json:"n_heads"`
	Tokens    []string      `json:"tokens"`
	Attn      [][][]float64 `json:"attn"`
	Truncated bool          `json:"truncated"`
}

// QKVRow is one key row in the selected query token's attention calculation.
type QKVRow struct {
	Key         int     `json:"key"`
	Tok         string  `json:"tok"`
	Dot         float64 `json:"dot"`
	Scaled      float64 `json:"scaled"`
	Weight      float64 `json:"weight"`
	VNorm       float64 `json:"v_norm"`
	ContribNorm float64 `json:"contrib_norm"`
}

// ProjectionSummary is a compact signed heatmap for one selected-head projection matrix.
type ProjectionSummary struct {
	Name     string    `json:"name"`
	Label    string    `json:"label"`
	InDim    int       `json:"in_dim"`
	OutDim   int       `json:"out_dim"`
	Rows     int       `json:"rows"`
	Cols     int       `json:"cols"`
	Cells    []float64 `json:"cells"`
	MeanAbs  float64   `json:"mean_abs"`
	MaxAbs   float64   `json:"max_abs"`
	BiasMean float64   `json:"bias_mean"`
}

// QKVMechanics explains one layer/head/query slice: projection summaries plus
// Q·K, scaled score, softmax, and weighted-V rows.
type QKVMechanics struct {
	Layer       int                 `json:"layer"`
	Head        int                 `json:"head"`
	Query       int                 `json:"query"`
	QueryTok    string              `json:"query_tok"`
	NLayers     int                 `json:"n_layers"`
	NHeads      int                 `json:"n_heads"`
	DModel      int                 `json:"d_model"`
	DHead       int                 `json:"d_head"`
	Scale       float64             `json:"scale"`
	Tokens      []string            `json:"tokens"`
	Rows        []QKVRow            `json:"rows"`
	Projections []ProjectionSummary `json:"projections"`
	QNorm       float64             `json:"q_norm"`
	OutputNorm  float64             `json:"output_norm"`
	Truncated   bool                `json:"truncated"`
}

// XY is a 2D point in the stable /embed Q/K map.
type XY struct {
	X float64 `json:"x"`
	Y float64 `json:"y"`
}

// EmbedPoint is one key projected into the stable Q/K map. Dot/Scaled/Weight belong to
// the currently selected query row; Masked means the key is in the future for that query.
type EmbedPoint struct {
	Key    int     `json:"key"`
	Tok    string  `json:"tok"`
	X      float64 `json:"x"`
	Y      float64 `json:"y"`
	Dot    float64 `json:"dot"`
	Scaled float64 `json:"scaled"`
	Weight float64 `json:"weight"`
	Masked bool    `json:"masked"`
}

// EmbedQuery is one query vector projected into the same stable Q/K map. The renderer
// uses all of these for fixed bounds and draws only the selected one.
type EmbedQuery struct {
	Query int     `json:"query"`
	Tok   string  `json:"tok"`
	X     float64 `json:"x"`
	Y     float64 `json:"y"`
}

// EmbedArgmax names the most-attended key (the gold highlight).
type EmbedArgmax struct {
	Key    int     `json:"key"`
	Tok    string  `json:"tok"`
	Weight float64 `json:"weight"`
}

// EmbedProjection is the /embed view-model: all keys and queries projected into one stable
// PCA plane for the chosen text/layer/head. Query selection only changes the overlay,
// causal mask, and highlighted most-attended key. Nullable fields cover edge cases.
type EmbedProjection struct {
	Layer            int          `json:"layer"`
	Head             int          `json:"head"`
	Query            int          `json:"query"`
	QueryTok         string       `json:"query_tok"`
	Tokens           []string     `json:"tokens"`
	DHead            int          `json:"d_head"`
	Scale            float64      `json:"scale"`
	NLayers          int          `json:"n_layers"`
	NHeads           int          `json:"n_heads"`
	QNorm            float64      `json:"q_norm"`
	QueryPoint       XY           `json:"query_point"`
	Centroid         XY           `json:"centroid"`
	Points           []EmbedPoint `json:"points"`
	Queries          []EmbedQuery `json:"queries"`
	ArgmaxKey        EmbedArgmax  `json:"argmax_key"`
	VarianceCaptured *float64     `json:"variance_captured"`
	XAxisShare       *float64     `json:"x_axis_share"`
	Degenerate       bool         `json:"degenerate"`
	DegenerateReason *string      `json:"degenerate_reason"`
	Truncated        bool         `json:"truncated"`
}

// GenCacheRow is one token's entry in the KV cache: the K and V vectors computed once for
// that position (shown as compact signed fingerprints) plus their norms. Generated marks
// rows produced by decoding (vs. the original prompt).
type GenCacheRow struct {
	Key       int       `json:"key"`
	Tok       string    `json:"tok"`
	Generated bool      `json:"generated"`
	KCells    []float64 `json:"k_cells"`
	VCells    []float64 `json:"v_cells"`
	KNorm     float64   `json:"k_norm"`
	VNorm     float64   `json:"v_norm"`
}

// GenFrame is one decoding step: the new query at position Pos attends over the cache so far
// (Weights, length Pos+1), most strongly to ArgmaxKey, and predicts PredTok.
type GenFrame struct {
	Step      int       `json:"step"`
	Pos       int       `json:"pos"`
	QueryTok  string    `json:"query_tok"`
	Appended  bool      `json:"appended"`
	Weights   []float64 `json:"weights"`
	ArgmaxKey int       `json:"argmax_key"`
	PredTok   string    `json:"pred_tok"`
	PredP     float64   `json:"pred_p"`
	PredIsEot bool      `json:"pred_is_eot"`
}

// Generation is the /generate view-model: the cache built once during autoregressive decoding
// plus one frame per step, for the KV-cache animation. Layer/head select which slice is shown;
// the decoded sequence itself is layer/head-independent.
type Generation struct {
	Layer        int           `json:"layer"`
	Head         int           `json:"head"`
	NLayers      int           `json:"n_layers"`
	NHeads       int           `json:"n_heads"`
	DHead        int           `json:"d_head"`
	Scale        float64       `json:"scale"`
	PromptLen    int           `json:"prompt_len"`
	NGenerated   int           `json:"n_generated"`
	NTokens      int           `json:"n_tokens"`
	Tokens       []string      `json:"tokens"`
	TokenIDs     []int         `json:"token_ids"`
	Cache        []GenCacheRow `json:"cache"`
	Frames       []GenFrame    `json:"frames"`
	Truncated    bool          `json:"truncated"`
	Capped       bool          `json:"capped"`
	StoppedOnEot bool          `json:"stopped_on_eos"` // greedy decoding hit ⟨eot⟩ before the requested step count
}

// LensLayer is one stage of the logit-lens trajectory: the residual stream after one decoder
// block (or the embedding, Block = -1), read through ln_f + the tied unembedding. PredTok is the
// lens's own top-1 at this stage; FinalP/FinalRank track the model's eventual top-1 token here
// (how strongly the answer is already present); IsFinal marks where the lens locked onto it.
type LensLayer struct {
	Block     int     `json:"block"` // decoder block index; -1 = embedding stage
	Label     string  `json:"label"` // "emb" or "0".."n-1"
	IsEmbed   bool    `json:"is_embed"`
	PredTok   string  `json:"pred_tok"`
	PredID    int     `json:"pred_id"`
	PredP     float64 `json:"pred_p"`
	FinalP    float64 `json:"final_p"`
	FinalRank int     `json:"final_rank"`
	IsFinal   bool    `json:"is_final"`
}

// LogitLens is the /lens view-model: for one query position, the prediction read off the residual
// stream after every decoder block. Layer/head-independent (it is the whole residual stream), so
// it is cached by (text, query) and the layer/head pickers never re-run it.
type LogitLens struct {
	Query     int         `json:"query"`
	QueryTok  string      `json:"query_tok"`
	Tokens    []string    `json:"tokens"`
	NLayers   int         `json:"n_layers"`
	FinalTok  string      `json:"final_tok"`
	FinalID   int         `json:"final_id"`
	FinalP    float64     `json:"final_p"`
	Layers    []LensLayer `json:"layers"`
	Truncated bool        `json:"truncated"`
}

// Client talks to the inference service and caches deterministic results.
type Client struct {
	base  string
	http  *http.Client
	mu    sync.Mutex
	cache map[string]*Bundle
	attn  map[string]*AttnLayer
	qkv   map[string]*QKVMechanics
	embed map[string]*EmbedProjection
	gen   map[string]*Generation
	lens  map[string]*LogitLens
}

// New returns a client pointed at the inference service base URL (e.g. http://localhost:8000).
func New(base string) *Client {
	return &Client{
		base:  base,
		http:  &http.Client{Timeout: 30 * time.Second},
		cache: make(map[string]*Bundle),
		attn:  make(map[string]*AttnLayer),
		qkv:   make(map[string]*QKVMechanics),
		embed: make(map[string]*EmbedProjection),
		gen:   make(map[string]*Generation),
		lens:  make(map[string]*LogitLens),
	}
}

// Forward fetches (or returns cached) the base bundle for text.
func (c *Client) Forward(text string) (*Bundle, error) {
	c.mu.Lock()
	if b, ok := c.cache[text]; ok {
		c.mu.Unlock()
		return b, nil
	}
	c.mu.Unlock()

	var b Bundle
	if err := c.post("/forward", map[string]string{"text": text}, &b); err != nil {
		return nil, err
	}

	c.mu.Lock()
	c.cache[text] = &b
	c.mu.Unlock()
	return &b, nil
}

// Attn fetches (or returns cached) one layer's per-head attention. The full layer
// (all heads) comes in one call; the BFF slices the selected head for rendering, so
// the 12x12 head picker needs no extra round trips.
func (c *Client) Attn(text string, layer int) (*AttnLayer, error) {
	key := fmt.Sprintf("%d\x00%s", layer, text)
	c.mu.Lock()
	if a, ok := c.attn[key]; ok {
		c.mu.Unlock()
		return a, nil
	}
	c.mu.Unlock()

	var a AttnLayer
	if err := c.post("/attn", map[string]any{"text": text, "layer": layer}, &a); err != nil {
		return nil, err
	}

	c.mu.Lock()
	c.attn[key] = &a
	c.mu.Unlock()
	return &a, nil
}

// QKV fetches (or returns cached) the mechanism slice for one layer/head/query token.
func (c *Client) QKV(text string, layer, head, query int) (*QKVMechanics, error) {
	key := fmt.Sprintf("%d\x00%d\x00%d\x00%s", layer, head, query, text)
	c.mu.Lock()
	if q, ok := c.qkv[key]; ok {
		c.mu.Unlock()
		return q, nil
	}
	c.mu.Unlock()

	var q QKVMechanics
	if err := c.post("/qkv", map[string]any{
		"text":  text,
		"layer": layer,
		"head":  head,
		"query": query,
	}, &q); err != nil {
		return nil, err
	}

	c.mu.Lock()
	c.qkv[key] = &q
	c.mu.Unlock()
	return &q, nil
}

// Embed fetches (or returns cached) the stable Q/K map for one layer/head/query overlay.
func (c *Client) Embed(text string, layer, head, query int) (*EmbedProjection, error) {
	key := fmt.Sprintf("%d\x00%d\x00%d\x00%s", layer, head, query, text)
	c.mu.Lock()
	if e, ok := c.embed[key]; ok {
		c.mu.Unlock()
		return e, nil
	}
	c.mu.Unlock()

	var e EmbedProjection
	if err := c.post("/embed", map[string]any{
		"text":  text,
		"layer": layer,
		"head":  head,
		"query": query,
	}, &e); err != nil {
		return nil, err
	}

	c.mu.Lock()
	c.embed[key] = &e
	c.mu.Unlock()
	return &e, nil
}

// Generate fetches (or returns cached) the autoregressive KV-cache view for one layer/head.
// The decoded sequence is layer/head-independent (the inference service caches it), so
// switching layer/head only re-slices the cache and attention — it never re-decodes.
func (c *Client) Generate(text string, layer, head int) (*Generation, error) {
	key := fmt.Sprintf("%d\x00%d\x00%s", layer, head, text)
	c.mu.Lock()
	if g, ok := c.gen[key]; ok {
		c.mu.Unlock()
		return g, nil
	}
	c.mu.Unlock()

	var g Generation
	if err := c.post("/generate", map[string]any{
		"text":  text,
		"layer": layer,
		"head":  head,
	}, &g); err != nil {
		return nil, err
	}

	c.mu.Lock()
	c.gen[key] = &g
	c.mu.Unlock()
	return &g, nil
}

// Lens fetches (or returns cached) the logit-lens trajectory for one query position. It is
// layer/head-independent, so the cache key is just (query, text) and switching layer/head reuses it.
func (c *Client) Lens(text string, query int) (*LogitLens, error) {
	key := fmt.Sprintf("%d\x00%s", query, text)
	c.mu.Lock()
	if l, ok := c.lens[key]; ok {
		c.mu.Unlock()
		return l, nil
	}
	c.mu.Unlock()

	var l LogitLens
	if err := c.post("/lens", map[string]any{"text": text, "query": query}, &l); err != nil {
		return nil, err
	}

	c.mu.Lock()
	c.lens[key] = &l
	c.mu.Unlock()
	return &l, nil
}

func (c *Client) post(path string, body, out any) error {
	buf, err := json.Marshal(body)
	if err != nil {
		return err
	}
	resp, err := c.http.Post(c.base+path, "application/json", bytes.NewReader(buf))
	if err != nil {
		return fmt.Errorf("inference service unreachable: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("inference service returned %s", resp.Status)
	}
	return json.NewDecoder(resp.Body).Decode(out)
}
