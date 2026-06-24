// Package render wraps html/template for whole pages and htmx fragments.
// (templ is a planned Phase 1 upgrade; stdlib keeps the first build dependency-free.)
package render

import (
	"fmt"
	"html/template"
	"math"
	"net/http"
)

// Views holds parsed templates.
type Views struct {
	tpl *template.Template
}

// New parses every *.html under dir. Template names are the file base names plus any {{define}}d blocks.
func New(dir string) (*Views, error) {
	funcs := template.FuncMap{
		// pct renders a probability in [0,1] as a percentage string, e.g. 0.231 -> "23.1%".
		// Used both as a CSS width and as a label.
		"pct": func(p float64) string { return fmt.Sprintf("%.1f%%", p*100) },
		// projFill renders a signed projection-matrix bin. Positive and negative
		// weights use different hues; alpha carries magnitude. Returns template.CSS
		// so html/template trusts the rgba() value instead of blanking it to ZgotmplZ
		// (an rgba() function call does not pass the default CSS-value filter).
		"projFill": func(v float64) template.CSS {
			a := math.Min(1, math.Pow(math.Abs(v), 0.75))
			if v < 0 {
				return template.CSS(fmt.Sprintf("rgba(216,90,48,%.3f)", a))
			}
			return template.CSS(fmt.Sprintf("rgba(127,119,221,%.3f)", a))
		},
	}
	tpl, err := template.New("").Funcs(funcs).ParseGlob(dir + "/*.html")
	if err != nil {
		return nil, err
	}
	return &Views{tpl: tpl}, nil
}

// Page renders a full HTML document by template name.
func (v *Views) Page(w http.ResponseWriter, name string, data any) {
	v.exec(w, name, data)
}

// Fragment renders a named partial (for htmx swaps).
func (v *Views) Fragment(w http.ResponseWriter, name string, data any) {
	v.exec(w, name, data)
}

func (v *Views) exec(w http.ResponseWriter, name string, data any) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	if err := v.tpl.ExecuteTemplate(w, name, data); err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
	}
}
