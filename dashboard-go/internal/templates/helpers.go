package templates

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/keyvansilverio/quant-tree-turnover/dashboard-go/internal/store"
)

// DashboardView aggregates initial SSR state for the main quant terminal page.
type DashboardView struct {
	Summary          store.SummaryStats
	Opportunities    []store.OpportunityScore
	Trades           []store.TradeRecord
	Decisions        []store.DecisionTraceRow
	SelectedDecision *store.DecisionTraceRow
	ModelReport      *store.TrainingReport
	BacktestReport   *store.BacktestReport
	InitialChartJSON string
}

// FeatureKV is a sorted key/value pair for feature importance and GBDT contribution bars.
type FeatureKV struct {
	Name   string
	Value  float64
	Width  float64
	IsNeg  bool
}

func fmtMoney(v float64) string {
	if v < 0 {
		return fmt.Sprintf("-$%.2f", math.Abs(v))
	}
	return fmt.Sprintf("$%.2f", v)
}

func fmtSignedMoney(v float64) string {
	if v > 0 {
		return fmt.Sprintf("+$%.2f", v)
	}
	if v < 0 {
		return fmt.Sprintf("-$%.2f", math.Abs(v))
	}
	return "$0.00"
}

func fmtPct(v float64) string {
	return fmt.Sprintf("%.2f%%", v)
}

func fmtRatioPct(v float64) string {
	return fmt.Sprintf("%.1f%%", v*100.0)
}

func fmtOptFloat(p *float64, digits int) string {
	if p == nil {
		return "—"
	}
	return fmt.Sprintf("%.*f", digits, *p)
}

func fmtShortTime(iso string) string {
	if len(iso) >= 19 {
		return strings.ReplaceAll(iso[11:19], "T", " ")
	}
	return iso
}

func pnlClass(v float64) string {
	if v > 0 {
		return "pos"
	}
	if v < 0 {
		return "neg"
	}
	return ""
}

func scoreBarWidth(score float64, maxScore float64) string {
	if maxScore <= 0 || score <= 0 {
		return "0%"
	}
	pct := (score / maxScore) * 100.0
	if pct > 100 {
		pct = 100
	}
	if pct < 4 {
		pct = 4
	}
	return fmt.Sprintf("%.1f%%", pct)
}

func maxOppScore(opps []store.OpportunityScore) float64 {
	best := 0.0
	for _, o := range opps {
		if o.Score > best {
			best = o.Score
		}
	}
	if best <= 0 {
		return 1.0
	}
	return best
}

func sortedFeatures(m map[string]float64, limit int) []FeatureKV {
	if len(m) == 0 {
		return nil
	}
	items := make([]FeatureKV, 0, len(m))
	maxAbs := 0.0
	for k, v := range m {
		abs := math.Abs(v)
		if abs > maxAbs {
			maxAbs = abs
		}
		items = append(items, FeatureKV{
			Name:  k,
			Value: v,
			IsNeg: v < 0,
		})
	}
	sort.Slice(items, func(i, j int) bool {
		return math.Abs(items[i].Value) > math.Abs(items[j].Value)
	})
	if limit > 0 && len(items) > limit {
		items = items[:limit]
	}
	if maxAbs <= 0 {
		maxAbs = 1.0
	}
	for i := range items {
		w := (math.Abs(items[i].Value) / maxAbs) * 100.0
		if w < 5 {
			w = 5
		}
		items[i].Width = w
	}
	return items
}

func sortedRegimes(m map[string]store.RegimeMetrics) []store.RegimeMetrics {
	order := []string{"LOW_VOL", "NORMAL_VOL", "HIGH_VOL"}
	out := make([]store.RegimeMetrics, 0, len(m))
	seen := make(map[string]bool, len(m))
	for _, k := range order {
		if v, ok := m[k]; ok {
			out = append(out, v)
			seen[k] = true
		}
	}
	for k, v := range m {
		if !seen[k] {
			out = append(out, v)
		}
	}
	return out
}

func reliabilityPoints(bins []store.ReliabilityBin) string {
	if len(bins) == 0 {
		return ""
	}
	// SVG viewBox 0 0 320 180, plot area x=[34..304] (270px), y=[16..156] (140px)
	var pts []string
	for _, b := range bins {
		if b.Count <= 0 {
			continue
		}
		x := 34.0 + b.MeanPred*270.0
		y := 156.0 - b.EmpFreq*140.0
		pts = append(pts, fmt.Sprintf("%.1f,%.1f", x, y))
	}
	return strings.Join(pts, " ")
}

func binCX(b store.ReliabilityBin) string {
	return fmt.Sprintf("%.1f", 34.0+b.MeanPred*270.0)
}

func binCY(b store.ReliabilityBin) string {
	return fmt.Sprintf("%.1f", 156.0-b.EmpFreq*140.0)
}

func capBarWidth(sum store.SummaryStats) string {
	pct := sum.UtilizationPct
	if pct < 0 {
		pct = 0
	}
	if pct > 100 {
		pct = 100
	}
	return fmt.Sprintf("%.1f%%", pct)
}

func returnPct(sum store.SummaryStats) float64 {
	if sum.InitialCapital <= 0 {
		return 0
	}
	return (sum.RealizedPnL / sum.InitialCapital) * 100.0
}
