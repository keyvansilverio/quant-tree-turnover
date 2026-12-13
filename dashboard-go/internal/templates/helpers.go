package templates

import (
	"fmt"
	"math"
	"sort"
	"strings"

	"github.com/keyvansilverio/quant-tree-turnover/dashboard-go/internal/store"
)

// DashboardView aggregates initial SSR state for the full Quant Terminal.
type DashboardView struct {
	Summary          store.SummaryStats
	Opportunities    []store.OpportunityScore
	Trades           []store.TradeRecord
	Decisions        []store.DecisionTraceRow
	SelectedDecision *store.DecisionTraceRow
	ModelReport      *store.TrainingReport
	BacktestReport   *store.BacktestReport
	RegimeStats      map[string]store.RegimeTradeStat
	ChartSeries      store.ChartSeriesPayload
	InitialChartJSON string
}

// FeatureKV is a sorted key/value pair for feature importance and GBDT contribution bars.
type FeatureKV struct {
	Name  string
	Value float64
	Width float64
	IsNeg bool
}

// StrategyCardView drives one of the 4 rows in QTT STRATEGY ENGINE.
type StrategyCardView struct {
	Name      string
	Subtitle  string
	Status    string
	Metric    string
	IsPos     bool
	SparkPath string
	Color     string
}

// TickerAssetView summarizes one asset for the market ticker strip.
type TickerAssetView struct {
	Asset     string
	Short     string
	ProbUpPct float64
	BestScore float64
	Eligible  bool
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

func shortAsset(asset string) string {
	return strings.TrimSuffix(asset, "-USD")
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

func returnPct(sum store.SummaryStats) float64 {
	if sum.InitialCapital <= 0 {
		return 0
	}
	return (sum.RealizedPnL / sum.InitialCapital) * 100.0
}

func exposureBarWidth(tr store.TradeRecord, sum store.SummaryStats) string {
	base := sum.TotalEquity
	if base <= 0 {
		base = sum.InitialCapital
	}
	if base <= 0 {
		return "12%"
	}
	pct := (tr.TotalCost / base) * 100.0 * 3.5
	if pct > 100 {
		pct = 100
	}
	if pct < 8 {
		pct = 8
	}
	return fmt.Sprintf("%.1f%%", pct)
}

func tradeROE(tr store.TradeRecord) string {
	if tr.TotalCost <= 0 || tr.Status == "OPEN" {
		return "—"
	}
	return fmt.Sprintf("%+.1f%%", (tr.RealizedPnL/tr.TotalCost)*100.0)
}

func depthBarWidth(depth, maxDepth float64) string {
	if maxDepth <= 0 || depth <= 0 {
		return "10%"
	}
	pct := (depth / maxDepth) * 100.0
	if pct > 100 {
		pct = 100
	}
	if pct < 8 {
		pct = 8
	}
	return fmt.Sprintf("%.1f%%", pct)
}

// splitLadder splits opportunities into Crimson (DOWN / skipped asks) and Emerald (UP / eligible bids).
func splitLadder(opps []store.OpportunityScore) ([]store.OpportunityScore, []store.OpportunityScore, float64, float64, float64) {
	var asks []store.OpportunityScore
	var bids []store.OpportunityScore
	maxDepth := 1.0
	bestScore := 0.0
	avgSpread := 0.0

	for _, o := range opps {
		if o.AvailableDepthUSD > maxDepth {
			maxDepth = o.AvailableDepthUSD
		}
		if o.Score > bestScore {
			bestScore = o.Score
		}
		avgSpread += o.SpreadBps
		if o.Side == "DOWN" || !o.Eligible {
			asks = append(asks, o)
		} else {
			bids = append(bids, o)
		}
	}
	if len(opps) > 0 {
		avgSpread /= float64(len(opps))
	}
	if len(asks) > 7 {
		asks = asks[:7]
	}
	if len(bids) > 7 {
		bids = bids[:7]
	}
	return asks, bids, maxDepth, bestScore, avgSpread
}

func tickerAssets(opps []store.OpportunityScore) []TickerAssetView {
	byAsset := make(map[string]TickerAssetView)
	for _, o := range opps {
		cur, exists := byAsset[o.Asset]
		pUp := o.PWin * 100.0
		if o.Side == "DOWN" {
			pUp = (1.0 - o.PWin) * 100.0
		}
		if !exists || o.Score > cur.BestScore {
			byAsset[o.Asset] = TickerAssetView{
				Asset:     o.Asset,
				Short:     shortAsset(o.Asset),
				ProbUpPct: pUp,
				BestScore: o.Score,
				Eligible:  o.Eligible,
			}
		}
	}
	order := []string{"BTC-USD", "ETH-USD", "SOL-USD"}
	out := make([]TickerAssetView, 0, len(order))
	for _, a := range order {
		if v, ok := byAsset[a]; ok {
			out = append(out, v)
		} else {
			out = append(out, TickerAssetView{
				Asset:     a,
				Short:     shortAsset(a),
				ProbUpPct: 50.0,
				BestScore: 0.0,
			})
		}
	}
	return out
}

func buildStrategyCards(sum store.SummaryStats, modelRep *store.TrainingReport, regStats map[string]store.RegimeTradeStat) []StrategyCardView {
	sparks := map[string]string{
		"LOW_VOL":    "0,14 14,12 28,13 42,9 56,10 70,6 84,4",
		"NORMAL_VOL": "0,15 14,11 28,12 42,8 56,5 70,7 84,3",
		"HIGH_VOL":   "0,10 14,15 28,6 42,13 56,7 70,9 84,4",
		"ALLOC":      "0,16 14,13 28,10 42,11 56,6 70,4 84,2",
	}
	cards := make([]StrategyCardView, 0, 4)
	for _, reg := range []string{"LOW_VOL", "NORMAL_VOL", "HIGH_VOL"} {
		st := regStats[reg]
		brierStr := "—"
		if modelRep != nil {
			if rm, ok := modelRep.RegimeMetrics[reg]; ok {
				brierStr = fmt.Sprintf("Brier %.3f", rm.BrierScore)
			}
		}
		status := "READY"
		if sum.ActiveRegime == reg {
			status = "ACTIVE"
		}
		metric := fmtSignedMoney(st.TotalPnL)
		isPos := st.TotalPnL >= 0
		col := "#00f59b"
		if !isPos {
			col = "#ff3b6b"
		}
		cards = append(cards, StrategyCardView{
			Name:      "GBDT_" + reg,
			Subtitle:  fmt.Sprintf("%s · %d trades · %d sigs", brierStr, st.Trades, st.Signals),
			Status:    status,
			Metric:    metric,
			IsPos:     isPos,
			SparkPath: sparks[reg],
			Color:     col,
		})
	}
	cards = append(cards, StrategyCardView{
		Name:      "TURNOVER_ALLOC",
		Subtitle:  fmt.Sprintf("%.0f/hr · %.1f%% util · %d open", sum.EvalsPerHour, sum.UtilizationPct, sum.OpenPositionsCount),
		Status:    "ACTIVE",
		Metric:    fmt.Sprintf("%.2fx", sum.TurnoverMultiple),
		IsPos:     true,
		SparkPath: sparks["ALLOC"],
		Color:     "#38bdf8",
	})
	return cards
}

func recentFillsSlice(trades []store.TradeRecord, limit int) []store.TradeRecord {
	if len(trades) <= limit {
		return trades
	}
	return trades[:limit]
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
