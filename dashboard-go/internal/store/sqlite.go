package store

import (
	"context"
	"database/sql"
	"encoding/json"
	"errors"
	"fmt"
	"net/url"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	_ "modernc.org/sqlite"
)

// Store provides concurrency-safe read-only access to the SQLite WAL database written by qtt-bot.
type Store struct {
	dbPath string
}

// New creates a SQLite WAL Store reader targeting dbPath.
func New(dbPath string) *Store {
	return &Store{dbPath: dbPath}
}

func (s *Store) openRO(ctx context.Context) (*sql.DB, error) {
	if _, err := os.Stat(s.dbPath); err != nil {
		return nil, err
	}
	absPath, err := filepath.Abs(s.dbPath)
	if err != nil {
		absPath = s.dbPath
	}
	u := url.URL{
		Scheme: "file",
		Path:   absPath,
	}
	q := u.Query()
	q.Set("mode", "ro")
	q.Add("_pragma", "busy_timeout(5000)")
	q.Add("_pragma", "query_only(1)")
	u.RawQuery = q.Encode()

	db, err := sql.Open("sqlite", u.String())
	if err != nil {
		return nil, err
	}
	db.SetMaxOpenConns(1)
	if err := db.PingContext(ctx); err != nil {
		_ = db.Close()
		return nil, err
	}
	return db, nil
}

func isMissingTableOrDB(err error) bool {
	if err == nil {
		return false
	}
	if errors.Is(err, os.ErrNotExist) || errors.Is(err, sql.ErrNoRows) {
		return true
	}
	msg := err.Error()
	return strings.Contains(msg, "no such table") || strings.Contains(msg, "unable to open database file")
}

// HealthCheck verifies whether the SQLite WAL file can be queried.
func (s *Store) HealthCheck(ctx context.Context) error {
	db, err := s.openRO(ctx)
	if err != nil {
		return err
	}
	defer db.Close()

	var one int
	if err := db.QueryRowContext(ctx, "SELECT 1").Scan(&one); err != nil {
		return err
	}
	if one != 1 {
		return fmt.Errorf("unexpected healthcheck result: %d", one)
	}
	return nil
}

func (s *Store) getLatestCapitalState(ctx context.Context, db *sql.DB) (*CapitalState, error) {
	var payload string
	err := db.QueryRowContext(ctx, "SELECT payload FROM equity_snapshots ORDER BY id DESC LIMIT 1").Scan(&payload)
	if err != nil {
		if isMissingTableOrDB(err) {
			return nil, nil
		}
		return nil, err
	}
	var capState CapitalState
	if err := json.Unmarshal([]byte(payload), &capState); err != nil {
		return nil, err
	}
	return &capState, nil
}

// GetEquityHistory returns up to limit CapitalState snapshots in chronological order.
func (s *Store) GetEquityHistory(ctx context.Context, limit int) ([]CapitalState, error) {
	if limit < 1 {
		limit = 300
	}
	if limit > 5000 {
		limit = 5000
	}
	db, err := s.openRO(ctx)
	if err != nil {
		if isMissingTableOrDB(err) {
			return []CapitalState{}, nil
		}
		return nil, err
	}
	defer db.Close()

	rows, err := db.QueryContext(ctx, "SELECT payload FROM equity_snapshots ORDER BY id DESC LIMIT ?", limit)
	if err != nil {
		if isMissingTableOrDB(err) {
			return []CapitalState{}, nil
		}
		return nil, err
	}
	defer rows.Close()

	var rev []CapitalState
	for rows.Next() {
		var payload string
		if err := rows.Scan(&payload); err != nil {
			return nil, err
		}
		var item CapitalState
		if err := json.Unmarshal([]byte(payload), &item); err != nil {
			continue
		}
		rev = append(rev, item)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	for i, j := 0, len(rev)-1; i < j; i, j = i+1, j-1 {
		rev[i], rev[j] = rev[j], rev[i]
	}
	if rev == nil {
		return []CapitalState{}, nil
	}
	return rev, nil
}

// GetTrades queries open/settled trades filtered optionally by status and asset, newest first.
func (s *Store) GetTrades(ctx context.Context, status, asset string, limit int) ([]TradeRecord, error) {
	if limit < 1 {
		limit = 100
	}
	if limit > 2000 {
		limit = 2000
	}
	db, err := s.openRO(ctx)
	if err != nil {
		if isMissingTableOrDB(err) {
			return []TradeRecord{}, nil
		}
		return nil, err
	}
	defer db.Close()

	status = strings.TrimSpace(status)
	asset = strings.TrimSpace(asset)

	var rows *sql.Rows
	switch {
	case status != "" && asset != "":
		rows, err = db.QueryContext(
			ctx,
			"SELECT payload FROM trades WHERE status = ? AND asset = ? ORDER BY entry_time DESC LIMIT ?",
			status, asset, limit,
		)
	case status != "":
		rows, err = db.QueryContext(
			ctx,
			"SELECT payload FROM trades WHERE status = ? ORDER BY entry_time DESC LIMIT ?",
			status, limit,
		)
	case asset != "":
		rows, err = db.QueryContext(
			ctx,
			"SELECT payload FROM trades WHERE asset = ? ORDER BY entry_time DESC LIMIT ?",
			asset, limit,
		)
	default:
		rows, err = db.QueryContext(
			ctx,
			"SELECT payload FROM trades ORDER BY entry_time DESC LIMIT ?",
			limit,
		)
	}
	if err != nil {
		if isMissingTableOrDB(err) {
			return []TradeRecord{}, nil
		}
		return nil, err
	}
	defer rows.Close()

	trades := make([]TradeRecord, 0)
	for rows.Next() {
		var payload string
		if err := rows.Scan(&payload); err != nil {
			return nil, err
		}
		var t TradeRecord
		if err := json.Unmarshal([]byte(payload), &t); err != nil {
			continue
		}
		trades = append(trades, t)
	}
	return trades, rows.Err()
}

func computeSelectedScore(trace *DecisionTrace) float64 {
	if trace.SelectedSide != nil {
		switch *trace.SelectedSide {
		case "UP":
			return trace.OpportunityUp.Score
		case "DOWN":
			return trace.OpportunityDown.Score
		}
	}
	if trace.OpportunityUp.Score >= trace.OpportunityDown.Score {
		return trace.OpportunityUp.Score
	}
	return trace.OpportunityDown.Score
}

// GetRecentDecisions returns the latest DecisionTrace rows with their SQLite IDs, newest first.
func (s *Store) GetRecentDecisions(ctx context.Context, limit int) ([]DecisionTraceRow, error) {
	if limit < 1 {
		limit = 50
	}
	if limit > 1000 {
		limit = 1000
	}
	db, err := s.openRO(ctx)
	if err != nil {
		if isMissingTableOrDB(err) {
			return []DecisionTraceRow{}, nil
		}
		return nil, err
	}
	defer db.Close()

	rows, err := db.QueryContext(ctx, "SELECT id, payload FROM decisions ORDER BY id DESC LIMIT ?", limit)
	if err != nil {
		if isMissingTableOrDB(err) {
			return []DecisionTraceRow{}, nil
		}
		return nil, err
	}
	defer rows.Close()

	result := make([]DecisionTraceRow, 0)
	for rows.Next() {
		var id int64
		var payload string
		if err := rows.Scan(&id, &payload); err != nil {
			return nil, err
		}
		var trace DecisionTrace
		if err := json.Unmarshal([]byte(payload), &trace); err != nil {
			continue
		}
		result = append(result, DecisionTraceRow{
			ID:            id,
			DecisionTrace: trace,
			SelectedScore: computeSelectedScore(&trace),
		})
	}
	return result, rows.Err()
}

// GetDecisionByID returns one DecisionTraceRow by primary key ID, or nil if not found.
func (s *Store) GetDecisionByID(ctx context.Context, id int64) (*DecisionTraceRow, error) {
	db, err := s.openRO(ctx)
	if err != nil {
		if isMissingTableOrDB(err) {
			return nil, nil
		}
		return nil, err
	}
	defer db.Close()

	var payload string
	err = db.QueryRowContext(ctx, "SELECT payload FROM decisions WHERE id = ?", id).Scan(&payload)
	if err != nil {
		if isMissingTableOrDB(err) {
			return nil, nil
		}
		return nil, err
	}
	var trace DecisionTrace
	if err := json.Unmarshal([]byte(payload), &trace); err != nil {
		return nil, err
	}
	return &DecisionTraceRow{
		ID:            id,
		DecisionTrace: trace,
		SelectedScore: computeSelectedScore(&trace),
	}, nil
}

// GetLatestOpportunities returns ranked opportunities from the latest decision cycle.
func (s *Store) GetLatestOpportunities(ctx context.Context) ([]OpportunityScore, error) {
	db, err := s.openRO(ctx)
	if err != nil {
		if isMissingTableOrDB(err) {
			return []OpportunityScore{}, nil
		}
		return nil, err
	}
	defer db.Close()

	var latestCycle int64
	err = db.QueryRowContext(ctx, "SELECT cycle_id FROM decisions ORDER BY id DESC LIMIT 1").Scan(&latestCycle)
	if err != nil {
		if isMissingTableOrDB(err) {
			return []OpportunityScore{}, nil
		}
		return nil, err
	}

	rows, err := db.QueryContext(ctx, "SELECT payload FROM decisions WHERE cycle_id = ? ORDER BY id ASC", latestCycle)
	if err != nil {
		if isMissingTableOrDB(err) {
			return []OpportunityScore{}, nil
		}
		return nil, err
	}
	defer rows.Close()

	opps := make([]OpportunityScore, 0)
	for rows.Next() {
		var payload string
		if err := rows.Scan(&payload); err != nil {
			return nil, err
		}
		var trace DecisionTrace
		if err := json.Unmarshal([]byte(payload), &trace); err != nil {
			continue
		}
		var chosen OpportunityScore
		if trace.SelectedSide != nil && *trace.SelectedSide == "UP" {
			chosen = trace.OpportunityUp
		} else if trace.SelectedSide != nil && *trace.SelectedSide == "DOWN" {
			chosen = trace.OpportunityDown
		} else {
			up := trace.OpportunityUp
			down := trace.OpportunityDown
			switch {
			case up.Eligible && !down.Eligible:
				chosen = up
			case down.Eligible && !up.Eligible:
				chosen = down
			case up.Score >= down.Score:
				chosen = up
			default:
				chosen = down
			}
		}
		opps = append(opps, chosen)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}

	sort.SliceStable(opps, func(i, j int) bool {
		if opps[i].Eligible != opps[j].Eligible {
			return opps[i].Eligible
		}
		return opps[i].Score > opps[j].Score
	})
	return opps, nil
}

// GetLatestModelReport returns the latest TrainingReport or nil.
func (s *Store) GetLatestModelReport(ctx context.Context) (*TrainingReport, error) {
	db, err := s.openRO(ctx)
	if err != nil {
		if isMissingTableOrDB(err) {
			return nil, nil
		}
		return nil, err
	}
	defer db.Close()

	var payload string
	err = db.QueryRowContext(ctx, "SELECT payload FROM model_reports ORDER BY id DESC LIMIT 1").Scan(&payload)
	if err != nil {
		if isMissingTableOrDB(err) {
			return nil, nil
		}
		return nil, err
	}
	var report TrainingReport
	if err := json.Unmarshal([]byte(payload), &report); err != nil {
		return nil, err
	}
	return &report, nil
}

// GetLatestBacktestReport returns the latest BacktestReport or nil.
func (s *Store) GetLatestBacktestReport(ctx context.Context) (*BacktestReport, error) {
	db, err := s.openRO(ctx)
	if err != nil {
		if isMissingTableOrDB(err) {
			return nil, nil
		}
		return nil, err
	}
	defer db.Close()

	var payload string
	err = db.QueryRowContext(ctx, "SELECT payload FROM backtest_runs ORDER BY rowid DESC LIMIT 1").Scan(&payload)
	if err != nil {
		if isMissingTableOrDB(err) {
			return nil, nil
		}
		return nil, err
	}
	var report BacktestReport
	if err := json.Unmarshal([]byte(payload), &report); err != nil {
		return nil, err
	}
	return &report, nil
}

// GetSummary aggregates live capital, trade performance, active regime, and model calibration metrics.
func (s *Store) GetSummary(ctx context.Context, defaultEvalsPerHour float64) (SummaryStats, error) {
	if defaultEvalsPerHour <= 0 {
		defaultEvalsPerHour = 120.0
	}
	out := SummaryStats{
		Timestamp:    time.Now().UTC().Format(time.RFC3339),
		EvalsPerHour: defaultEvalsPerHour,
		ActiveRegime: "NORMAL_VOL",
	}

	db, err := s.openRO(ctx)
	if err != nil {
		if isMissingTableOrDB(err) {
			return out, nil
		}
		return out, err
	}
	defer db.Close()

	if capState, err := s.getLatestCapitalState(ctx, db); err == nil && capState != nil {
		out.Timestamp = capState.Timestamp
		out.InitialCapital = capState.InitialCapital
		out.TotalEquity = capState.TotalEquity
		out.FreeCapital = capState.FreeCapital
		out.LockedCapital = capState.LockedCapital
		out.RealizedPnL = capState.RealizedPnL
		out.UtilizationPct = capState.UtilizationPct
		out.CumulativeVolumeDeployed = capState.CumulativeVolumeDeployed
		out.TurnoverMultiple = capState.TurnoverMultiple
		out.OpenPositionsCount = capState.OpenPositionsCount
	}

	var regime string
	if err := db.QueryRowContext(ctx, "SELECT regime FROM decisions ORDER BY id DESC LIMIT 1").Scan(&regime); err == nil && regime != "" {
		out.ActiveRegime = regime
	}

	var modelPayload string
	if err := db.QueryRowContext(ctx, "SELECT payload FROM model_reports ORDER BY id DESC LIMIT 1").Scan(&modelPayload); err == nil {
		var tr TrainingReport
		if json.Unmarshal([]byte(modelPayload), &tr) == nil {
			brier := tr.CalibratedBrier
			ece := tr.CalibratedECE
			out.ModelBrier = &brier
			out.ModelECE = &ece
		}
	}

	var btPayload string
	if err := db.QueryRowContext(ctx, "SELECT payload FROM backtest_runs ORDER BY rowid DESC LIMIT 1").Scan(&btPayload); err == nil {
		var bt BacktestReport
		if json.Unmarshal([]byte(btPayload), &bt) == nil && bt.EvalsPerHour > 0 {
			out.EvalsPerHour = bt.EvalsPerHour
		}
	}

	var totalTrades, settledTrades, wins sql.NullInt64
	var avgPnL sql.NullFloat64
	err = db.QueryRowContext(ctx, `
		SELECT
			COUNT(*) AS total_trades,
			COALESCE(SUM(CASE WHEN status = 'SETTLED' THEN 1 ELSE 0 END), 0) AS settled_trades,
			COALESCE(SUM(CASE WHEN status = 'SETTLED' AND outcome = 'WIN' THEN 1 ELSE 0 END), 0) AS wins,
			AVG(CASE WHEN status = 'SETTLED' THEN realized_pnl END) AS avg_trade_pnl
		FROM trades
	`).Scan(&totalTrades, &settledTrades, &wins, &avgPnL)
	if err == nil {
		out.TotalTrades = int(totalTrades.Int64)
		out.SettledTrades = int(settledTrades.Int64)
		out.Wins = int(wins.Int64)
		if out.SettledTrades > out.Wins {
			out.Losses = out.SettledTrades - out.Wins
		}
		if out.SettledTrades > 0 {
			out.WinRate = float64(out.Wins) / float64(out.SettledTrades)
		}
		if avgPnL.Valid {
			out.AvgTradePnL = avgPnL.Float64
		}
	}

	return out, nil
}

// GetRegimeTradeStats aggregates trade count, win rate, and realized PnL per volatility regime.
func (s *Store) GetRegimeTradeStats(ctx context.Context) (map[string]RegimeTradeStat, error) {
	stats := map[string]RegimeTradeStat{
		"LOW_VOL":    {Regime: "LOW_VOL"},
		"NORMAL_VOL": {Regime: "NORMAL_VOL"},
		"HIGH_VOL":   {Regime: "HIGH_VOL"},
	}
	db, err := s.openRO(ctx)
	if err != nil {
		if isMissingTableOrDB(err) {
			return stats, nil
		}
		return stats, err
	}
	defer db.Close()

	rows, err := db.QueryContext(ctx, "SELECT payload FROM trades ORDER BY entry_time DESC LIMIT 1000")
	if err == nil {
		defer rows.Close()
		scoreSums := make(map[string]float64)
		for rows.Next() {
			var payload string
			if rows.Scan(&payload) != nil {
				continue
			}
			var tr TradeRecord
			if json.Unmarshal([]byte(payload), &tr) != nil {
				continue
			}
			st := stats[tr.Regime]
			st.Regime = tr.Regime
			st.Trades++
			scoreSums[tr.Regime] += tr.ScoreAtEntry
			if tr.Status == "SETTLED" {
				st.Settled++
				st.TotalPnL += tr.RealizedPnL
				if tr.Outcome != nil && *tr.Outcome == "WIN" {
					st.Wins++
				}
			}
			stats[tr.Regime] = st
		}
		for k, st := range stats {
			if st.Trades > 0 {
				st.AvgScore = scoreSums[k] / float64(st.Trades)
			}
			if st.Settled > 0 {
				st.WinRate = float64(st.Wins) / float64(st.Settled)
			}
			stats[k] = st
		}
	}

	dRows, dErr := db.QueryContext(ctx, "SELECT regime, COUNT(*) FROM decisions GROUP BY regime")
	if dErr == nil {
		defer dRows.Close()
		for dRows.Next() {
			var reg string
			var cnt int
			if dRows.Scan(&reg, &cnt) == nil {
				st := stats[reg]
				st.Regime = reg
				st.Signals = cnt
				stats[reg] = st
			}
		}
	}
	return stats, nil
}

func parseUnixSec(iso string) int64 {
	if t, err := time.Parse(time.RFC3339Nano, iso); err == nil {
		return t.Unix()
	}
	if t, err := time.Parse(time.RFC3339, iso); err == nil {
		return t.Unix()
	}
	return time.Now().UTC().Unix()
}

func computeOverlays(candles []CandlePoint, volumes []VolumePoint) ([]LinePoint, []LinePoint) {
	vwap := make([]LinePoint, 0, len(candles))
	ema := make([]LinePoint, 0, len(candles))
	if len(candles) == 0 {
		return vwap, ema
	}
	cumPV := 0.0
	cumV := 0.0
	k := 2.0 / (20.0 + 1.0)
	emaVal := candles[0].Close

	for i, c := range candles {
		typical := (c.High + c.Low + c.Close) / 3.0
		vol := 1.0
		if i < len(volumes) && volumes[i].Value > 0 {
			vol = volumes[i].Value
		}
		cumPV += typical * vol
		cumV += vol
		if cumV > 0 {
			vwap = append(vwap, LinePoint{Time: c.Time, Value: cumPV / cumV})
		}
		if i == 0 {
			emaVal = c.Close
		} else {
			emaVal = c.Close*k + emaVal*(1.0-k)
		}
		ema = append(ema, LinePoint{Time: c.Time, Value: emaVal})
	}
	return vwap, ema
}

func buildTradeMarkers(trades []TradeRecord, filterAsset string) []ChartMarker {
	markers := make([]ChartMarker, 0, len(trades))
	for i := len(trades) - 1; i >= 0; i-- {
		tr := trades[i]
		if filterAsset != "" && tr.Asset != filterAsset {
			continue
		}
		ts := parseUnixSec(tr.EntryTime)
		if tr.Status == "SETTLED" && tr.SettledAt != nil && *tr.SettledAt != "" {
			ts = parseUnixSec(*tr.SettledAt)
		}
		assetShort := strings.TrimSuffix(tr.Asset, "-USD")
		if tr.Status == "SETTLED" {
			won := tr.Outcome != nil && *tr.Outcome == "WIN"
			color := "#ff3b6b"
			pos := "aboveBar"
			shape := "arrowDown"
			if won {
				color = "#00f59b"
				pos = "belowBar"
				shape = "arrowUp"
			}
			sign := ""
			if tr.RealizedPnL >= 0 {
				sign = "+"
			}
			markers = append(markers, ChartMarker{
				Time:     ts,
				Position: pos,
				Color:    color,
				Shape:    shape,
				Text:     fmt.Sprintf("%s %s%+.0f", assetShort, sign, tr.RealizedPnL),
			})
		} else {
			isUp := tr.Side == "UP"
			color := "#00f59b"
			pos := "belowBar"
			shape := "arrowUp"
			if !isUp {
				color = "#ff3b6b"
				pos = "aboveBar"
				shape = "arrowDown"
			}
			markers = append(markers, ChartMarker{
				Time:     ts,
				Position: pos,
				Color:    color,
				Shape:    shape,
				Text:     fmt.Sprintf("BUY %s $%.0f", assetShort, tr.TotalCost),
			})
		}
	}
	sort.SliceStable(markers, func(i, j int) bool { return markers[i].Time < markers[j].Time })
	if len(markers) > 36 {
		markers = markers[len(markers)-36:]
	}
	return markers
}

// GetChartSeries builds OHLC, VWAP, EMA20, Volume, and trade markers for EQUITY or a given asset.
func (s *Store) GetChartSeries(ctx context.Context, tab string, limit int) (ChartSeriesPayload, error) {
	if tab == "" {
		tab = "EQUITY"
	}
	if limit < 10 {
		limit = 240
	}
	out := ChartSeriesPayload{
		Tab:            tab,
		Candles:        []CandlePoint{},
		VWAP:           []LinePoint{},
		EMA20:          []LinePoint{},
		Volume:         []VolumePoint{},
		Markers:        []ChartMarker{},
		SessionCurve:   []LinePoint{},
		InitialCapital: 10000.0,
	}

	history, err := s.GetEquityHistory(ctx, limit)
	if err != nil {
		return out, err
	}
	trades, _ := s.GetTrades(ctx, "", "", 80)

	seenSess := make(map[int64]int)
	for _, st := range history {
		if st.InitialCapital > 0 {
			out.InitialCapital = st.InitialCapital
		}
		t := parseUnixSec(st.Timestamp)
		pt := LinePoint{Time: t, Value: st.TotalEquity}
		if idx, exists := seenSess[t]; exists {
			out.SessionCurve[idx] = pt
		} else {
			seenSess[t] = len(out.SessionCurve)
			out.SessionCurve = append(out.SessionCurve, pt)
		}
	}

	if tab == "EQUITY" {
		if len(history) == 0 {
			return out, nil
		}
		prevClose := history[0].TotalEquity
		prevVol := 0.0
		seen := make(map[int64]int)
		for i, st := range history {
			t := parseUnixSec(st.Timestamp)
			o := prevClose
			c := st.TotalEquity
			if i == 0 && st.InitialCapital > 0 {
				o = st.InitialCapital
			}
			hi := o
			if c > hi {
				hi = c
			}
			lo := o
			if c < lo {
				lo = c
			}
			pad := (hi - lo) * 0.15
			if pad < 1.5 {
				pad = 1.5
			}
			bar := CandlePoint{
				Time:  t,
				Open:  o,
				High:  hi + pad,
				Low:   lo - pad,
				Close: c,
			}
			deltaVol := st.CumulativeVolumeDeployed - prevVol
			if deltaVol < 0 {
				deltaVol = st.LockedCapital * 0.1
			}
			if deltaVol < 5 {
				deltaVol = 5 + st.UtilizationPct
			}
			col := "rgba(0, 245, 155, 0.45)"
			if c < o {
				col = "rgba(255, 59, 107, 0.45)"
			}
			vBar := VolumePoint{Time: t, Value: deltaVol, Color: col}

			if idx, exists := seen[t]; exists {
				out.Candles[idx] = bar
				out.Volume[idx] = vBar
			} else {
				seen[t] = len(out.Candles)
				out.Candles = append(out.Candles, bar)
				out.Volume = append(out.Volume, vBar)
			}
			prevClose = c
			prevVol = st.CumulativeVolumeDeployed
		}
		out.Markers = buildTradeMarkers(trades, "")
	} else {
		// Asset-specific implied probability & order-book series from decisions
		db, err := s.openRO(ctx)
		if err == nil {
			defer db.Close()
			rows, qErr := db.QueryContext(
				ctx,
				"SELECT payload FROM decisions WHERE asset = ? ORDER BY id DESC LIMIT ?",
				tab, limit*2,
			)
			if qErr == nil {
				defer rows.Close()
				var traces []DecisionTrace
				for rows.Next() {
					var p string
					if rows.Scan(&p) == nil {
						var tr DecisionTrace
						if json.Unmarshal([]byte(p), &tr) == nil {
							traces = append(traces, tr)
						}
					}
				}
				// Reverse to chronological order and group by timestamp
				seen := make(map[int64]int)
				prevClose := 50.0
				for i := len(traces) - 1; i >= 0; i-- {
					tr := traces[i]
					t := parseUnixSec(tr.Timestamp)
					probPct := tr.Prediction.PUp * 100.0
					depthVal := tr.OpportunityUp.AvailableDepthUSD + tr.OpportunityDown.AvailableDepthUSD
					if depthVal <= 0 {
						depthVal = 100.0
					}
					if idx, exists := seen[t]; exists {
						c := out.Candles[idx]
						if probPct > c.High {
							c.High = probPct
						}
						if probPct < c.Low {
							c.Low = probPct
						}
						c.Close = probPct
						if c.Close < c.Open {
							out.Volume[idx].Color = "rgba(255, 59, 107, 0.45)"
						} else {
							out.Volume[idx].Color = "rgba(0, 245, 155, 0.45)"
						}
						out.Volume[idx].Value += depthVal * 0.25
						out.Candles[idx] = c
						prevClose = probPct
					} else {
						o := prevClose
						if len(out.Candles) == 0 {
							o = probPct
						}
						hi := o
						if probPct > hi {
							hi = probPct
						}
						lo := o
						if probPct < lo {
							lo = probPct
						}
						col := "rgba(0, 245, 155, 0.45)"
						if probPct < o {
							col = "rgba(255, 59, 107, 0.45)"
						}
						seen[t] = len(out.Candles)
						out.Candles = append(out.Candles, CandlePoint{
							Time:  t,
							Open:  o,
							High:  hi + 0.35,
							Low:   lo - 0.35,
							Close: probPct,
						})
						out.Volume = append(out.Volume, VolumePoint{
							Time:  t,
							Value: depthVal * 0.25,
							Color: col,
						})
						prevClose = probPct
					}
				}
			}
		}
		out.Markers = buildTradeMarkers(trades, tab)
	}

	if len(out.Candles) > 0 {
		out.VWAP, out.EMA20 = computeOverlays(out.Candles, out.Volume)
		out.OpenVal = out.Candles[0].Open
		out.LastPrice = out.Candles[len(out.Candles)-1].Close
		out.HighVal = out.Candles[0].High
		out.LowVal = out.Candles[0].Low
		for i, c := range out.Candles {
			if c.High > out.HighVal {
				out.HighVal = c.High
			}
			if c.Low < out.LowVal {
				out.LowVal = c.Low
			}
			if i < len(out.Volume) {
				out.VolumeSum += out.Volume[i].Value
			}
		}
		base := out.InitialCapital
		if tab != "EQUITY" {
			base = out.OpenVal
		}
		if base > 0 {
			out.ChangePct = ((out.LastPrice - base) / base) * 100.0
		}
	}
	return out, nil
}
