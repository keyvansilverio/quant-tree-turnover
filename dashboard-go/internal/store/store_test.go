package store

import (
	"context"
	"database/sql"
	"path/filepath"
	"testing"

	_ "modernc.org/sqlite"
)

func seedTestDB(t *testing.T) string {
	t.Helper()
	dbPath := filepath.Join(t.TempDir(), "qtt_test.db")
	db, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatalf("open sqlite: %v", err)
	}
	defer db.Close()

	_, err = db.Exec(`
		PRAGMA journal_mode=WAL;
		CREATE TABLE equity_snapshots (
			id INTEGER PRIMARY KEY AUTOINCREMENT,
			timestamp TEXT NOT NULL,
			total_equity REAL NOT NULL,
			free_capital REAL NOT NULL,
			locked_capital REAL NOT NULL,
			realized_pnl REAL NOT NULL,
			utilization_pct REAL NOT NULL,
			turnover_multiple REAL NOT NULL,
			open_positions_count INTEGER NOT NULL,
			payload TEXT NOT NULL
		);
		CREATE TABLE trades (
			trade_id TEXT PRIMARY KEY,
			market_id TEXT NOT NULL,
			asset TEXT NOT NULL,
			side TEXT NOT NULL,
			status TEXT NOT NULL,
			entry_time TEXT NOT NULL,
			settled_at TEXT,
			outcome TEXT,
			realized_pnl REAL NOT NULL,
			payload TEXT NOT NULL
		);
		CREATE TABLE decisions (
			id INTEGER PRIMARY KEY AUTOINCREMENT,
			cycle_id INTEGER NOT NULL,
			timestamp TEXT NOT NULL,
			market_id TEXT NOT NULL,
			asset TEXT NOT NULL,
			regime TEXT NOT NULL,
			selected_side TEXT,
			payload TEXT NOT NULL
		);
		CREATE TABLE backtest_runs (
			run_id TEXT PRIMARY KEY,
			completed_at TEXT NOT NULL,
			payload TEXT NOT NULL
		);
		CREATE TABLE model_reports (
			id INTEGER PRIMARY KEY AUTOINCREMENT,
			trained_at TEXT NOT NULL,
			payload TEXT NOT NULL
		);
	`)
	if err != nil {
		t.Fatalf("create schema: %v", err)
	}

	_, err = db.Exec(`
		INSERT INTO equity_snapshots (timestamp, total_equity, free_capital, locked_capital, realized_pnl, utilization_pct, turnover_multiple, open_positions_count, payload)
		VALUES
		('2026-01-01T00:00:00Z', 10000.0, 9500.0, 500.0, 0.0, 5.0, 0.05, 1,
		 '{"timestamp":"2026-01-01T00:00:00Z","initial_capital":10000.0,"free_capital":9500.0,"locked_capital":500.0,"realized_pnl":0.0,"total_equity":10000.0,"utilization_pct":5.0,"cumulative_volume_deployed":500.0,"turnover_multiple":0.05,"open_positions_count":1}'),
		('2026-01-01T00:05:00Z', 10240.0, 9840.0, 400.0, 240.0, 3.9, 0.14, 1,
		 '{"timestamp":"2026-01-01T00:05:00Z","initial_capital":10000.0,"free_capital":9840.0,"locked_capital":400.0,"realized_pnl":240.0,"total_equity":10240.0,"utilization_pct":3.9,"cumulative_volume_deployed":1400.0,"turnover_multiple":0.14,"open_positions_count":1}');

		INSERT INTO trades (trade_id, market_id, asset, side, status, entry_time, settled_at, outcome, realized_pnl, payload)
		VALUES
		('tr-1', 'BTC-300s-1', 'BTC-USD', 'UP', 'SETTLED', '2026-01-01T00:00:00Z', '2026-01-01T00:05:05Z', 'WIN', 240.0,
		 '{"trade_id":"tr-1","market_id":"BTC-300s-1","asset":"BTC-USD","side":"UP","entry_time":"2026-01-01T00:00:00Z","close_time":"2026-01-01T00:05:00Z","settlement_time":"2026-01-01T00:05:05Z","entry_price":0.50,"entry_cost_per_share":0.5075,"shares":985.22,"total_cost":500.0,"payoff_per_share":1.0,"predicted_prob":0.66,"score_at_entry":3.2,"regime":"LOW_VOL","status":"SETTLED","outcome":"WIN","payout":740.0,"realized_pnl":240.0,"settled_at":"2026-01-01T00:05:05Z"}'),
		('tr-2', 'SOL-900s-2', 'SOL-USD', 'DOWN', 'OPEN', '2026-01-01T00:05:00Z', NULL, NULL, 0.0,
		 '{"trade_id":"tr-2","market_id":"SOL-900s-2","asset":"SOL-USD","side":"DOWN","entry_time":"2026-01-01T00:05:00Z","close_time":"2026-01-01T00:20:00Z","settlement_time":"2026-01-01T00:20:05Z","entry_price":0.48,"entry_cost_per_share":0.4872,"shares":821.0,"total_cost":400.0,"payoff_per_share":1.0,"predicted_prob":0.61,"score_at_entry":1.4,"regime":"NORMAL_VOL","status":"OPEN","outcome":null,"payout":0.0,"realized_pnl":0.0,"settled_at":null}');

		INSERT INTO decisions (cycle_id, timestamp, market_id, asset, regime, selected_side, payload)
		VALUES
		(5, '2026-01-01T00:05:00Z', 'SOL-900s-2', 'SOL-USD', 'NORMAL_VOL', 'DOWN',
		 '{"cycle_id":5,"timestamp":"2026-01-01T00:05:00Z","market_id":"SOL-900s-2","asset":"SOL-USD","regime":"NORMAL_VOL","prediction":{"market_id":"SOL-900s-2","timestamp":"2026-01-01T00:05:00Z","regime":"NORMAL_VOL","f0":-0.07,"eta":0.08,"tree_sum":-2.1,"raw_log_odds":-0.238,"raw_p_up":0.44,"p_up":0.39,"p_down":0.61,"calibration_method":"platt","top_features":{"bs_moneyness_z":-0.21,"order_book_imbalance_l1":-0.14}},"opportunity_up":{"market_id":"SOL-900s-2","asset":"SOL-USD","side":"UP","p_win":0.39,"payoff":1.0,"entry_price":0.52,"entry_cost":0.5278,"tau_hours":0.25,"edge":-0.1378,"score":-1.04,"regime":"NORMAL_VOL","eligible":false,"skip_reason":"negative_edge","available_depth_usd":1200,"spread_bps":110,"time_remaining_sec":895},"opportunity_down":{"market_id":"SOL-900s-2","asset":"SOL-USD","side":"DOWN","p_win":0.61,"payoff":1.0,"entry_price":0.48,"entry_cost":0.4872,"tau_hours":0.25,"edge":0.1228,"score":1.008,"regime":"NORMAL_VOL","eligible":true,"skip_reason":null,"available_depth_usd":1400,"spread_bps":95,"time_remaining_sec":895},"selected_side":"DOWN","allocation":{"opportunity":{"market_id":"SOL-900s-2","asset":"SOL-USD","side":"DOWN","p_win":0.61,"payoff":1.0,"entry_price":0.48,"entry_cost":0.4872,"tau_hours":0.25,"edge":0.1228,"score":1.008,"regime":"NORMAL_VOL","eligible":true},"allocated_usd":400.0,"shares":821.0,"kelly_fraction":0.06,"status":"TAKEN","reason":"allocated"},"capital_after":{"timestamp":"2026-01-01T00:05:00Z","initial_capital":10000.0,"free_capital":9840.0,"locked_capital":400.0,"realized_pnl":240.0,"total_equity":10240.0,"utilization_pct":3.9,"cumulative_volume_deployed":1400.0,"turnover_multiple":0.14,"open_positions_count":1}}');

		INSERT INTO model_reports (trained_at, payload)
		VALUES ('2026-01-01T00:00:00Z', '{"trained_at":"2026-01-01T00:00:00Z","total_samples":51840,"train_samples":31104,"cal_samples":10368,"test_samples":10368,"f0":-0.0724,"eta":0.08,"n_estimators":60,"raw_brier":0.151,"calibrated_brier":0.1508,"raw_log_loss":0.457,"calibrated_log_loss":0.459,"raw_ece":0.054,"calibrated_ece":0.034,"reliability_bins":[{"bin_center":0.5,"mean_pred":0.51,"emp_freq":0.50,"count":1000}],"feature_importances":{"bs_moneyness_z":0.35,"order_book_imbalance_l1":0.18},"regime_metrics":{"NORMAL_VOL":{"regime":"NORMAL_VOL","samples":6000,"brier_score":0.15,"log_loss":0.45,"ece":0.03,"trades":10,"win_rate":0.6,"total_pnl":240.0,"avg_score":1.5}},"artifact_path":"artifacts/model.json"}');
	`)
	if err != nil {
		t.Fatalf("seed db: %v", err)
	}
	return dbPath
}

func TestStoreReadsWALAndMissingDBGracefully(t *testing.T) {
	ctx := context.Background()

	missing := New(filepath.Join(t.TempDir(), "does_not_exist.db"))
	summary, err := missing.GetSummary(ctx, 120)
	if err != nil {
		t.Fatalf("missing db GetSummary unexpected error: %v", err)
	}
	if summary.ActiveRegime != "NORMAL_VOL" || summary.TotalEquity != 0 {
		t.Fatalf("unexpected empty summary: %+v", summary)
	}

	dbPath := seedTestDB(t)
	s := New(dbPath)
	if err := s.HealthCheck(ctx); err != nil {
		t.Fatalf("healthcheck failed: %v", err)
	}

	sum, err := s.GetSummary(ctx, 120)
	if err != nil {
		t.Fatalf("GetSummary failed: %v", err)
	}
	if sum.TotalEquity != 10240.0 || sum.TotalTrades != 2 || sum.Wins != 1 || sum.OpenPositionsCount != 1 {
		t.Fatalf("unexpected summary: %+v", sum)
	}
	if sum.ModelBrier == nil || *sum.ModelBrier != 0.1508 {
		t.Fatalf("expected ModelBrier=0.1508, got %v", sum.ModelBrier)
	}

	eq, err := s.GetEquityHistory(ctx, 50)
	if err != nil || len(eq) != 2 || eq[0].TotalEquity != 10000.0 || eq[1].TotalEquity != 10240.0 {
		t.Fatalf("unexpected equity history: %+v, err=%v", eq, err)
	}

	opps, err := s.GetLatestOpportunities(ctx)
	if err != nil || len(opps) != 1 || opps[0].Side != "DOWN" {
		t.Fatalf("unexpected opportunities: %+v, err=%v", opps, err)
	}

	openTrades, err := s.GetTrades(ctx, "OPEN", "SOL-USD", 20)
	if err != nil || len(openTrades) != 1 || openTrades[0].TradeID != "tr-2" {
		t.Fatalf("unexpected filtered trades: %+v, err=%v", openTrades, err)
	}

	decisions, err := s.GetRecentDecisions(ctx, 10)
	if err != nil || len(decisions) != 1 || decisions[0].SelectedScore < 1.0 {
		t.Fatalf("unexpected decisions: %+v, err=%v", decisions, err)
	}
}
