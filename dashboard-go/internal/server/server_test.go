package server

import (
	"bufio"
	"context"
	"database/sql"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"strings"
	"testing"
	"time"

	_ "modernc.org/sqlite"
)

func createSampleDB(t *testing.T) string {
	t.Helper()
	dbPath := filepath.Join(t.TempDir(), "qtt_srv.db")
	db, err := sql.Open("sqlite", dbPath)
	if err != nil {
		t.Fatalf("open sqlite: %v", err)
	}
	defer db.Close()

	_, err = db.Exec(`
		PRAGMA journal_mode=WAL;
		CREATE TABLE equity_snapshots (id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, total_equity REAL, free_capital REAL, locked_capital REAL, realized_pnl REAL, utilization_pct REAL, turnover_multiple REAL, open_positions_count INTEGER, payload TEXT);
		CREATE TABLE trades (trade_id TEXT PRIMARY KEY, market_id TEXT, asset TEXT, side TEXT, status TEXT, entry_time TEXT, settled_at TEXT, outcome TEXT, realized_pnl REAL, payload TEXT);
		CREATE TABLE decisions (id INTEGER PRIMARY KEY AUTOINCREMENT, cycle_id INTEGER, timestamp TEXT, market_id TEXT, asset TEXT, regime TEXT, selected_side TEXT, payload TEXT);
		CREATE TABLE backtest_runs (run_id TEXT PRIMARY KEY, completed_at TEXT, payload TEXT);
		CREATE TABLE model_reports (id INTEGER PRIMARY KEY AUTOINCREMENT, trained_at TEXT, payload TEXT);

		INSERT INTO equity_snapshots (timestamp, total_equity, free_capital, locked_capital, realized_pnl, utilization_pct, turnover_multiple, open_positions_count, payload)
		VALUES ('2026-01-01T00:05:00Z', 10150.0, 9650.0, 500.0, 150.0, 4.92, 0.25, 1,
		'{"timestamp":"2026-01-01T00:05:00Z","initial_capital":10000.0,"free_capital":9650.0,"locked_capital":500.0,"realized_pnl":150.0,"total_equity":10150.0,"utilization_pct":4.92,"cumulative_volume_deployed":2500.0,"turnover_multiple":0.25,"open_positions_count":1}');

		INSERT INTO trades (trade_id, market_id, asset, side, status, entry_time, settled_at, outcome, realized_pnl, payload)
		VALUES ('ppr-1', 'BTC-300s-1', 'BTC-USD', 'UP', 'OPEN', '2026-01-01T00:05:00Z', NULL, NULL, 0.0,
		'{"trade_id":"ppr-1","market_id":"BTC-300s-1","asset":"BTC-USD","side":"UP","entry_time":"2026-01-01T00:05:00Z","close_time":"2026-01-01T00:10:00Z","settlement_time":"2026-01-01T00:10:05Z","entry_price":0.52,"entry_cost_per_share":0.5278,"shares":947.3,"total_cost":500.0,"payoff_per_share":1.0,"predicted_prob":0.64,"score_at_entry":2.12,"regime":"NORMAL_VOL","status":"OPEN","outcome":null,"payout":0.0,"realized_pnl":0.0,"settled_at":null}');

		INSERT INTO decisions (cycle_id, timestamp, market_id, asset, regime, selected_side, payload)
		VALUES (1, '2026-01-01T00:05:00Z', 'BTC-300s-1', 'BTC-USD', 'NORMAL_VOL', 'UP',
		'{"cycle_id":1,"timestamp":"2026-01-01T00:05:00Z","market_id":"BTC-300s-1","asset":"BTC-USD","regime":"NORMAL_VOL","prediction":{"market_id":"BTC-300s-1","timestamp":"2026-01-01T00:05:00Z","regime":"NORMAL_VOL","f0":-0.05,"eta":0.08,"tree_sum":1.9,"raw_log_odds":0.102,"raw_p_up":0.525,"p_up":0.64,"p_down":0.36,"calibration_method":"platt","top_features":{"bs_moneyness_z":0.24}},"opportunity_up":{"market_id":"BTC-300s-1","asset":"BTC-USD","side":"UP","p_win":0.64,"payoff":1.0,"entry_price":0.52,"entry_cost":0.5278,"tau_hours":0.085,"edge":0.1122,"score":2.50,"regime":"NORMAL_VOL","eligible":true,"skip_reason":null,"available_depth_usd":900,"spread_bps":80,"time_remaining_sec":300},"opportunity_down":{"market_id":"BTC-300s-1","asset":"BTC-USD","side":"DOWN","p_win":0.36,"payoff":1.0,"entry_price":0.48,"entry_cost":0.4872,"tau_hours":0.085,"edge":-0.1272,"score":-3.07,"regime":"NORMAL_VOL","eligible":false,"skip_reason":"negative_edge","available_depth_usd":900,"spread_bps":80,"time_remaining_sec":300},"selected_side":"UP","allocation":{"opportunity":{"market_id":"BTC-300s-1","asset":"BTC-USD","side":"UP","p_win":0.64,"payoff":1.0,"entry_price":0.52,"entry_cost":0.5278,"tau_hours":0.085,"edge":0.1122,"score":2.50,"regime":"NORMAL_VOL","eligible":true},"allocated_usd":500.0,"shares":947.3,"kelly_fraction":0.05,"status":"TAKEN","reason":"allocated"},"capital_after":{"timestamp":"2026-01-01T00:05:00Z","initial_capital":10000.0,"free_capital":9650.0,"locked_capital":500.0,"realized_pnl":150.0,"total_equity":10150.0,"utilization_pct":4.92,"cumulative_volume_deployed":2500.0,"turnover_multiple":0.25,"open_positions_count":1}}');
	`)
	if err != nil {
		t.Fatalf("seed db: %v", err)
	}
	return dbPath
}

func TestDashboardRoutesOWASPAndSSE(t *testing.T) {
	dbPath := createSampleDB(t)
	srv := New(Config{
		DBPath:             dbPath,
		AppEnv:             "production",
		EnableAPIDocs:      false,
		TrustedHosts:       []string{"example.com", "127.0.0.1", "localhost"},
		RateLimitPerMinute: 5,
		MaxBodyBytes:       128,
		SSEInterval:        100 * time.Millisecond,
	})
	h := srv.Handler()

	// 1. Index SSR page + OWASP headers + CRLF sanitization
	req := httptest.NewRequest(http.MethodGet, "http://example.com/", nil)
	req.Header.Set("X-Request-ID", "ok-id\r\nInjected: bad")
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("expected 200 on /, got %d", rec.Code)
	}
	body := rec.Body.String()
	if !strings.Contains(body, "QTT-GBDT // AUTONOMOUS TRADER") || !strings.Contains(body, "$10150.00") {
		t.Fatalf("missing SSR equity/title in index HTML")
	}
	if strings.Contains(body, "templ.Raw") || !strings.Contains(body, "candles") || !strings.Contains(body, "EQUITY") {
		t.Fatalf("initial chart JSON not rendered cleanly into data-chart attribute")
	}
	if rec.Header().Get("X-Content-Type-Options") != "nosniff" || rec.Header().Get("X-Frame-Options") != "DENY" {
		t.Fatalf("missing security headers: %v", rec.Header())
	}
	if strings.ContainsAny(rec.Header().Get("X-Request-ID"), "\r\n") {
		t.Fatalf("X-Request-ID not sanitized")
	}

	// 2. Production /docs returns 404
	reqDocs := httptest.NewRequest(http.MethodGet, "http://example.com/docs", nil)
	recDocs := httptest.NewRecorder()
	h.ServeHTTP(recDocs, reqDocs)
	if recDocs.Code != http.StatusNotFound {
		t.Fatalf("expected 404 on /docs, got %d", recDocs.Code)
	}

	// 3. API summary JSON & HTMX partials
	reqSum := httptest.NewRequest(http.MethodGet, "http://example.com/api/v1/summary", nil)
	recSum := httptest.NewRecorder()
	h.ServeHTTP(recSum, reqSum)
	if recSum.Code != http.StatusOK {
		t.Fatalf("expected 200 on /api/v1/summary, got %d", recSum.Code)
	}
	var sum map[string]any
	if err := json.Unmarshal(recSum.Body.Bytes(), &sum); err != nil || sum["total_equity"] != 10150.0 {
		t.Fatalf("unexpected summary JSON: %s (%v)", recSum.Body.String(), err)
	}

	reqDet := httptest.NewRequest(http.MethodGet, "http://example.com/partials/decision/1", nil)
	recDet := httptest.NewRecorder()
	h.ServeHTTP(recDet, reqDet)
	if recDet.Code != http.StatusOK || !strings.Contains(recDet.Body.String(), "ln(p_Up / p_Down)") {
		t.Fatalf("unexpected decision inspector partial: %d %s", recDet.Code, recDet.Body.String())
	}

	// 3b. Chart series API for EQUITY and BTC-USD
	for _, tab := range []string{"EQUITY", "BTC-USD"} {
		reqChart := httptest.NewRequest(http.MethodGet, "http://example.com/api/v1/chart-series?tab="+tab, nil)
		reqChart.RemoteAddr = "198.51.100.20:12345"
		recChart := httptest.NewRecorder()
		h.ServeHTTP(recChart, reqChart)
		if recChart.Code != http.StatusOK {
			t.Fatalf("expected 200 on /api/v1/chart-series?tab=%s, got %d", tab, recChart.Code)
		}
		var chartPayload map[string]any
		if err := json.Unmarshal(recChart.Body.Bytes(), &chartPayload); err != nil {
			t.Fatalf("invalid chart-series JSON for %s: %v", tab, err)
		}
		candles, ok := chartPayload["candles"].([]any)
		if !ok || len(candles) == 0 {
			t.Fatalf("expected non-empty candles for %s, got %v", tab, chartPayload["candles"])
		}
	}

	// 4. Untrusted Host rejected with 400
	reqBadHost := httptest.NewRequest(http.MethodGet, "http://evil.attacker.com/api/v1/summary", nil)
	recBadHost := httptest.NewRecorder()
	h.ServeHTTP(recBadHost, reqBadHost)
	if recBadHost.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for untrusted host, got %d", recBadHost.Code)
	}

	// 5. Oversized body rejected with 413
	reqBig := httptest.NewRequest(http.MethodGet, "http://example.com/health/live", strings.NewReader(strings.Repeat("x", 256)))
	recBig := httptest.NewRecorder()
	h.ServeHTTP(recBig, reqBig)
	if recBig.Code != http.StatusRequestEntityTooLarge {
		t.Fatalf("expected 413 for oversized body, got %d", recBig.Code)
	}

	// 6. Rate limiting hits 429 after 5 requests
	hit429 := false
	for i := 0; i < 6; i++ {
		r := httptest.NewRequest(http.MethodGet, "http://example.com/partials/kpis", nil)
		r.RemoteAddr = "198.51.100.10:12345"
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		if w.Code == http.StatusTooManyRequests {
			hit429 = true
			if w.Header().Get("Retry-After") == "" {
				t.Fatalf("429 missing Retry-After")
			}
			break
		}
	}
	if !hit429 {
		t.Fatalf("expected rate limit 429")
	}

	// 7. Live SSE stream emits event: kpis and event: chart
	ts := httptest.NewServer(h)
	defer ts.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	sseReq, _ := http.NewRequestWithContext(ctx, http.MethodGet, ts.URL+"/events", nil)
	sseReq.Host = "127.0.0.1"
	resp, err := http.DefaultClient.Do(sseReq)
	if err != nil {
		t.Fatalf("SSE request failed: %v", err)
	}
	defer resp.Body.Close()
	if !strings.HasPrefix(resp.Header.Get("Content-Type"), "text/event-stream") {
		t.Fatalf("unexpected SSE content-type: %s", resp.Header.Get("Content-Type"))
	}
	scanner := bufio.NewScanner(resp.Body)
	sawBook := false
	sawTape := false
	sawStrategies := false
	sawChart := false
	for scanner.Scan() {
		line := scanner.Text()
		switch line {
		case "event: book":
			sawBook = true
		case "event: tape":
			sawTape = true
		case "event: strategies":
			sawStrategies = true
		case "event: chart":
			sawChart = true
		}
		if sawBook && sawTape && sawStrategies && sawChart {
			break
		}
	}
	if !sawBook || !sawTape || !sawStrategies || !sawChart {
		t.Fatalf("SSE stream missing expected events (book=%v, tape=%v, strategies=%v, chart=%v)", sawBook, sawTape, sawStrategies, sawChart)
	}
}
