package server

import (
	"bytes"
	"context"
	"encoding/json"
	"io/fs"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/a-h/templ"
	"github.com/keyvansilverio/quant-tree-turnover/dashboard-go/internal/middleware"
	"github.com/keyvansilverio/quant-tree-turnover/dashboard-go/internal/store"
	"github.com/keyvansilverio/quant-tree-turnover/dashboard-go/internal/templates"
	"github.com/keyvansilverio/quant-tree-turnover/dashboard-go/web"
)

// Config configures the HTTP/SSE dashboard server.
type Config struct {
	DBPath              string
	Addr                string
	AppEnv              string
	EnableAPIDocs       bool
	TrustedHosts        []string
	RateLimitPerMinute  int
	MaxBodyBytes        int64
	DefaultEvalsPerHour float64
	SSEInterval         time.Duration
}

// Server wraps the HTTP router, SQLite WAL reader, and SSE broadcaster.
type Server struct {
	cfg     Config
	store   *store.Store
	handler http.Handler
}

// New constructs a hardened Server ready to handle HTTP and SSE requests.
func New(cfg Config) *Server {
	if cfg.Addr == "" {
		cfg.Addr = "0.0.0.0:8000"
	}
	if cfg.MaxBodyBytes <= 0 {
		cfg.MaxBodyBytes = 1_048_576
	}
	if cfg.RateLimitPerMinute <= 0 {
		cfg.RateLimitPerMinute = 180
	}
	if cfg.DefaultEvalsPerHour <= 0 {
		cfg.DefaultEvalsPerHour = 120.0
	}
	if cfg.SSEInterval <= 0 {
		cfg.SSEInterval = 2 * time.Second
	}

	s := &Server{
		cfg:   cfg,
		store: store.New(cfg.DBPath),
	}

	mux := http.NewServeMux()
	staticSub, _ := fs.Sub(web.StaticFS, "static")
	mux.Handle("GET /static/", http.StripPrefix("/static/", http.FileServer(http.FS(staticSub))))

	mux.HandleFunc("GET /{$}", s.handleIndex)
	mux.HandleFunc("GET /health/live", s.handleHealthLive)
	mux.HandleFunc("GET /health/ready", s.handleHealthReady)
	mux.HandleFunc("GET /events", s.handleSSE)

	// JSON REST API (parity with FastAPI dashboard)
	mux.HandleFunc("GET /api/v1/summary", s.handleAPISummary)
	mux.HandleFunc("GET /api/v1/equity", s.handleAPIEquity)
	mux.HandleFunc("GET /api/v1/opportunities", s.handleAPIOpportunities)
	mux.HandleFunc("GET /api/v1/trades", s.handleAPITrades)
	mux.HandleFunc("GET /api/v1/decisions", s.handleAPIDecisions)
	mux.HandleFunc("GET /api/v1/model", s.handleAPIModel)
	mux.HandleFunc("GET /api/v1/backtest", s.handleAPIBacktest)
	mux.HandleFunc("GET /api/v1/chart-series", s.handleAPIChartSeries)

	// HTMX Partials
	mux.HandleFunc("GET /partials/kpis", s.handlePartialKPIs)
	mux.HandleFunc("GET /partials/opportunities", s.handlePartialOpportunities)
	mux.HandleFunc("GET /partials/trades", s.handlePartialTrades)
	mux.HandleFunc("GET /partials/decisions", s.handlePartialDecisions)
	mux.HandleFunc("GET /partials/decision/{id}", s.handlePartialDecisionDetail)
	mux.HandleFunc("GET /partials/model", s.handlePartialModel)

	// Production docs hardening: explicit 404 when docs are disabled
	mux.HandleFunc("GET /docs", s.handleDocsDisabled)
	mux.HandleFunc("GET /redoc", s.handleDocsDisabled)
	mux.HandleFunc("GET /openapi.json", s.handleDocsDisabled)

	limiter := middleware.NewRateLimiter(cfg.RateLimitPerMinute)
	var h http.Handler = mux
	h = middleware.TrustedHosts(cfg.TrustedHosts)(h)
	h = limiter.Middleware(h)
	h = middleware.BodySizeLimit(cfg.MaxBodyBytes)(h)
	h = middleware.SecurityHeaders(h)
	h = middleware.CorrelationID(h)
	s.handler = h
	return s
}

// Handler returns the middleware-wrapped http.Handler.
func (s *Server) Handler() http.Handler {
	return s.handler
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func renderTempl(w http.ResponseWriter, ctx context.Context, c templ.Component) {
	var buf bytes.Buffer
	if err := c.Render(ctx, &buf); err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"detail": "render error"})
		return
	}
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.WriteHeader(http.StatusOK)
	_, _ = w.Write(buf.Bytes())
}

func parseLimit(r *http.Request, def, maxVal int) int {
	raw := strings.TrimSpace(r.URL.Query().Get("limit"))
	if raw == "" {
		return def
	}
	v, err := strconv.Atoi(raw)
	if err != nil || v < 1 {
		return def
	}
	if v > maxVal {
		return maxVal
	}
	return v
}

func (s *Server) buildChartJSON(ctx context.Context) string {
	payload, err := s.store.GetChartSeries(ctx, "EQUITY", 240)
	if err != nil {
		return `{"tab":"EQUITY","candles":[],"vwap":[],"ema20":[],"volume":[],"markers":[],"equity":[]}`
	}
	b, err := json.Marshal(payload)
	if err != nil {
		return `{"tab":"EQUITY","candles":[],"vwap":[],"ema20":[],"volume":[],"markers":[],"equity":[]}`
	}
	return string(b)
}

func (s *Server) handleIndex(w http.ResponseWriter, r *http.Request) {
	ctx := r.Context()
	sum, _ := s.store.GetSummary(ctx, s.cfg.DefaultEvalsPerHour)
	opps, _ := s.store.GetLatestOpportunities(ctx)
	trades, _ := s.store.GetTrades(ctx, "", "", 60)
	decisions, _ := s.store.GetRecentDecisions(ctx, 30)
	modelRep, _ := s.store.GetLatestModelReport(ctx)
	btRep, _ := s.store.GetLatestBacktestReport(ctx)
	regStats, _ := s.store.GetRegimeTradeStats(ctx)
	chartSeries, _ := s.store.GetChartSeries(ctx, "EQUITY", 240)
	chartBytes, err := json.Marshal(chartSeries)
	chartJSON := `{"tab":"EQUITY","candles":[],"vwap":[],"ema20":[],"volume":[],"markers":[],"equity":[]}`
	if err == nil {
		chartJSON = string(chartBytes)
	}

	var selected *store.DecisionTraceRow
	if len(decisions) > 0 {
		selected = &decisions[0]
	}

	view := templates.DashboardView{
		Summary:          sum,
		Opportunities:    opps,
		Trades:           trades,
		Decisions:        decisions,
		SelectedDecision: selected,
		ModelReport:      modelRep,
		BacktestReport:   btRep,
		RegimeStats:      regStats,
		ChartSeries:      chartSeries,
		InitialChartJSON: chartJSON,
	}
	renderTempl(w, ctx, templates.DashboardPage(view))
}

func (s *Server) handleHealthLive(w http.ResponseWriter, _ *http.Request) {
	writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
}

func (s *Server) handleHealthReady(w http.ResponseWriter, r *http.Request) {
	if err := s.store.HealthCheck(r.Context()); err != nil {
		writeJSON(w, http.StatusServiceUnavailable, map[string]string{"status": "not_ready", "db": "error"})
		return
	}
	writeJSON(w, http.StatusOK, map[string]string{"status": "ready", "db": "ok"})
}

func (s *Server) handleDocsDisabled(w http.ResponseWriter, _ *http.Request) {
	if s.cfg.EnableAPIDocs && strings.ToLower(s.cfg.AppEnv) != "production" {
		writeJSON(w, http.StatusOK, map[string]string{"service": "quant-tree-turnover-go-dashboard", "status": "ok"})
		return
	}
	writeJSON(w, http.StatusNotFound, map[string]string{"detail": "Not Found"})
}

func (s *Server) handleAPISummary(w http.ResponseWriter, r *http.Request) {
	sum, err := s.store.GetSummary(r.Context(), s.cfg.DefaultEvalsPerHour)
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"detail": "database error"})
		return
	}
	writeJSON(w, http.StatusOK, sum)
}

func (s *Server) handleAPIEquity(w http.ResponseWriter, r *http.Request) {
	limit := parseLimit(r, 300, 5000)
	items, err := s.store.GetEquityHistory(r.Context(), limit)
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"detail": "database error"})
		return
	}
	writeJSON(w, http.StatusOK, items)
}

func (s *Server) handleAPIOpportunities(w http.ResponseWriter, r *http.Request) {
	items, err := s.store.GetLatestOpportunities(r.Context())
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"detail": "database error"})
		return
	}
	writeJSON(w, http.StatusOK, items)
}

func (s *Server) handleAPITrades(w http.ResponseWriter, r *http.Request) {
	limit := parseLimit(r, 100, 2000)
	status := r.URL.Query().Get("status")
	asset := r.URL.Query().Get("asset")
	items, err := s.store.GetTrades(r.Context(), status, asset, limit)
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"detail": "database error"})
		return
	}
	writeJSON(w, http.StatusOK, items)
}

func (s *Server) handleAPIDecisions(w http.ResponseWriter, r *http.Request) {
	limit := parseLimit(r, 50, 1000)
	items, err := s.store.GetRecentDecisions(r.Context(), limit)
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"detail": "database error"})
		return
	}
	writeJSON(w, http.StatusOK, items)
}

func (s *Server) handleAPIModel(w http.ResponseWriter, r *http.Request) {
	rep, err := s.store.GetLatestModelReport(r.Context())
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"detail": "database error"})
		return
	}
	if rep == nil {
		writeJSON(w, http.StatusOK, map[string]any{"status": "not_trained"})
		return
	}
	writeJSON(w, http.StatusOK, rep)
}

func (s *Server) handleAPIBacktest(w http.ResponseWriter, r *http.Request) {
	rep, err := s.store.GetLatestBacktestReport(r.Context())
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"detail": "database error"})
		return
	}
	if rep == nil {
		writeJSON(w, http.StatusOK, map[string]any{"status": "no_backtest"})
		return
	}
	writeJSON(w, http.StatusOK, rep)
}

func (s *Server) handleAPIChartSeries(w http.ResponseWriter, r *http.Request) {
	tab := strings.ToUpper(strings.TrimSpace(r.URL.Query().Get("tab")))
	switch tab {
	case "", "EQUITY", "BTC-USD", "ETH-USD", "SOL-USD":
		if tab == "" {
			tab = "EQUITY"
		}
	default:
		tab = "EQUITY"
	}
	limit := parseLimit(r, 240, 1000)
	payload, err := s.store.GetChartSeries(r.Context(), tab, limit)
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"detail": "database error"})
		return
	}
	writeJSON(w, http.StatusOK, payload)
}

func (s *Server) handlePartialKPIs(w http.ResponseWriter, r *http.Request) {
	sum, _ := s.store.GetSummary(r.Context(), s.cfg.DefaultEvalsPerHour)
	renderTempl(w, r.Context(), templates.KPIGrid(sum))
}

func (s *Server) handlePartialOpportunities(w http.ResponseWriter, r *http.Request) {
	opps, _ := s.store.GetLatestOpportunities(r.Context())
	renderTempl(w, r.Context(), templates.OpportunitiesTable(opps))
}

func (s *Server) handlePartialTrades(w http.ResponseWriter, r *http.Request) {
	status := strings.TrimSpace(r.URL.Query().Get("status"))
	asset := strings.TrimSpace(r.URL.Query().Get("asset"))
	trades, _ := s.store.GetTrades(r.Context(), status, asset, 60)
	sum, _ := s.store.GetSummary(r.Context(), s.cfg.DefaultEvalsPerHour)
	sseLive := status == "" && asset == ""
	renderTempl(w, r.Context(), templates.PositionsAndFills(sum, trades, sseLive))
}

func (s *Server) handlePartialDecisions(w http.ResponseWriter, r *http.Request) {
	decisions, _ := s.store.GetRecentDecisions(r.Context(), 30)
	renderTempl(w, r.Context(), templates.DecisionsList(decisions))
}

func (s *Server) handlePartialDecisionDetail(w http.ResponseWriter, r *http.Request) {
	id, err := strconv.ParseInt(r.PathValue("id"), 10, 64)
	if err != nil || id <= 0 {
		renderTempl(w, r.Context(), templates.DecisionInspector(nil))
		return
	}
	row, _ := s.store.GetDecisionByID(r.Context(), id)
	renderTempl(w, r.Context(), templates.DecisionInspector(row))
}

func (s *Server) handlePartialModel(w http.ResponseWriter, r *http.Request) {
	rep, _ := s.store.GetLatestModelReport(r.Context())
	bt, _ := s.store.GetLatestBacktestReport(r.Context())
	renderTempl(w, r.Context(), templates.ModelDiagnostics(rep, bt))
}
