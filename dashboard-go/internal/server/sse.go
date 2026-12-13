package server

import (
	"bytes"
	"context"
	"fmt"
	"net/http"
	"strings"
	"time"

	"github.com/a-h/templ"
	"github.com/keyvansilverio/quant-tree-turnover/dashboard-go/internal/store"
	"github.com/keyvansilverio/quant-tree-turnover/dashboard-go/internal/templates"
)

func renderSingleLine(ctx context.Context, c templ.Component) (string, error) {
	var buf bytes.Buffer
	if err := c.Render(ctx, &buf); err != nil {
		return "", err
	}
	// SSE data frames split on newlines; compact HTML onto a single line safely.
	s := strings.ReplaceAll(buf.String(), "\r", "")
	s = strings.ReplaceAll(s, "\n", "")
	return s, nil
}

func writeSSEEvent(w http.ResponseWriter, eventName, data string) {
	_, _ = fmt.Fprintf(w, "event: %s\ndata: %s\n\n", eventName, data)
}

func (s *Server) pushAllEvents(ctx context.Context, w http.ResponseWriter, flusher http.Flusher) {
	sum, _ := s.store.GetSummary(ctx, s.cfg.DefaultEvalsPerHour)
	opps, _ := s.store.GetLatestOpportunities(ctx)
	trades, _ := s.store.GetTrades(ctx, "", "", 60)
	decisions, _ := s.store.GetRecentDecisions(ctx, 30)
	modelRep, _ := s.store.GetLatestModelReport(ctx)
	regStats, _ := s.store.GetRegimeTradeStats(ctx)

	var latestDec *store.DecisionTraceRow
	if len(decisions) > 0 {
		latestDec = &decisions[0]
	}

	if html, err := renderSingleLine(ctx, templates.TopBarMeta(sum)); err == nil {
		writeSSEEvent(w, "topbar", html)
	}
	if html, err := renderSingleLine(ctx, templates.TickerStrip(sum, opps)); err == nil {
		writeSSEEvent(w, "ticker", html)
	}
	if html, err := renderSingleLine(ctx, templates.ChartOverlay(sum, latestDec)); err == nil {
		writeSSEEvent(w, "chartoverlay", html)
	}
	if html, err := renderSingleLine(ctx, templates.TurnoverLadder(opps)); err == nil {
		writeSSEEvent(w, "book", html)
	}
	if html, err := renderSingleLine(ctx, templates.TimeAndSalesTape(decisions)); err == nil {
		writeSSEEvent(w, "tape", html)
	}
	if html, err := renderSingleLine(ctx, templates.StrategyEnginePanel(sum, modelRep, regStats)); err == nil {
		writeSSEEvent(w, "strategies", html)
	}
	if html, err := renderSingleLine(ctx, templates.ExecutionFeed(trades)); err == nil {
		writeSSEEvent(w, "executions", html)
	}
	if html, err := renderSingleLine(ctx, templates.PositionsAndFills(sum, trades, true)); err == nil {
		writeSSEEvent(w, "positions", html)
	}
	if html, err := renderSingleLine(ctx, templates.SessionPnLBody(sum)); err == nil {
		writeSSEEvent(w, "session", html)
	}
	if html, err := renderSingleLine(ctx, templates.SessionMetricsFooter(sum)); err == nil {
		writeSSEEvent(w, "sessionkpis", html)
	}
	if html, err := renderSingleLine(ctx, templates.KPIGrid(sum)); err == nil {
		writeSSEEvent(w, "kpis", html)
	}
	writeSSEEvent(w, "chart", s.buildChartJSON(ctx))
	flusher.Flush()
}

func (s *Server) handleSSE(w http.ResponseWriter, r *http.Request) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"detail": "streaming unsupported"})
		return
	}

	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")
	w.Header().Set("X-Accel-Buffering", "no")
	w.WriteHeader(http.StatusOK)

	ctx := r.Context()
	s.pushAllEvents(ctx, w, flusher)

	ticker := time.NewTicker(s.cfg.SSEInterval)
	defer ticker.Stop()

	for {
		select {
		case <-ctx.Done():
			return
		case <-ticker.C:
			s.pushAllEvents(ctx, w, flusher)
		}
	}
}
