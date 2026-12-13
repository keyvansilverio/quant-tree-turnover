package main

import (
	"context"
	"log"
	"net/http"
	"os"
	"os/signal"
	"strconv"
	"strings"
	"syscall"
	"time"

	"github.com/keyvansilverio/quant-tree-turnover/dashboard-go/internal/server"
)

func envOr(key, fallback string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return fallback
}

func splitCSV(raw string) []string {
	parts := strings.Split(raw, ",")
	out := make([]string, 0, len(parts))
	for _, p := range parts {
		if t := strings.TrimSpace(p); t != "" {
			out = append(out, t)
		}
	}
	return out
}

func main() {
	host := envOr("QTT_DASHBOARD_HOST", "0.0.0.0")
	port := envOr("QTT_DASHBOARD_PORT", "8000")
	dbPath := envOr("QTT_DB_PATH", "/app/data/qtt_state.db")
	appEnv := envOr("APP_ENV", "production")
	enableDocs := strings.EqualFold(envOr("ENABLE_API_DOCS", "false"), "true")

	evalsPerHr := 120.0
	if raw := strings.TrimSpace(os.Getenv("QTT_EVALS_PER_HOUR")); raw != "" {
		if parsed, err := strconv.ParseFloat(raw, 64); err == nil && parsed > 0 {
			evalsPerHr = parsed
		}
	}

	trusted := splitCSV(envOr("TRUSTED_HOSTS", "localhost,127.0.0.1,qtt-dashboard,dashboard"))

	srv := server.New(server.Config{
		DBPath:              dbPath,
		Addr:                host + ":" + port,
		AppEnv:              appEnv,
		EnableAPIDocs:       enableDocs,
		TrustedHosts:        trusted,
		RateLimitPerMinute:  180,
		MaxBodyBytes:        1_048_576,
		DefaultEvalsPerHour: evalsPerHr,
		SSEInterval:         2 * time.Second,
	})

	httpServer := &http.Server{
		Addr:              host + ":" + port,
		Handler:           srv.Handler(),
		ReadHeaderTimeout: 5 * time.Second,
		IdleTimeout:       120 * time.Second,
	}

	go func() {
		log.Printf("Quant Tree Turnover Go Dashboard listening on %s:%s (db=%s)", host, port, dbPath)
		if err := httpServer.ListenAndServe(); err != nil && err != http.ErrServerClosed {
			log.Fatalf("server failed: %v", err)
		}
	}()

	stop := make(chan os.Signal, 1)
	signal.Notify(stop, syscall.SIGINT, syscall.SIGTERM)
	<-stop

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := httpServer.Shutdown(ctx); err != nil {
		log.Printf("graceful shutdown error: %v", err)
	}
}
