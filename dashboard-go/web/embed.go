package web

import "embed"

// StaticFS embeds all local CSS, JS, and pinned vendor libraries (HTMX, SSE, Lightweight Charts).
//
//go:embed static
var StaticFS embed.FS
