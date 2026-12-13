# syntax=docker/dockerfile:1.7

FROM golang:1.26-alpine AS builder

WORKDIR /src

ENV CGO_ENABLED=0 \
    GOGC=50

COPY go.mod go.sum ./
RUN go mod download

COPY . .
RUN go build -trimpath -ldflags="-s -w" -o /out/qtt-dashboard ./cmd/server

FROM alpine:3.21 AS runtime

RUN apk add --no-cache ca-certificates wget \
    && addgroup -g 10001 -S appuser \
    && adduser -u 10001 -S -G appuser -s /sbin/nologin appuser \
    && mkdir -p /app/data \
    && chown -R appuser:appuser /app

COPY --from=builder /out/qtt-dashboard /usr/local/bin/qtt-dashboard

USER appuser
WORKDIR /app

EXPOSE 8000

HEALTHCHECK --interval=20s --timeout=5s --start-period=10s --retries=3 \
    CMD ["wget", "-qO-", "http://127.0.0.1:8000/health/live"]

ENTRYPOINT ["/usr/local/bin/qtt-dashboard"]
