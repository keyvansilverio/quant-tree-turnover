(function () {
  "use strict";

  var equityChart = null;
  var equitySeries = null;
  var utilChart = null;
  var utilSeries = null;
  var baselineAdded = false;

  function toUnixSec(iso) {
    var ms = Date.parse(iso);
    if (Number.isNaN(ms)) {
      return Math.floor(Date.now() / 1000);
    }
    return Math.floor(ms / 1000);
  }

  function dedupSeries(points) {
    var map = new Map();
    for (var i = 0; i < points.length; i++) {
      var p = points[i];
      if (!p || typeof p.time !== "number" || typeof p.value !== "number") continue;
      map.set(p.time, p);
    }
    var arr = Array.from(map.values());
    arr.sort(function (a, b) { return a.time - b.time; });
    return arr;
  }

  function renderCharts(payload) {
    if (!window.LightweightCharts) return;
    var eqEl = document.getElementById("equity-chart");
    var utEl = document.getElementById("utilization-chart");
    if (!eqEl || !utEl) return;

    var baseOpts = {
      layout: {
        background: { color: "#0d131f" },
        textColor: "#94a3b8",
        fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
        fontSize: 11
      },
      grid: {
        vertLines: { color: "rgba(30, 41, 59, 0.55)" },
        horzLines: { color: "rgba(30, 41, 59, 0.55)" }
      },
      rightPriceScale: { borderColor: "#1e293b" },
      timeScale: {
        borderColor: "#1e293b",
        timeVisible: true,
        secondsVisible: false
      },
      crosshair: { mode: 0 }
    };

    if (!equityChart) {
      equityChart = window.LightweightCharts.createChart(eqEl, Object.assign({}, baseOpts, {
        width: eqEl.clientWidth,
        height: eqEl.clientHeight
      }));
      equitySeries = equityChart.addAreaSeries({
        lineColor: "#10b981",
        topColor: "rgba(16, 185, 129, 0.35)",
        bottomColor: "rgba(16, 185, 129, 0.02)",
        lineWidth: 2,
        priceFormat: { type: "price", precision: 2, minMove: 0.01 }
      });

      utilChart = window.LightweightCharts.createChart(utEl, Object.assign({}, baseOpts, {
        width: utEl.clientWidth,
        height: utEl.clientHeight
      }));
      utilSeries = utilChart.addAreaSeries({
        lineColor: "#22d3ee",
        topColor: "rgba(34, 211, 238, 0.30)",
        bottomColor: "rgba(34, 211, 238, 0.03)",
        lineWidth: 2,
        priceFormat: { type: "custom", formatter: function (v) { return v.toFixed(1) + "%"; } }
      });

      window.addEventListener("resize", function () {
        if (equityChart && eqEl) {
          equityChart.applyOptions({ width: eqEl.clientWidth, height: eqEl.clientHeight });
        }
        if (utilChart && utEl) {
          utilChart.applyOptions({ width: utEl.clientWidth, height: utEl.clientHeight });
        }
      });
    }

    var history = Array.isArray(payload.equity) ? payload.equity : [];
    var eqPoints = [];
    var utPoints = [];
    var initialCap = 10000;

    for (var i = 0; i < history.length; i++) {
      var item = history[i];
      var t = toUnixSec(item.timestamp);
      if (item.initial_capital > 0) initialCap = item.initial_capital;
      eqPoints.push({ time: t, value: Number(item.total_equity) });
      utPoints.push({ time: t, value: Number(item.utilization_pct) });
    }

    eqPoints = dedupSeries(eqPoints);
    utPoints = dedupSeries(utPoints);

    if (eqPoints.length > 0) {
      var latestEq = eqPoints[eqPoints.length - 1].value;
      var isUp = latestEq >= initialCap;
      equitySeries.applyOptions({
        lineColor: isUp ? "#10b981" : "#f43f5e",
        topColor: isUp ? "rgba(16, 185, 129, 0.35)" : "rgba(244, 63, 94, 0.32)",
        bottomColor: isUp ? "rgba(16, 185, 129, 0.02)" : "rgba(244, 63, 94, 0.02)"
      });
      equitySeries.setData(eqPoints);

      if (!baselineAdded && initialCap > 0) {
        equitySeries.createPriceLine({
          price: initialCap,
          color: "#64748b",
          lineWidth: 1,
          lineStyle: 2,
          axisLabelVisible: true,
          title: "Initial"
        });
        baselineAdded = true;
      }

      var trades = Array.isArray(payload.trades) ? payload.trades : [];
      var markers = [];
      for (var j = 0; j < trades.length; j++) {
        var tr = trades[j];
        var ts = toUnixSec(tr.settled_at || tr.entry_time);
        var won = tr.outcome === "WIN";
        var isSideUp = tr.side === "UP";
        markers.push({
          time: ts,
          position: isSideUp ? "belowBar" : "aboveBar",
          color: tr.status === "OPEN" ? "#22d3ee" : (won ? "#10b981" : "#f43f5e"),
          shape: isSideUp ? "arrowUp" : "arrowDown",
          text: tr.asset.replace("-USD", "") + " " + tr.side
        });
      }
      markers.sort(function (a, b) { return a.time - b.time; });
      if (markers.length > 0) {
        equitySeries.setMarkers(markers.slice(-40));
      }
    }

    if (utPoints.length > 0) {
      utilSeries.setData(utPoints);
    }
  }

  function boot() {
    var seedNode = document.getElementById("initial-chart-data");
    var rawSeed = seedNode ? (seedNode.dataset.chart || seedNode.textContent) : "";
    if (rawSeed) {
      try {
        renderCharts(JSON.parse(rawSeed));
      } catch (_) {}
    }

    document.body.addEventListener("htmx:sseMessage", function (evt) {
      if (!evt || !evt.detail) return;
      if (evt.detail.type === "chart" && evt.detail.data) {
        try {
          renderCharts(JSON.parse(evt.detail.data));
        } catch (_) {}
      }
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
