(function () {
  "use strict";

  var activeTab = "EQUITY";
  var mainChart = null;
  var candleSeries = null;
  var vwapSeries = null;
  var emaSeries = null;
  var volSeries = null;

  var sessionChart = null;
  var sessionSeries = null;
  var lastPayload = null;

  function initMainChart() {
    if (!window.LightweightCharts || mainChart) return;
    var el = document.getElementById("main-chart");
    if (!el) return;

    mainChart = window.LightweightCharts.createChart(el, {
      width: el.clientWidth,
      height: el.clientHeight || 365,
      layout: {
        background: { color: "#05080f" },
        textColor: "#94a3b8",
        fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
        fontSize: 10
      },
      grid: {
        vertLines: { color: "rgba(22, 32, 50, 0.55)" },
        horzLines: { color: "rgba(22, 32, 50, 0.55)" }
      },
      rightPriceScale: {
        borderColor: "#162032",
        scaleMargins: { top: 0.14, bottom: 0.24 }
      },
      timeScale: {
        borderColor: "#162032",
        timeVisible: true,
        secondsVisible: false
      },
      crosshair: { mode: 0 }
    });

    candleSeries = mainChart.addCandlestickSeries({
      upColor: "#00f59b",
      downColor: "#ff3b6b",
      borderUpColor: "#00f59b",
      borderDownColor: "#ff3b6b",
      wickUpColor: "#00f59b",
      wickDownColor: "#ff3b6b"
    });

    vwapSeries = mainChart.addLineSeries({
      color: "#38bdf8",
      lineWidth: 1.6,
      priceLineVisible: false,
      lastValueVisible: false
    });

    emaSeries = mainChart.addLineSeries({
      color: "#f59e0b",
      lineWidth: 1.6,
      priceLineVisible: false,
      lastValueVisible: false
    });

    volSeries = mainChart.addHistogramSeries({
      priceFormat: { type: "volume" },
      priceScaleId: "",
      scaleMargins: { top: 0.78, bottom: 0 }
    });

    window.addEventListener("resize", function () {
      if (mainChart && el) {
        mainChart.applyOptions({ width: el.clientWidth, height: el.clientHeight || 365 });
      }
    });
  }

  function initSessionChart() {
    if (!window.LightweightCharts || sessionChart) return;
    var el = document.getElementById("session-chart");
    if (!el) return;

    sessionChart = window.LightweightCharts.createChart(el, {
      width: el.clientWidth,
      height: el.clientHeight || 135,
      layout: {
        background: { color: "#05080f" },
        textColor: "#64748b",
        fontFamily: "ui-monospace, SFMono-Regular, Menlo, monospace",
        fontSize: 10
      },
      grid: {
        vertLines: { color: "rgba(22, 32, 50, 0.35)" },
        horzLines: { color: "rgba(22, 32, 50, 0.35)" }
      },
      rightPriceScale: { borderColor: "#162032" },
      timeScale: { borderColor: "#162032", timeVisible: true, secondsVisible: false },
      crosshair: { mode: 0 }
    });

    sessionSeries = sessionChart.addAreaSeries({
      lineColor: "#00f59b",
      topColor: "rgba(0, 245, 155, 0.32)",
      bottomColor: "rgba(0, 245, 155, 0.02)",
      lineWidth: 2
    });

    window.addEventListener("resize", function () {
      if (sessionChart && el) {
        sessionChart.applyOptions({ width: el.clientWidth, height: el.clientHeight || 135 });
      }
    });
  }

  function updateOHLCBar(data) {
    var o = document.getElementById("ohlc-o");
    var h = document.getElementById("ohlc-h");
    var l = document.getElementById("ohlc-l");
    var c = document.getElementById("ohlc-c");
    if (!o || !h || !l || !c || !data) return;
    o.textContent = Number(data.open_val || 0).toFixed(2);
    h.textContent = Number(data.high_val || 0).toFixed(2);
    l.textContent = Number(data.low_val || 0).toFixed(2);
    c.textContent = Number(data.last_price || 0).toFixed(2);
  }

  function applyMainPayload(data) {
    initMainChart();
    if (!mainChart || !data) return;

    var candles = Array.isArray(data.candles) ? data.candles : [];
    var vwap = Array.isArray(data.vwap) ? data.vwap : [];
    var ema = Array.isArray(data.ema20) ? data.ema20 : [];
    var vol = Array.isArray(data.volume) ? data.volume : [];
    var markers = Array.isArray(data.markers) ? data.markers : [];

    if (candles.length > 0) {
      candleSeries.setData(candles);
      vwapSeries.setData(vwap);
      emaSeries.setData(ema);
      volSeries.setData(vol);
      candleSeries.setMarkers(markers);
    } else {
      candleSeries.setData([]);
      vwapSeries.setData([]);
      emaSeries.setData([]);
      volSeries.setData([]);
      candleSeries.setMarkers([]);
    }
    updateOHLCBar(data);
  }

  function applySessionCurve(data) {
    initSessionChart();
    if (!sessionChart || !data) return;
    var curve = Array.isArray(data.session_curve) ? data.session_curve : [];
    if (curve.length === 0) return;

    var lastVal = curve[curve.length - 1].value;
    var base = data.initial_capital || 10000;
    var isPos = lastVal >= base;
    sessionSeries.applyOptions({
      lineColor: isPos ? "#00f59b" : "#ff3b6b",
      topColor: isPos ? "rgba(0, 245, 155, 0.30)" : "rgba(255, 59, 107, 0.28)",
      bottomColor: isPos ? "rgba(0, 245, 155, 0.02)" : "rgba(255, 59, 107, 0.02)"
    });
    sessionSeries.setData(curve);
  }

  function fetchTab(tab) {
    fetch("/api/v1/chart-series?tab=" + encodeURIComponent(tab))
      .then(function (resp) { return resp.ok ? resp.json() : null; })
      .then(function (data) {
        if (!data) return;
        lastPayload = data;
        applyMainPayload(data);
        applySessionCurve(data);
      })
      .catch(function () {});
  }

  function bindTabs() {
    var tabs = document.getElementById("chart-tabs");
    if (!tabs) return;
    tabs.addEventListener("click", function (evt) {
      var btn = evt.target && evt.target.closest("[data-tab]");
      if (!btn) return;
      activeTab = btn.getAttribute("data-tab") || "EQUITY";
      var all = tabs.querySelectorAll(".ctab");
      for (var i = 0; i < all.length; i++) {
        all[i].classList.remove("active");
      }
      btn.classList.add("active");
      fetchTab(activeTab);
    });
  }

  function bindModal() {
    var backdrop = document.getElementById("inspector-modal");
    var body = document.getElementById("modal-body");
    var closeBtn = document.getElementById("modal-close-btn");
    if (!backdrop || !body) return;

    function closeModal() {
      backdrop.classList.add("hidden");
      backdrop.setAttribute("aria-hidden", "true");
    }

    document.body.addEventListener("htmx:afterSwap", function (evt) {
      if (evt && evt.detail && evt.detail.target && evt.detail.target.id === "modal-body") {
        backdrop.classList.remove("hidden");
        backdrop.setAttribute("aria-hidden", "false");
      }
    });

    if (closeBtn) {
      closeBtn.addEventListener("click", closeModal);
    }
    backdrop.addEventListener("click", function (evt) {
      if (evt.target === backdrop) closeModal();
    });
    document.addEventListener("keydown", function (evt) {
      if (evt.key === "Escape") closeModal();
    });
  }

  function startClock() {
    setInterval(function () {
      var el = document.getElementById("utc-clock");
      if (!el) return;
      var d = new Date();
      var hh = String(d.getUTCHours()).padStart(2, "0");
      var mm = String(d.getUTCMinutes()).padStart(2, "0");
      var ss = String(d.getUTCSeconds()).padStart(2, "0");
      el.textContent = "UTC " + hh + ":" + mm + ":" + ss;
    }, 1000);
  }

  function boot() {
    bindTabs();
    bindModal();
    startClock();

    var seedNode = document.getElementById("initial-chart-data");
    var rawSeed = seedNode ? (seedNode.dataset.chart || seedNode.textContent) : "";
    if (rawSeed) {
      try {
        lastPayload = JSON.parse(rawSeed);
        applyMainPayload(lastPayload);
        applySessionCurve(lastPayload);
      } catch (_) {}
    }

    document.body.addEventListener("htmx:sseMessage", function (evt) {
      if (!evt || !evt.detail || evt.detail.type !== "chart" || !evt.detail.data) return;
      try {
        var msg = JSON.parse(evt.detail.data);
        if (activeTab === "EQUITY") {
          lastPayload = msg;
          applyMainPayload(msg);
          applySessionCurve(msg);
        } else {
          applySessionCurve(msg);
          fetchTab(activeTab);
        }
      } catch (_) {}
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", boot);
  } else {
    boot();
  }
})();
