(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  const state = {
    summary: null,
    equity: [],
    opportunities: [],
    trades: [],
    decisions: [],
    model: null,
    backtest: null,
    selectedTraceIdx: 0,
    filters: {
      status: "",
      asset: "",
    },
    ws: null,
    reconnectDelayMs: 1500,
  };

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) {
      node.className = className;
    }
    if (text !== undefined && text !== null) {
      node.textContent = String(text);
    }
    return node;
  }

  function svgEl(tag, attrs) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        node.setAttribute(k, String(v));
      }
    }
    return node;
  }

  function clearNode(node) {
    while (node.firstChild) {
      node.removeChild(node.firstChild);
    }
  }

  function fmtUsd(val) {
    const num = Number(val || 0);
    const sign = num < 0 ? "-" : "";
    return sign + "$" + Math.abs(num).toLocaleString("en-US", {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    });
  }

  function fmtSignedUsd(val) {
    const num = Number(val || 0);
    const sign = num > 0 ? "+" : num < 0 ? "-" : "";
    return sign + "$" + Math.abs(num).toLocaleString("en-US", {
      minimumFractionDigits: 2,
      maximumFractionDigits: 2,
    });
  }

  function fmtNum(val, digits) {
    return Number(val || 0).toFixed(digits === undefined ? 4 : digits);
  }

  function fmtPct(val, digits) {
    return Number(val || 0).toFixed(digits === undefined ? 1 : digits) + "%";
  }

  function fmtTime(isoStr) {
    if (!isoStr) {
      return "--";
    }
    const d = new Date(isoStr);
    if (Number.isNaN(d.getTime())) {
      return String(isoStr).slice(11, 19) || String(isoStr);
    }
    return d.toISOString().slice(11, 19);
  }

  function setWsStatus(mode, label) {
    const pill = document.getElementById("ws-status-pill");
    const text = document.getElementById("ws-status-text");
    pill.classList.remove("live", "offline");
    if (mode === "live") {
      pill.classList.add("live");
    } else if (mode === "offline") {
      pill.classList.add("offline");
    }
    text.textContent = label;
  }

  function renderSummary(summary) {
    if (!summary) {
      return;
    }
    state.summary = summary;

    const regime = String(summary.active_regime || "NORMAL_VOL");
    const regimePill = document.getElementById("regime-pill");
    const regimeVal = document.getElementById("regime-value");
    regimePill.classList.remove("regime-low", "regime-normal", "regime-high");
    if (regime === "LOW_VOL") {
      regimePill.classList.add("regime-low");
    } else if (regime === "HIGH_VOL") {
      regimePill.classList.add("regime-high");
    } else {
      regimePill.classList.add("regime-normal");
    }
    regimeVal.textContent = regime;

    document.getElementById("cadence-value").textContent =
      fmtNum(summary.evals_per_hour, 1) + " evals/hr";

    const freeCap = Number(summary.free_capital || 0);
    const lockedCap = Number(summary.locked_capital || 0);
    const utilPct = Math.max(0, Math.min(100, Number(summary.utilization_pct || 0)));

    document.getElementById("bar-free-val").textContent = fmtUsd(freeCap);
    document.getElementById("bar-locked-val").textContent = fmtUsd(lockedCap);
    document.getElementById("bar-util-pct").textContent = fmtPct(utilPct, 1);

    const lockedBar = document.getElementById("capital-bar-locked");
    lockedBar.style.width = utilPct.toFixed(1) + "%";
    const progress = document.getElementById("capital-progressbar");
    progress.setAttribute("aria-valuenow", utilPct.toFixed(1));

    document.getElementById("kpi-total-equity").textContent = fmtUsd(summary.total_equity);
    document.getElementById("kpi-open-positions").textContent =
      String(summary.open_positions_count || 0) + " open positions";

    const pnlEl = document.getElementById("kpi-realized-pnl");
    const pnl = Number(summary.realized_pnl || 0);
    pnlEl.textContent = fmtSignedUsd(pnl);
    pnlEl.classList.toggle("pos", pnl > 0);
    pnlEl.classList.toggle("neg", pnl < 0);

    document.getElementById("kpi-total-trades").textContent =
      String(summary.total_trades || 0) + " total trades";
    document.getElementById("kpi-utilization").textContent = fmtPct(utilPct, 1);
    document.getElementById("kpi-free-capital").textContent = "Free: " + fmtUsd(freeCap);
    document.getElementById("kpi-turnover").textContent =
      fmtNum(summary.turnover_multiple, 2) + "x";
    document.getElementById("kpi-locked-capital").textContent = "Locked: " + fmtUsd(lockedCap);

    const winRatePct = Number(summary.win_rate || 0) * 100.0;
    document.getElementById("kpi-win-rate").textContent = fmtPct(winRatePct, 1);
    document.getElementById("kpi-win-loss").textContent =
      String(summary.wins || 0) + "W / " + String(summary.losses || 0) + "L";

    const avgPnlEl = document.getElementById("kpi-avg-pnl");
    const avgPnl = Number(summary.avg_trade_pnl || 0);
    avgPnlEl.textContent = fmtSignedUsd(avgPnl);
    avgPnlEl.classList.toggle("pos", avgPnl > 0);
    avgPnlEl.classList.toggle("neg", avgPnl < 0);

    document.getElementById("kpi-brier-ece").textContent =
      fmtNum(summary.model_brier, 4) + " / " + fmtNum(summary.model_ece, 4);
    document.getElementById("utilization-badge").textContent = fmtPct(utilPct, 1) + " util";
  }

  function showTooltip(tooltipEl, containerEl, clientX, clientY, text) {
    const rect = containerEl.getBoundingClientRect();
    const relX = clientX - rect.left;
    const relY = clientY - rect.top;
    tooltipEl.textContent = text;
    tooltipEl.classList.remove("hidden");
    const left = Math.min(rect.width - 190, Math.max(8, relX + 12));
    const top = Math.min(rect.height - 76, Math.max(8, relY - 14));
    tooltipEl.style.left = left + "px";
    tooltipEl.style.top = top + "px";
  }

  function hideTooltip(tooltipEl) {
    tooltipEl.classList.add("hidden");
  }

  function renderEmptySvg(svg, width, height, message) {
    clearNode(svg);
    const txt = svgEl("text", {
      x: width / 2,
      y: height / 2,
      fill: "#64748b",
      "text-anchor": "middle",
      "font-size": 12,
      "font-family": "ui-monospace, monospace",
    });
    txt.textContent = message;
    svg.appendChild(txt);
  }

  function renderEquityChart(points) {
    const svg = document.getElementById("equity-chart");
    const container = document.getElementById("equity-chart-container");
    const tooltip = document.getElementById("equity-tooltip");
    document.getElementById("equity-points-badge").textContent = String(points.length) + " pts";

    const W = 760;
    const H = 240;
    const padL = 62;
    const padR = 16;
    const padT = 18;
    const padB = 26;

    if (!points || points.length === 0) {
      renderEmptySvg(svg, W, H, "No equity snapshots recorded yet");
      return;
    }

    clearNode(svg);

    const equities = points.map((p) => Number(p.total_equity || 0));
    const minVal = Math.min(...equities);
    const maxVal = Math.max(...equities);
    const span = Math.max(maxVal - minVal, 1.0);
    const yMin = minVal - span * 0.1;
    const yMax = maxVal + span * 0.1;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    const xFor = (i) =>
      points.length === 1 ? padL + plotW / 2 : padL + (i / (points.length - 1)) * plotW;
    const yFor = (val) => padT + ((yMax - val) / (yMax - yMin)) * plotH;

    // Grid lines
    for (let i = 0; i <= 4; i++) {
      const frac = i / 4;
      const y = padT + frac * plotH;
      const val = yMax - frac * (yMax - yMin);
      svg.appendChild(
        svgEl("line", {
          x1: padL,
          y1: y,
          x2: W - padR,
          y2: y,
          stroke: "#1c273b",
          "stroke-width": 1,
        })
      );
      const label = svgEl("text", {
        x: padL - 8,
        y: y + 4,
        fill: "#64748b",
        "text-anchor": "end",
        "font-size": 10,
        "font-family": "ui-monospace, monospace",
      });
      label.textContent = "$" + val.toFixed(0);
      svg.appendChild(label);
    }

    // Area and polyline
    const coords = points.map((p, i) => [xFor(i), yFor(Number(p.total_equity || 0))]);
    const polyPts = coords.map((c) => c[0].toFixed(1) + "," + c[1].toFixed(1)).join(" ");
    const areaPts =
      coords[0][0].toFixed(1) +
      "," +
      (padT + plotH).toFixed(1) +
      " " +
      polyPts +
      " " +
      coords[coords.length - 1][0].toFixed(1) +
      "," +
      (padT + plotH).toFixed(1);

    svg.appendChild(
      svgEl("polygon", {
        points: areaPts,
        fill: "rgba(56, 189, 248, 0.14)",
      })
    );
    svg.appendChild(
      svgEl("polyline", {
        points: polyPts,
        fill: "none",
        stroke: "#38bdf8",
        "stroke-width": 2,
      })
    );

    const crosshair = svgEl("line", {
      x1: 0,
      y1: padT,
      x2: 0,
      y2: padT + plotH,
      stroke: "#93a4be",
      "stroke-dasharray": "3 3",
      "stroke-width": 1,
      visibility: "hidden",
    });
    const dot = svgEl("circle", {
      r: 4,
      fill: "#38bdf8",
      stroke: "#090d14",
      "stroke-width": 2,
      visibility: "hidden",
    });
    svg.appendChild(crosshair);
    svg.appendChild(dot);

    const overlay = svgEl("rect", {
      x: padL,
      y: padT,
      width: plotW,
      height: plotH,
      fill: "transparent",
    });
    overlay.addEventListener("mousemove", (evt) => {
      const rect = svg.getBoundingClientRect();
      const relX = ((evt.clientX - rect.left) / Math.max(rect.width, 1)) * W;
      const ratio = Math.max(0, Math.min(1, (relX - padL) / Math.max(plotW, 1)));
      const idx = Math.round(ratio * (points.length - 1));
      const pt = points[idx];
      const cx = xFor(idx);
      const cy = yFor(Number(pt.total_equity || 0));
      crosshair.setAttribute("x1", cx);
      crosshair.setAttribute("x2", cx);
      crosshair.setAttribute("visibility", "visible");
      dot.setAttribute("cx", cx);
      dot.setAttribute("cy", cy);
      dot.setAttribute("visibility", "visible");

      const msg =
        "Time: " + fmtTime(pt.timestamp) +
        "\nEquity: " + fmtUsd(pt.total_equity) +
        "\nRealized PnL: " + fmtSignedUsd(pt.realized_pnl) +
        "\nUtil: " + fmtPct(pt.utilization_pct, 1);
      showTooltip(tooltip, container, evt.clientX, evt.clientY, msg);
    });
    overlay.addEventListener("mouseleave", () => {
      crosshair.setAttribute("visibility", "hidden");
      dot.setAttribute("visibility", "hidden");
      hideTooltip(tooltip);
    });
    svg.appendChild(overlay);
  }

  function renderCapitalChart(points) {
    const svg = document.getElementById("capital-chart");
    const container = document.getElementById("capital-chart-container");
    const tooltip = document.getElementById("capital-tooltip");

    const W = 520;
    const H = 240;
    const padL = 56;
    const padR = 14;
    const padT = 18;
    const padB = 26;

    if (!points || points.length === 0) {
      renderEmptySvg(svg, W, H, "No capital utilization history");
      return;
    }

    clearNode(svg);
    const slice = points.slice(-60);
    const totals = slice.map((p) => Number(p.free_capital || 0) + Number(p.locked_capital || 0));
    const maxCap = Math.max(1.0, ...totals) * 1.05;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const barW = Math.max(3, plotW / slice.length - 1.5);

    for (let i = 0; i <= 4; i++) {
      const frac = i / 4;
      const y = padT + frac * plotH;
      const val = maxCap * (1 - frac);
      svg.appendChild(
        svgEl("line", {
          x1: padL,
          y1: y,
          x2: W - padR,
          y2: y,
          stroke: "#1c273b",
          "stroke-width": 1,
        })
      );
      const lbl = svgEl("text", {
        x: padL - 6,
        y: y + 4,
        fill: "#64748b",
        "text-anchor": "end",
        "font-size": 10,
        "font-family": "ui-monospace, monospace",
      });
      lbl.textContent = "$" + val.toFixed(0);
      svg.appendChild(lbl);
    }

    slice.forEach((pt, idx) => {
      const free = Math.max(0, Number(pt.free_capital || 0));
      const locked = Math.max(0, Number(pt.locked_capital || 0));
      const x = padL + (idx / Math.max(slice.length, 1)) * plotW;

      const lockedH = (locked / maxCap) * plotH;
      const freeH = (free / maxCap) * plotH;
      const yLocked = padT + plotH - lockedH;
      const yFree = yLocked - freeH;

      const lockedRect = svgEl("rect", {
        x: x,
        y: yLocked,
        width: barW,
        height: Math.max(0, lockedH),
        fill: "#38bdf8",
      });
      const freeRect = svgEl("rect", {
        x: x,
        y: yFree,
        width: barW,
        height: Math.max(0, freeH),
        fill: "rgba(16, 185, 129, 0.55)",
      });

      const onMove = (evt) => {
        const msg =
          "Time: " + fmtTime(pt.timestamp) +
          "\nLocked: " + fmtUsd(locked) +
          "\nFree: " + fmtUsd(free) +
          "\nUtil: " + fmtPct(pt.utilization_pct, 1);
        showTooltip(tooltip, container, evt.clientX, evt.clientY, msg);
      };
      lockedRect.addEventListener("mousemove", onMove);
      freeRect.addEventListener("mousemove", onMove);
      lockedRect.addEventListener("mouseleave", () => hideTooltip(tooltip));
      freeRect.addEventListener("mouseleave", () => hideTooltip(tooltip));

      svg.appendChild(freeRect);
      svg.appendChild(lockedRect);
    });
  }

  function renderReliabilityChart(modelReport) {
    const svg = document.getElementById("reliability-chart");
    const container = document.getElementById("reliability-chart-container");
    const tooltip = document.getElementById("reliability-tooltip");
    const badge = document.getElementById("calibration-badge");

    const W = 520;
    const H = 240;
    const padL = 48;
    const padR = 18;
    const padT = 18;
    const padB = 28;

    const bins = (modelReport && modelReport.reliability_bins) || [];
    if (modelReport && modelReport.calibrated_ece !== undefined) {
      badge.textContent = "ECE " + fmtNum(modelReport.calibrated_ece, 4);
    }

    if (bins.length === 0) {
      renderEmptySvg(svg, W, H, "Train model to view reliability curve");
      return;
    }

    clearNode(svg);
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const xFor = (v) => padL + Math.max(0, Math.min(1, v)) * plotW;
    const yFor = (v) => padT + (1 - Math.max(0, Math.min(1, v))) * plotH;

    for (let i = 0; i <= 4; i++) {
      const val = i * 0.25;
      const y = yFor(val);
      const x = xFor(val);
      svg.appendChild(
        svgEl("line", { x1: padL, y1: y, x2: W - padR, y2: y, stroke: "#1c273b", "stroke-width": 1 })
      );
      svg.appendChild(
        svgEl("line", { x1: x, y1: padT, x2: x, y2: padT + plotH, stroke: "#1c273b", "stroke-width": 1 })
      );
      const yLbl = svgEl("text", {
        x: padL - 6,
        y: y + 4,
        fill: "#64748b",
        "text-anchor": "end",
        "font-size": 10,
        "font-family": "ui-monospace, monospace",
      });
      yLbl.textContent = val.toFixed(2);
      svg.appendChild(yLbl);
    }

    // Ideal diagonal y = x
    svg.appendChild(
      svgEl("line", {
        x1: xFor(0),
        y1: yFor(0),
        x2: xFor(1),
        y2: yFor(1),
        stroke: "#64748b",
        "stroke-dasharray": "5 4",
        "stroke-width": 1.5,
      })
    );

    const validBins = bins.filter((b) => Number(b.count || 0) > 0);
    if (validBins.length > 0) {
      const pts = validBins
        .map((b) => xFor(Number(b.mean_pred || 0)).toFixed(1) + "," + yFor(Number(b.emp_freq || 0)).toFixed(1))
        .join(" ");
      svg.appendChild(
        svgEl("polyline", {
          points: pts,
          fill: "none",
          stroke: "#10b981",
          "stroke-width": 2.2,
        })
      );

      validBins.forEach((b) => {
        const cx = xFor(Number(b.mean_pred || 0));
        const cy = yFor(Number(b.emp_freq || 0));
        const dot = svgEl("circle", {
          cx: cx,
          cy: cy,
          r: 4.5,
          fill: "#10b981",
          stroke: "#090d14",
          "stroke-width": 1.5,
        });
        dot.addEventListener("mousemove", (evt) => {
          const msg =
            "Bin Center: " + fmtNum(b.bin_center, 2) +
            "\nMean Pred: " + fmtNum(b.mean_pred, 4) +
            "\nEmp Freq: " + fmtNum(b.emp_freq, 4) +
            "\nSamples: " + String(Math.round(Number(b.count || 0)));
          showTooltip(tooltip, container, evt.clientX, evt.clientY, msg);
        });
        dot.addEventListener("mouseleave", () => hideTooltip(tooltip));
        svg.appendChild(dot);
      });
    }
  }

  function renderImportanceChart(modelReport) {
    const svg = document.getElementById("importance-chart");
    const container = document.getElementById("importance-chart-container");
    const tooltip = document.getElementById("importance-tooltip");
    const badge = document.getElementById("features-badge");

    const W = 520;
    const H = 240;
    const padL = 164;
    const padR = 44;
    const padT = 14;
    const padB = 14;

    const raw = (modelReport && modelReport.feature_importances) || {};
    const entries = Object.entries(raw)
      .map(([k, v]) => [k, Number(v || 0)])
      .sort((a, b) => b[1] - a[1])
      .slice(0, 10);

    badge.textContent = "Top " + String(entries.length) + " features";
    if (entries.length === 0) {
      renderEmptySvg(svg, W, H, "Train model to view feature importances");
      return;
    }

    clearNode(svg);
    const maxVal = Math.max(1e-6, ...entries.map((e) => e[1]));
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const rowH = plotH / entries.length;

    entries.forEach(([name, val], idx) => {
      const y = padT + idx * rowH + 3;
      const barH = Math.max(6, rowH - 7);
      const barW = (val / maxVal) * plotW;

      const lbl = svgEl("text", {
        x: padL - 8,
        y: y + barH * 0.78,
        fill: "#93a4be",
        "text-anchor": "end",
        "font-size": 10.5,
        "font-family": "ui-monospace, monospace",
      });
      lbl.textContent = name.length > 22 ? name.slice(0, 21) + "…" : name;
      svg.appendChild(lbl);

      const bar = svgEl("rect", {
        x: padL,
        y: y,
        width: Math.max(2, barW),
        height: barH,
        rx: 3,
        fill: idx < 3 ? "#38bdf8" : "#818cf8",
      });
      bar.addEventListener("mousemove", (evt) => {
        showTooltip(
          tooltip,
          container,
          evt.clientX,
          evt.clientY,
          name + "\nImportance: " + (val * 100).toFixed(2) + "%"
        );
      });
      bar.addEventListener("mouseleave", () => hideTooltip(tooltip));
      svg.appendChild(bar);

      const valTxt = svgEl("text", {
        x: padL + barW + 6,
        y: y + barH * 0.78,
        fill: "#e6edf7",
        "font-size": 10,
        "font-family": "ui-monospace, monospace",
      });
      valTxt.textContent = (val * 100).toFixed(1) + "%";
      svg.appendChild(valTxt);
    });
  }

  function renderOpportunities(opportunities) {
    state.opportunities = Array.isArray(opportunities) ? opportunities : [];
    const tbody = document.getElementById("opportunities-tbody");
    const badge = document.getElementById("opportunities-count-badge");
    badge.textContent = String(state.opportunities.length) + " opportunities";
    clearNode(tbody);

    if (state.opportunities.length === 0) {
      const tr = el("tr");
      const td = el("td", "empty-cell", "No active opportunities evaluated yet.");
      td.colSpan = 9;
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    state.opportunities.forEach((opp) => {
      const tr = el("tr");
      tr.appendChild(el("td", "mono", opp.asset));
      tr.appendChild(el("td", "mono muted", opp.market_id));

      const sideTd = el("td");
      const sideBadge = el(
        "span",
        "badge " + (opp.side === "UP" ? "badge-up" : "badge-down"),
        opp.side
      );
      sideTd.appendChild(sideBadge);
      tr.appendChild(sideTd);

      tr.appendChild(el("td", "num", fmtNum(opp.p_win, 4)));
      tr.appendChild(el("td", "num", fmtNum(opp.entry_cost, 4)));
      tr.appendChild(el("td", "num", fmtNum(opp.tau_hours, 4)));

      const edgeVal = Number(opp.edge || 0);
      const edgeTd = el("td", "num " + (edgeVal > 0 ? "pos" : "neg"), fmtNum(edgeVal, 4));
      tr.appendChild(edgeTd);

      const scoreVal = Number(opp.score || 0);
      const scoreTd = el("td", "num " + (scoreVal > 0 ? "pos" : "neg"), fmtNum(scoreVal, 4));
      tr.appendChild(scoreTd);

      const statusTd = el("td");
      if (opp.eligible) {
        statusTd.appendChild(el("span", "badge badge-eligible", "ELIGIBLE"));
      } else {
        statusTd.appendChild(
          el("span", "badge badge-skipped", opp.skip_reason || "SKIPPED")
        );
      }
      tr.appendChild(statusTd);

      tbody.appendChild(tr);
    });
  }

  function updateAssetFilterOptions(trades) {
    const select = document.getElementById("filter-asset");
    const current = select.value;
    const assets = Array.from(new Set(trades.map((t) => t.asset).filter(Boolean))).sort();
    const existing = Array.from(select.options).map((o) => o.value);
    const desired = ["", ...assets];
    if (existing.join("|") === desired.join("|")) {
      return;
    }
    clearNode(select);
    select.appendChild(el("option", "", "All")).value = "";
    assets.forEach((asset) => {
      const opt = el("option", "", asset);
      opt.value = asset;
      select.appendChild(opt);
    });
    select.value = desired.includes(current) ? current : "";
  }

  function renderTrades(trades) {
    state.trades = Array.isArray(trades) ? trades : [];
    updateAssetFilterOptions(state.trades);

    const statusFilter = state.filters.status;
    const assetFilter = state.filters.asset;
    const filtered = state.trades.filter((t) => {
      if (statusFilter && t.status !== statusFilter) {
        return false;
      }
      if (assetFilter && t.asset !== assetFilter) {
        return false;
      }
      return true;
    });

    const tbody = document.getElementById("trades-tbody");
    clearNode(tbody);

    if (filtered.length === 0) {
      const tr = el("tr");
      const td = el("td", "empty-cell", "No matching trades.");
      td.colSpan = 10;
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    filtered.forEach((t) => {
      const tr = el("tr");
      tr.appendChild(el("td", "mono muted", String(t.trade_id || "").slice(0, 14)));
      tr.appendChild(el("td", "mono", t.asset));

      const sideTd = el("td");
      sideTd.appendChild(
        el("span", "badge " + (t.side === "UP" ? "badge-up" : "badge-down"), t.side)
      );
      tr.appendChild(sideTd);

      tr.appendChild(el("td", "num", fmtNum(t.entry_price, 4)));
      tr.appendChild(el("td", "num", fmtUsd(t.total_cost)));
      tr.appendChild(el("td", "num", fmtNum(t.score_at_entry, 3)));
      tr.appendChild(el("td", "mono muted", t.regime));

      const stTd = el("td");
      stTd.appendChild(
        el("span", "badge " + (t.status === "OPEN" ? "badge-open" : "badge-settled"), t.status)
      );
      tr.appendChild(stTd);

      const outTd = el("td", "mono", t.outcome || "--");
      if (t.outcome === "WIN") {
        outTd.classList.add("pos");
      } else if (t.outcome === "LOSS") {
        outTd.classList.add("neg");
      }
      tr.appendChild(outTd);

      const pnlVal = Number(t.realized_pnl || 0);
      const pnlClass = t.status === "SETTLED" ? (pnlVal >= 0 ? "pos" : "neg") : "muted";
      tr.appendChild(el("td", "num " + pnlClass, fmtSignedUsd(pnlVal)));

      tbody.appendChild(tr);
    });
  }

  function renderTraceDetails(trace) {
    const featuresList = document.getElementById("trace-features-list");
    clearNode(featuresList);

    if (!trace) {
      document.getElementById("trace-f0").textContent = "0.0000";
      document.getElementById("trace-eta").textContent = "0.0000";
      document.getElementById("trace-treesum").textContent = "0.0000";
      document.getElementById("trace-raw-log-odds").textContent = "0.0000";
      document.getElementById("trace-probs").textContent = "0.5000 / 0.5000";
      document.getElementById("trace-score").textContent = "0.0000";
      document.getElementById("trace-allocation").textContent = "--";
      document.getElementById("trace-market-meta").textContent = "--";
      featuresList.appendChild(el("div", "empty-cell", "No decision traces available."));
      return;
    }

    const pred = trace.prediction || {};
    const f0 = trace.F0 !== undefined ? trace.F0 : pred.f0;
    const eta = trace.eta !== undefined ? trace.eta : pred.eta;
    const treeSum = trace.tree_sum !== undefined ? trace.tree_sum : pred.tree_sum;
    const rawLogOdds = trace.raw_log_odds !== undefined ? trace.raw_log_odds : pred.raw_log_odds;
    const pUp = trace.p_up !== undefined ? trace.p_up : pred.p_up;
    const pDown = trace.p_down !== undefined ? trace.p_down : pred.p_down;

    document.getElementById("trace-f0").textContent = fmtNum(f0, 5);
    document.getElementById("trace-eta").textContent = fmtNum(eta, 4);
    document.getElementById("trace-treesum").textContent = fmtNum(treeSum, 5);
    document.getElementById("trace-raw-log-odds").textContent = fmtNum(rawLogOdds, 5);
    document.getElementById("trace-probs").textContent =
      fmtNum(pUp, 4) + " / " + fmtNum(pDown, 4);
    document.getElementById("trace-score").textContent = fmtNum(trace.score, 4);

    const alloc = trace.allocation;
    if (alloc) {
      document.getElementById("trace-allocation").textContent =
        alloc.status + " " + fmtUsd(alloc.allocated_usd) + " (" + (alloc.reason || "") + ")";
    } else {
      document.getElementById("trace-allocation").textContent = "SKIPPED";
    }

    document.getElementById("trace-market-meta").textContent =
      String(trace.asset || "") + " • " + String(trace.regime || "");

    const topFeatures = trace.top_features || pred.top_features || {};
    const entries = Object.entries(topFeatures)
      .map(([k, v]) => [k, Number(v || 0)])
      .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
      .slice(0, 8);

    if (entries.length === 0) {
      featuresList.appendChild(el("div", "empty-cell", "No feature contributions logged."));
      return;
    }

    const maxAbs = Math.max(1e-6, ...entries.map((e) => Math.abs(e[1])));
    entries.forEach(([fname, val]) => {
      const row = el("div", "feature-contrib-row");
      const nameSpan = el("span", "feature-name mono", fname);
      const barBg = el("div", "feature-bar-bg");
      const barFill = el(
        "div",
        "feature-bar-fill " + (val >= 0 ? "feature-bar-pos" : "feature-bar-neg")
      );
      barFill.style.width = Math.min(100, (Math.abs(val) / maxAbs) * 100).toFixed(1) + "%";
      barBg.appendChild(barFill);

      const valSpan = el(
        "span",
        "feature-val " + (val >= 0 ? "pos" : "neg"),
        (val >= 0 ? "+" : "") + val.toFixed(4)
      );
      row.appendChild(nameSpan);
      row.appendChild(barBg);
      row.appendChild(valSpan);
      featuresList.appendChild(row);
    });
  }

  function renderDecisions(decisions) {
    state.decisions = Array.isArray(decisions) ? decisions : [];
    const selector = document.getElementById("trace-selector");
    clearNode(selector);

    if (state.decisions.length === 0) {
      renderTraceDetails(null);
      return;
    }

    state.decisions.forEach((d, idx) => {
      const opt = document.createElement("option");
      opt.value = String(idx);
      opt.textContent =
        "#" + String(d.cycle_id) + " " + String(d.asset || "") + " (" + String(d.selected_side || "NONE") + ")";
      selector.appendChild(opt);
    });

    if (state.selectedTraceIdx >= state.decisions.length) {
      state.selectedTraceIdx = 0;
    }
    selector.value = String(state.selectedTraceIdx);
    renderTraceDetails(state.decisions[state.selectedTraceIdx]);
  }

  function renderModel(report) {
    state.model = report;
    if (report && report.n_estimators) {
      document.getElementById("kpi-model-trees").textContent =
        String(report.n_estimators) + " trees • η=" + fmtNum(report.eta, 2);
    }
    renderReliabilityChart(report);
    renderImportanceChart(report);
  }

  function renderBacktest(report) {
    state.backtest = report;
    if (report && report.sharpe_ratio !== undefined) {
      document.getElementById("kpi-bt-sharpe").textContent =
        "BT Sharpe: " + fmtNum(report.sharpe_ratio, 2);
    }
  }

  async function fetchJson(url) {
    const resp = await fetch(url, { headers: { Accept: "application/json" } });
    if (!resp.ok) {
      throw new Error("HTTP " + resp.status + " for " + url);
    }
    return resp.json();
  }

  async function refreshAllData() {
    const [summary, equity, opps, trades, decisions, model, backtest] = await Promise.allSettled([
      fetchJson("/api/v1/summary"),
      fetchJson("/api/v1/equity?limit=300"),
      fetchJson("/api/v1/opportunities"),
      fetchJson("/api/v1/trades?limit=100"),
      fetchJson("/api/v1/decisions?limit=50"),
      fetchJson("/api/v1/model"),
      fetchJson("/api/v1/backtest"),
    ]);

    if (summary.status === "fulfilled") {
      renderSummary(summary.value);
    }
    if (equity.status === "fulfilled") {
      state.equity = Array.isArray(equity.value) ? equity.value : [];
      renderEquityChart(state.equity);
      renderCapitalChart(state.equity);
    }
    if (opps.status === "fulfilled") {
      renderOpportunities(opps.value);
    }
    if (trades.status === "fulfilled") {
      renderTrades(trades.value);
    }
    if (decisions.status === "fulfilled") {
      renderDecisions(decisions.value);
    }
    if (model.status === "fulfilled") {
      renderModel(model.value);
    }
    if (backtest.status === "fulfilled") {
      renderBacktest(backtest.value);
    }
  }

  async function refreshSupplementary() {
    const [equity, decisions] = await Promise.allSettled([
      fetchJson("/api/v1/equity?limit=300"),
      fetchJson("/api/v1/decisions?limit=50"),
    ]);
    if (equity.status === "fulfilled") {
      state.equity = Array.isArray(equity.value) ? equity.value : [];
      renderEquityChart(state.equity);
      renderCapitalChart(state.equity);
    }
    if (decisions.status === "fulfilled") {
      renderDecisions(decisions.value);
    }
  }

  function connectWebSocket() {
    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = proto + "//" + window.location.host + "/ws/live";
    setWsStatus("connecting", "CONNECTING");

    let socket;
    try {
      socket = new WebSocket(wsUrl);
    } catch (_err) {
      setWsStatus("offline", "OFFLINE");
      scheduleReconnect();
      return;
    }
    state.ws = socket;

    socket.addEventListener("open", () => {
      state.reconnectDelayMs = 1500;
      setWsStatus("live", "LIVE WS");
    });

    socket.addEventListener("message", (event) => {
      try {
        const payload = JSON.parse(event.data);
        if (payload.summary) {
          renderSummary(payload.summary);
        }
        if (payload.opportunities) {
          renderOpportunities(payload.opportunities);
        }
        if (payload.trades) {
          renderTrades(payload.trades);
        }
      } catch (_err) {
        // Ignore malformed frame
      }
    });

    socket.addEventListener("close", () => {
      setWsStatus("offline", "RECONNECTING");
      scheduleReconnect();
    });

    socket.addEventListener("error", () => {
      setWsStatus("offline", "WS ERROR");
    });
  }

  function scheduleReconnect() {
    const delay = state.reconnectDelayMs;
    state.reconnectDelayMs = Math.min(15000, Math.round(delay * 1.5));
    window.setTimeout(connectWebSocket, delay);
  }

  function bindControls() {
    document.getElementById("filter-status").addEventListener("change", (evt) => {
      state.filters.status = evt.target.value;
      renderTrades(state.trades);
    });
    document.getElementById("filter-asset").addEventListener("change", (evt) => {
      state.filters.asset = evt.target.value;
      renderTrades(state.trades);
    });
    document.getElementById("trace-selector").addEventListener("change", (evt) => {
      state.selectedTraceIdx = Number(evt.target.value || 0);
      renderTraceDetails(state.decisions[state.selectedTraceIdx]);
    });
  }

  document.addEventListener("DOMContentLoaded", () => {
    bindControls();
    refreshAllData();
    connectWebSocket();
    window.setInterval(refreshSupplementary, 10000);
  });
})();
