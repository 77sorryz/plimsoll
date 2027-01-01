(() => {
  "use strict";

  const PALETTE = [
    "#0b8a62", "#1f6fb2", "#c97206", "#8c46b5",
    "#d22f2f", "#14969e", "#6d7f21", "#b8437f",
    "#475569", "#ea580c",
  ];

  const IMPORT_SAMPLES = {
    healthy: {
      losses: [0.68, 0.51, 0.37, 0.24, 0.14, 0.08, 0.04, 0.015, 0.004, 0.0004],
      gradient_norms: {
        "layer0.weight": [0.42, 0.38, 0.31, 0.24, 0.18, 0.12, 0.08, 0.05, 0.02, 0.008],
        "layer1.weight": [0.55, 0.44, 0.35, 0.25, 0.16, 0.10, 0.06, 0.03, 0.015, 0.005],
      },
      zero_grad_fraction: {
        "layer0.weight": [0.1, 0.12, 0.15, 0.18, 0.2, 0.2, 0.22, 0.25, 0.25, 0.25],
        "layer1.weight": [0.0, 0.0, 0.05, 0.05, 0.05, 0.1, 0.1, 0.1, 0.1, 0.1],
      },
    },
    nan: {
      losses: [1.2, 0.95, 2.4, 18.5, 420.0, "NaN", "NaN"],
      gradient_norms: {
        "layer0.weight": [0.3, 0.9, 14.0, 210.0, 5200.0, "NaN", "NaN"],
      },
      zero_grad_fraction: {
        "layer0.weight": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      },
    },
    exploding: {
      losses: [1.0, 0.9, 0.85, 0.82, 0.78, 0.74],
      gradient_norms: {
        "layer0.weight": [0.2, 4.5, 120.0, 2400.0, 8100.0, 15000.0],
        "layer1.weight": [0.4, 2.1, 35.0, 410.0, 920.0, 1100.0],
      },
      zero_grad_fraction: {
        "layer0.weight": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        "layer1.weight": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      },
    },
    dead: {
      losses: [0.69, 0.69, 0.69, 0.69, 0.69, 0.69, 0.69, 0.69],
      gradient_norms: {
        "layer0.weight": [1e-9, 1e-9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      },
      zero_grad_fraction: {
        "layer0.weight": [0.92, 0.95, 0.98, 1.0, 1.0, 1.0, 1.0, 1.0],
      },
    },
  };

  const state = {
    lastImport: null,
    activeTab: "lab",
    meta: null,
    lastRun: null,
    lastGradcheck: null,
    lossScale: "log",
    checkFilter: "all",
    outTab: "text",
    hiddenGradLayers: new Set(),
    hiddenDeadLayers: new Set(),
    activePresetId: "healthy_xor",
  };

  const $ = (id) => document.getElementById(id);

  function fmt(num, digits = 3) {
    if (num === null || num === undefined || Number.isNaN(num)) return "NaN";
    if (!Number.isFinite(num)) return num > 0 ? "Inf" : "-Inf";
    if (num === 0) return "0";
    const abs = Math.abs(num);
    if (abs >= 0.001 && abs < 10000) return num.toPrecision(digits).replace(/\.?0+$/, "");
    return num.toExponential(digits - 1);
  }

  async function postJson(url, body) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const data = await res.json().catch(() => ({ error: `HTTP ${res.status}` }));
    if (!res.ok) throw new Error(data.error || `Request failed (${res.status})`);
    return data;
  }

  function setError(el, message) {
    if (!message) {
      el.hidden = true;
      el.textContent = "";
      return;
    }
    el.hidden = false;
    el.textContent = message;
  }

  function copyText(text, button) {
    if (!text) return;
    const orig = button.textContent;
    const done = () => {
      button.textContent = "Copied!";
      setTimeout(() => { button.textContent = orig; }, 1200);
    };
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(done).catch(() => {});
    } else {
      const ta = document.createElement("textarea");
      ta.value = text;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand("copy");
      ta.remove();
      done();
    }
  }

  // -- Theme ------------------------------------------------------------------
  function initTheme() {
    const saved = localStorage.getItem("plimsoll-theme");
    const theme = saved === "dark" ? "dark" : "light";
    applyTheme(theme);
    $("theme-toggle").addEventListener("click", () => {
      const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
      localStorage.setItem("plimsoll-theme", next);
      applyTheme(next);
    });
  }

  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    $("theme-label").textContent = theme === "dark" ? "Light" : "Dark";
  }

  // -- Tabs -------------------------------------------------------------------
  function initTabs() {
    document.querySelectorAll(".tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const target = btn.dataset.tab;
        document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
        document.querySelectorAll(".tab-panel").forEach((p) => {
          p.classList.toggle("active", p.id === `panel-${target}`);
        });
        if (target === "gradcheck" && !state.lastGradcheck) {
          runGradcheck();
        }
        state.activeTab = target;
        syncGaugeToActiveTab();
      });
    });
  }

  // -- Plimsoll Hull Gauge ----------------------------------------------------
  function updateGauge(verdict, summary) {
    const card = $("gauge-card");
    const pill = $("hero-verdict-pill");
    const water = $("gauge-water");
    const wave = $("gauge-wave");
    const pointer = $("gauge-pointer");
    const caption = $("gauge-caption");

    card.classList.remove("verdict-safe", "verdict-caution", "verdict-overload");
    card.classList.add(`verdict-${verdict}`);
    pill.className = `verdict-pill ${verdict}`;
    pill.textContent = verdict.toUpperCase();

    const levels = { safe: 110, caution: 76, overload: 42 };
    const y = levels[verdict] ?? 110;
    water.setAttribute("y", String(y));
    wave.setAttribute("transform", `translate(0, ${y - 108})`);
    pointer.setAttribute("transform", `translate(0, ${y})`);
    caption.textContent = summary;
  }

  // -- Tooltip ----------------------------------------------------------------
  const tooltip = $("chart-tooltip");
  function showTooltip(event, lines) {
    tooltip.textContent = "";
    lines.forEach((line, idx) => {
      if (idx > 0) tooltip.appendChild(document.createElement("br"));
      tooltip.appendChild(document.createTextNode(line));
    });
    tooltip.hidden = false;
    const pad = 14;
    const rect = tooltip.getBoundingClientRect();
    let left = event.clientX + pad;
    let top = event.clientY + pad;
    if (left + rect.width > window.innerWidth - 8) left = event.clientX - rect.width - pad;
    if (top + rect.height > window.innerHeight - 8) top = event.clientY - rect.height - pad;
    tooltip.style.left = `${left}px`;
    tooltip.style.top = `${top}px`;
  }

  function hideTooltip() {
    tooltip.hidden = true;
  }

  // -- SVG Chart Engine (Zero CDN Dependencies) -------------------------------
  function renderLineChart(container, config) {
    const {
      seriesList,
      scale = "linear",
      yMinFixed = null,
      yMaxFixed = null,
      thresholds = [],
      markerIndices = [],
      yFormatter = (v) => fmt(v, 2),
      emptyText = "No finite data points to plot",
      width = 620,
      height = 230,
    } = config;

    container.textContent = "";
    const pad = { top: 20, right: 18, bottom: 30, left: 68 };
    const plotW = width - pad.left - pad.right;
    const plotH = height - pad.top - pad.bottom;

    const maxLen = Math.max(0, ...seriesList.map((s) => s.values.length));
    if (maxLen === 0) {
      const empty = document.createElement("div");
      empty.className = "chart-empty";
      empty.textContent = "No steps recorded.";
      container.appendChild(empty);
      return;
    }

    const validYs = [];
    for (const s of seriesList) {
      for (const v of s.values) {
        if (v !== null && Number.isFinite(v) && (scale !== "log" || v > 0)) validYs.push(v);
      }
    }
    for (const th of thresholds) {
      if (th.includeInDomain && Number.isFinite(th.value) && (scale !== "log" || th.value > 0)) {
        validYs.push(th.value);
      }
    }

    if (validYs.length === 0) {
      const empty = document.createElement("div");
      empty.className = "chart-empty";
      empty.textContent = emptyText;
      container.appendChild(empty);
      return;
    }

    const isLog = scale === "log";
    const toT = (v) => (isLog ? Math.log10(v) : v);
    const fromT = (t) => (isLog ? Math.pow(10, t) : t);

    let tMin = yMinFixed !== null ? toT(yMinFixed) : Math.min(...validYs.map(toT));
    let tMax = yMaxFixed !== null ? toT(yMaxFixed) : Math.max(...validYs.map(toT));
    if (!Number.isFinite(tMin) || !Number.isFinite(tMax)) {
      tMin = 0;
      tMax = 1;
    }
    if (Math.abs(tMax - tMin) < 1e-12) {
      tMin -= isLog ? 1 : Math.max(0.1, Math.abs(tMin) * 0.2);
      tMax += isLog ? 1 : Math.max(0.1, Math.abs(tMax) * 0.2);
    } else if (yMinFixed === null && yMaxFixed === null) {
      const span = tMax - tMin;
      tMin -= span * 0.06;
      tMax += span * 0.08;
    }

    const xOf = (idx) => (maxLen === 1 ? pad.left + plotW / 2 : pad.left + (idx / (maxLen - 1)) * plotW);
    const yOf = (val) => {
      const clamped = Math.max(tMin, Math.min(tMax, toT(val)));
      return pad.top + (1 - (clamped - tMin) / (tMax - tMin)) * plotH;
    };

    const NS = "http://www.w3.org/2000/svg";
    const el = (tag, attrs = {}) => {
      const node = document.createElementNS(NS, tag);
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
      return node;
    };

    const svg = el("svg", { viewBox: `0 0 ${width} ${height}` });

    // Gridlines & Y ticks
    const yTicks = 4;
    for (let i = 0; i <= yTicks; i++) {
      const frac = i / yTicks;
      const tVal = tMin + frac * (tMax - tMin);
      const y = pad.top + (1 - frac) * plotH;
      svg.appendChild(el("line", {
        x1: pad.left, y1: y, x2: width - pad.right, y2: y,
        stroke: "var(--chart-grid)", "stroke-width": 1,
      }));
      const lbl = el("text", {
        x: pad.left - 8, y: y + 4, "text-anchor": "end",
        fill: "var(--ink-soft)", "font-size": 11.5, "font-family": "var(--mono)",
      });
      lbl.textContent = yFormatter(fromT(tVal));
      svg.appendChild(lbl);
    }

    // X ticks
    const xTickCount = Math.min(5, maxLen - 1);
    const xIndices = maxLen === 1
      ? [0]
      : Array.from({ length: xTickCount + 1 }, (_, i) => Math.round((i / xTickCount) * (maxLen - 1)));
    xIndices.forEach((idx) => {
      const x = xOf(idx);
      const lbl = el("text", {
        x, y: height - 8, "text-anchor": "middle",
        fill: "var(--ink-soft)", "font-size": 11.5, "font-family": "var(--mono)",
      });
      lbl.textContent = String(idx);
      svg.appendChild(lbl);
    });

    // Threshold lines
    thresholds.forEach((th) => {
      if (!Number.isFinite(th.value) || (isLog && th.value <= 0)) return;
      const tVal = toT(th.value);
      if (tVal < tMin || tVal > tMax) return;
      const y = pad.top + (1 - (tVal - tMin) / (tMax - tMin)) * plotH;
      svg.appendChild(el("line", {
        x1: pad.left, y1: y, x2: width - pad.right, y2: y,
        stroke: th.color, "stroke-width": 1.3, "stroke-dasharray": "5 4",
      }));
      if (th.label) {
        const alignLeft = th.align === "left";
        const lbl = el("text", {
          x: alignLeft ? pad.left + 6 : width - pad.right - 4,
          y: y - 5,
          "text-anchor": alignLeft ? "start" : "end",
          fill: th.color, "font-size": 10.5, "font-weight": 700, "font-family": "var(--mono)",
        });
        lbl.textContent = th.label;
        svg.appendChild(lbl);
      }
    });

    // Non-finite step vertical markers
    markerIndices.forEach((marker) => {
      const x = xOf(marker.index);
      svg.appendChild(el("line", {
        x1: x, y1: pad.top, x2: x, y2: pad.top + plotH,
        stroke: "var(--accent-overload)", "stroke-width": 1.6, "stroke-dasharray": "4 3",
      }));
      const lbl = el("text", {
        x: Math.min(x + 4, width - pad.right - 56), y: pad.top + 12,
        fill: "var(--accent-overload)", "font-size": 9.5, "font-weight": 700, "font-family": "var(--mono)",
      });
      lbl.textContent = marker.label;
      svg.appendChild(lbl);
    });

    // Series polylines
    seriesList.forEach((s) => {
      const chunks = [];
      let current = [];
      const stride = Math.max(1, Math.floor(s.values.length / 400));
      for (let i = 0; i < s.values.length; i++) {
        const v = s.values[i];
        const keep = i === 0 || i === s.values.length - 1 || i % stride === 0;
        if (v === null || !Number.isFinite(v) || (isLog && v <= 0)) {
          if (current.length) { chunks.push(current); current = []; }
          continue;
        }
        if (keep) current.push(`${xOf(i).toFixed(1)},${yOf(v).toFixed(1)}`);
      }
      if (current.length) chunks.push(current);
      chunks.forEach((pts) => {
        if (pts.length === 1) {
          const [cx, cy] = pts[0].split(",");
          svg.appendChild(el("circle", { cx, cy, r: 3, fill: s.color }));
        } else {
          svg.appendChild(el("polyline", {
            points: pts.join(" "),
            fill: "none",
            stroke: s.color,
            "stroke-width": s.strokeWidth || 2,
            "stroke-linejoin": "round",
            "stroke-linecap": "round",
          }));
        }
      });
    });

    // Hover crosshair
    const crosshair = el("line", {
      x1: 0, y1: pad.top, x2: 0, y2: pad.top + plotH,
      stroke: "var(--ink-soft)", "stroke-width": 1, "stroke-dasharray": "3 3", visibility: "hidden",
    });
    svg.appendChild(crosshair);

    const overlay = el("rect", {
      x: pad.left, y: pad.top, width: plotW, height: plotH,
      fill: "transparent", style: "cursor: crosshair;",
    });
    overlay.addEventListener("mousemove", (evt) => {
      const rect = svg.getBoundingClientRect();
      const svgX = ((evt.clientX - rect.left) / rect.width) * width;
      const frac = Math.max(0, Math.min(1, (svgX - pad.left) / plotW));
      const idx = maxLen === 1 ? 0 : Math.round(frac * (maxLen - 1));
      const cx = xOf(idx);
      crosshair.setAttribute("x1", String(cx));
      crosshair.setAttribute("x2", String(cx));
      crosshair.setAttribute("visibility", "visible");
      const lines = [`step ${idx}`];
      seriesList.forEach((s) => {
        const tag = s.tags ? s.tags[idx] : null;
        const val = tag ? tag.toUpperCase() : yFormatter(s.values[idx]);
        lines.push(`${s.name}: ${val}`);
      });
      showTooltip(evt, lines);
    });
    overlay.addEventListener("mouseleave", () => {
      crosshair.setAttribute("visibility", "hidden");
      hideTooltip();
    });
    svg.appendChild(overlay);
    container.appendChild(svg);
  }

  // -- Presets & Controls -----------------------------------------------------
  function renderPresets() {
    const list = $("presets-list");
    list.textContent = "";
    (state.meta?.presets || []).forEach((preset) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "preset-btn" + (preset.id === state.activePresetId ? " active" : "");
      btn.title = preset.description;

      const dot = document.createElement("span");
      dot.className = `preset-dot ${preset.expected}`;
      btn.appendChild(dot);
      btn.appendChild(document.createTextNode(preset.label));

      btn.addEventListener("click", () => {
        state.activePresetId = preset.id;
        applyPresetToForm(preset);
        renderPresets();
        runTraining();
      });
      list.appendChild(btn);
    });
  }

  function applyPresetToForm(preset) {
    $("dataset-select").value = preset.dataset;
    $("hidden-input").value = preset.hidden.join(", ");
    $("steps-input").value = String(preset.steps);
    $("lr-input").value = String(preset.lr);
    syncSliderFromLr(preset.lr);
    $("momentum-input").value = String(preset.momentum ?? 0);
    $("clip-input").value = preset.clip_norm ?? "";
    $("seed-input").value = String(preset.seed ?? 0);
    $("th-vanishing").value = "1e-7";
    $("th-exploding").value = "1000";
    $("th-dead").value = "0.9";
    $("th-plateau").value = "0.001";
  }

  function syncSliderFromLr(lr) {
    const safe = Math.max(1e-4, Math.min(31.6, Number(lr) || 1e-4));
    $("lr-slider").value = String(Math.log10(safe).toFixed(2));
    $("lr-badge").textContent = fmt(Number(lr), 3);
  }

  function parseHiddenString(raw) {
    const parts = raw.split(/[,\s]+/).map((p) => p.trim()).filter(Boolean);
    if (!parts.length) throw new Error("Provide at least one hidden layer width, e.g. 8, 8.");
    return parts.map((p) => {
      const n = Number(p);
      if (!Number.isInteger(n) || n < 1 || n > 128) {
        throw new Error(`Invalid hidden layer size "${p}". Use integers between 1 and 128.`);
      }
      return n;
    });
  }

  function readRunPayload() {
    const clipRaw = $("clip-input").value.trim();
    return {
      dataset: $("dataset-select").value,
      hidden: parseHiddenString($("hidden-input").value),
      steps: Number($("steps-input").value),
      lr: Number($("lr-input").value),
      momentum: Number($("momentum-input").value),
      clip_norm: clipRaw === "" ? null : Number(clipRaw),
      seed: Number($("seed-input").value),
      thresholds: {
        vanishing: Number($("th-vanishing").value),
        exploding: Number($("th-exploding").value),
        dead_fraction: Number($("th-dead").value),
        plateau_tolerance: Number($("th-plateau").value),
      },
    };
  }

  async function runTraining() {
    const errEl = $("run-error");
    const btn = $("run-btn");
    setError(errEl, "");
    btn.disabled = true;
    btn.textContent = "Running…";
    try {
      const payload = readRunPayload();
      const data = await postJson("/api/run", payload);
      state.lastRun = data;
      renderRunResult(data);
    } catch (error) {
      setError(errEl, error.message);
    } finally {
      btn.disabled = false;
      btn.textContent = "Run & Diagnose";
    }
  }

  function summarizeVerdict(report, meta) {
    const flags = report.checks.filter((c) => !c.ok);
    if (report.verdict === "safe") {
      return report.converged
        ? `Run converged cleanly in ${report.loss.steps} steps; gradients stayed inside every mark.`
        : `All ${report.checks.length} checks stayed inside their marks over ${report.loss.steps} steps.`;
    }
    const topFlags = flags.slice(0, 3).map((f) => f.name).join(", ");
    if (report.verdict === "overload") {
      const stepNote = meta.non_finite_step !== null ? ` (non-finite at step ${meta.non_finite_step})` : "";
      return `Numerical failure detected${stepNote}: ${topFlags}${flags.length > 3 ? ` +${flags.length - 3} more` : ""}.`;
    }
    return `Learning caution flagged: ${topFlags}${flags.length > 3 ? ` +${flags.length - 3} more` : ""}.`;
  }

  function renderRunResult(data) {
    const { report, series, meta } = data;
    const summary = summarizeVerdict(report, meta);
    updateGauge(report.verdict, summary);

    const banner = $("verdict-banner");
    banner.className = `panel verdict-banner ${report.verdict}`;
    const pill = $("verdict-pill");
    pill.className = `verdict-pill ${report.verdict}`;
    pill.textContent = report.verdict.toUpperCase();

    const conv = $("converged-badge");
    conv.textContent = report.converged ? "converged" : "not converged";
    conv.className = report.converged ? "meta-badge" : "meta-badge neutral";
    $("loss-type-badge").textContent = `${meta.loss_name} · ${meta.steps} steps`;
    $("verdict-summary").textContent = summary;

    const flagCount = report.checks.filter((c) => !c.ok).length;
    $("kpi-first").textContent = fmt(report.loss.first);
    $("kpi-last").textContent = fmt(report.loss.last);
    $("kpi-best").textContent = fmt(meta.best_loss);
    $("kpi-flags").textContent = `${flagCount} / ${report.checks.length}`;
    $("kpi-params").textContent = String(meta.parameter_count);
    $("kpi-time").textContent = `${meta.duration_ms} ms`;

    renderLossChart(data);
    renderGradCharts(data);
    renderChecksTable(report);
    renderRawOutput();
  }

  function renderLossChart(data) {
    const { series, meta } = data;
    const markers = meta.non_finite_step !== null
      ? [{ index: meta.non_finite_step, label: `${(series.loss_tags[meta.non_finite_step] || "nan").toUpperCase()} @ ${meta.non_finite_step}` }]
      : [];
    const thresholds = meta.best_loss !== null && meta.best_loss > 0
      ? [{ value: meta.best_loss, color: "var(--accent-safe)", label: `best ${fmt(meta.best_loss, 2)}`, align: "left", includeInDomain: false }]
      : [];
    $("loss-chart-sub").textContent = meta.non_finite_step !== null
      ? `Non-finite loss first appeared at step ${meta.non_finite_step}`
      : "Hover chart to inspect individual steps";
    renderLineChart($("loss-chart"), {
      seriesList: [{ name: "loss", values: series.losses, tags: series.loss_tags, color: "var(--navy)", strokeWidth: 2.3 }],
      scale: state.lossScale,
      thresholds,
      markerIndices: markers,
      emptyText: "Loss contains no finite positive values for log scale — switch to Linear.",
    });
  }

  function renderLegend(container, names, hiddenSet, onToggle) {
    container.textContent = "";
    names.forEach((name, idx) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "legend-item" + (hiddenSet.has(name) ? " muted" : "");
      const swatch = document.createElement("span");
      swatch.className = "legend-swatch";
      swatch.style.background = PALETTE[idx % PALETTE.length];
      btn.appendChild(swatch);
      btn.appendChild(document.createTextNode(name));
      btn.addEventListener("click", () => onToggle(name));
      container.appendChild(btn);
    });
  }

  function renderGradCharts(data) {
    const { series, meta } = data;
    const gradNames = Object.keys(series.gradient_norms);
    renderLegend($("grad-legend"), gradNames, state.hiddenGradLayers, (name) => {
      if (state.hiddenGradLayers.has(name)) state.hiddenGradLayers.delete(name);
      else state.hiddenGradLayers.add(name);
      renderGradCharts(data);
    });

    const gradSeries = gradNames
      .filter((name) => !state.hiddenGradLayers.has(name))
      .map((name) => ({
        name,
        values: series.gradient_norms[name],
        tags: series.gradient_tags[name],
        color: PALETTE[gradNames.indexOf(name) % PALETTE.length],
        strokeWidth: 1.8,
      }));
    renderLineChart($("grad-chart"), {
      seriesList: gradSeries,
      scale: "log",
      thresholds: [
        { value: meta.thresholds.exploding, color: "var(--accent-overload)", label: `max ${fmt(meta.thresholds.exploding, 2)}`, includeInDomain: false },
        { value: meta.thresholds.vanishing, color: "var(--accent-caution)", label: `min ${fmt(meta.thresholds.vanishing, 2)}`, includeInDomain: false },
      ],
      width: 470,
      height: 215,
      emptyText: "No positive finite gradient norms recorded (try toggling layers).",
    });

    const deadNames = Object.keys(series.zero_grad_fraction);
    renderLegend($("dead-legend"), deadNames, state.hiddenDeadLayers, (name) => {
      if (state.hiddenDeadLayers.has(name)) state.hiddenDeadLayers.delete(name);
      else state.hiddenDeadLayers.add(name);
      renderGradCharts(data);
    });

    const deadSeries = deadNames
      .filter((name) => !state.hiddenDeadLayers.has(name))
      .map((name) => ({
        name,
        values: series.zero_grad_fraction[name],
        color: PALETTE[deadNames.indexOf(name) % PALETTE.length],
        strokeWidth: 1.8,
      }));
    renderLineChart($("dead-chart"), {
      seriesList: deadSeries,
      scale: "linear",
      yMinFixed: 0,
      yMaxFixed: 1,
      yFormatter: (v) => `${Math.round(v * 100)}%`,
      thresholds: [
        { value: meta.thresholds.dead_fraction, color: "var(--accent-caution)", label: `dead ${Math.round(meta.thresholds.dead_fraction * 100)}%`, includeInDomain: true },
      ],
      width: 470,
      height: 215,
      emptyText: "No zero-gradient fraction data available.",
    });
  }

  function checkCategory(name) {
    const prefix = name.split(":")[0];
    if (["finite", "not_diverging", "converging", "no_plateau", "non_empty"].includes(prefix)) return "loss";
    if (prefix === "dead") return "dead";
    return "gradient";
  }

  function renderChecksTable(report) {
    const tbody = $("checks-tbody");
    tbody.textContent = "";
    const filtered = report.checks.filter((c) => {
      if (state.checkFilter === "flagged") return !c.ok;
      if (state.checkFilter === "ok") return c.ok;
      return true;
    });
    const flaggedTotal = report.checks.filter((c) => !c.ok).length;
    $("checks-count").textContent = `${report.checks.length} total checks · ${flaggedTotal} flagged`;

    if (!filtered.length) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 5;
      td.style.color = "var(--ink-soft)";
      td.textContent = "No checks match this filter.";
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }

    filtered.forEach((check) => {
      const tr = document.createElement("tr");

      const statusTd = document.createElement("td");
      const pill = document.createElement("span");
      const severity = ["finite", "not_diverging", "exploding"].includes(check.name.split(":")[0]) ? "overload" : "caution";
      pill.className = `verdict-pill ${check.ok ? "safe" : severity}`;
      pill.textContent = check.ok ? "OK" : "FLAG";
      statusTd.appendChild(pill);

      const nameTd = document.createElement("td");
      const code = document.createElement("code");
      code.textContent = check.name;
      nameTd.appendChild(code);

      const catTd = document.createElement("td");
      const cat = document.createElement("span");
      cat.className = "cat-tag";
      cat.textContent = checkCategory(check.name);
      catTd.appendChild(cat);

      const valTd = document.createElement("td");
      valTd.style.fontFamily = "var(--mono)";
      valTd.textContent = check.value === null ? "—" : fmt(check.value);

      const detailTd = document.createElement("td");
      detailTd.textContent = check.detail;

      tr.append(statusTd, nameTd, catTd, valTd, detailTd);
      tbody.appendChild(tr);
    });
  }

  function buildPythonSnippet(meta) {
    const lossFn = meta.dataset === "blobs" ? "softmax_cross_entropy" : "mse";
    const clipArg = meta.clip_norm !== null ? `, clip_norm=${meta.clip_norm}` : "";
    return [
      "import numpy as np",
      `from plimsoll import ${meta.dataset}, mlp, ${lossFn}, train, diagnose`,
      "",
      `rng = np.random.default_rng(${meta.seed})`,
      meta.dataset === "xor" ? "features, targets = xor()" : `features, targets = ${meta.dataset}(rng)`,
      `model = mlp(features.shape[1], [${meta.hidden.join(", ")}], targets.shape[1], rng)`,
      `run = train(model, ${lossFn}, features, targets, steps=${meta.steps}, learning_rate=${meta.lr}, momentum=${meta.momentum}${clipArg})`,
      `report = diagnose(run, vanishing=${meta.thresholds.vanishing}, exploding=${meta.thresholds.exploding}, dead_fraction=${meta.thresholds.dead_fraction}, plateau_tolerance=${meta.thresholds.plateau_tolerance})`,
      "print(report.text())",
    ].join("\n");
  }

  function renderRawOutput() {
    if (!state.lastRun) return;
    const out = $("raw-output");
    if (state.outTab === "text") out.textContent = state.lastRun.text;
    else if (state.outTab === "json") out.textContent = JSON.stringify(state.lastRun.report, null, 2);
    else out.textContent = buildPythonSnippet(state.lastRun.meta);
  }

  // -- Gradient Check Tab -----------------------------------------------------
  async function runGradcheck() {
    const errEl = $("gc-error");
    const btn = $("gc-run-btn");
    setError(errEl, "");
    btn.disabled = true;
    btn.textContent = "Checking…";
    try {
      const data = await postJson("/api/gradcheck", {
        dataset: $("gc-dataset").value,
        hidden: parseHiddenString($("gc-hidden").value),
        eps: Number($("gc-eps").value),
        max_elements: Number($("gc-samples").value),
        atol: Number($("gc-atol").value),
        rtol: Number($("gc-rtol").value),
        seed: Number($("gc-seed").value),
        simulate_bug: $("gc-simulate-bug").checked,
      });
      state.lastGradcheck = data;
      renderGradcheck(data);
    } catch (error) {
      setError(errEl, error.message);
    } finally {
      btn.disabled = false;
      btn.textContent = "Run Gradient Check";
    }
  }

  function syncGaugeToActiveTab() {
    if (state.activeTab === "gradcheck" && state.lastGradcheck) {
      const { result, meta } = state.lastGradcheck;
      updateGauge(
        result.ok ? "safe" : "overload",
        result.ok
          ? `Gradient check passed across ${result.params.length} tensors.`
          : meta.simulate_bug
            ? "Simulated detached backward() caught by finite differences."
            : "Gradient mismatch detected by finite differences."
      );
      return;
    }
    if (state.activeTab === "import" && state.lastImport) {
      updateGauge(state.lastImport.report.verdict, summarizeVerdict(state.lastImport.report, state.lastImport.meta));
      return;
    }
    if (state.lastRun) {
      updateGauge(state.lastRun.report.verdict, summarizeVerdict(state.lastRun.report, state.lastRun.meta));
    }
  }

  function renderGradcheck(data) {
    const { result, text, meta } = data;
    syncGaugeToActiveTab();
    const banner = $("gc-banner");
    const pill = $("gc-pill");
    banner.className = `panel verdict-banner ${result.ok ? "safe" : "overload"}`;
    pill.className = `verdict-pill ${result.ok ? "safe" : "overload"}`;
    pill.textContent = result.ok ? "OK" : "FAILED";
    $("gc-time").textContent = `${meta.duration_ms} ms`;
    $("gc-summary").textContent = result.ok
      ? `All ${result.params.length} parameter tensors matched central finite differences.`
      : meta.simulate_bug
        ? "Simulated detached backward() caught immediately by finite differences."
        : "Gradient mismatch detected — inspect failing parameters below.";
    $("gc-output").textContent = text;

    const tbody = $("gc-tbody");
    tbody.textContent = "";
    result.params.forEach((p) => {
      const tr = document.createElement("tr");

      const st = document.createElement("td");
      const badge = document.createElement("span");
      badge.className = `verdict-pill ${p.ok ? "safe" : "overload"}`;
      badge.textContent = p.ok ? "OK" : "FAIL";
      st.appendChild(badge);

      const nm = document.createElement("td");
      const code = document.createElement("code");
      code.textContent = p.name;
      nm.appendChild(code);

      const absTd = document.createElement("td");
      absTd.style.fontFamily = "var(--mono)";
      absTd.textContent = fmt(p.max_abs_error);

      const relTd = document.createElement("td");
      relTd.style.fontFamily = "var(--mono)";
      relTd.textContent = fmt(p.max_rel_error);

      const smTd = document.createElement("td");
      smTd.style.fontFamily = "var(--mono)";
      smTd.textContent = String(p.samples);

      const barTd = document.createElement("td");
      const track = document.createElement("div");
      track.className = "error-bar-track";
      const fill = document.createElement("div");
      fill.className = `error-bar-fill ${p.ok ? "safe" : "overload"}`;
      const mag = p.max_abs_error === null ? 1 : Math.min(1, Math.max(0.04, (Math.log10(Math.max(p.max_abs_error, 1e-12)) + 12) / 12));
      fill.style.width = `${Math.round(mag * 100)}%`;
      track.appendChild(fill);
      barTd.appendChild(track);

      tr.append(st, nm, absTd, relTd, smTd, barTd);
      tbody.appendChild(tr);
    });
  }

  // -- Diagnose JSON Tab ------------------------------------------------------
  async function runImportDiagnose() {
    const errEl = $("json-error");
    setError(errEl, "");
    try {
      const parsed = JSON.parse($("json-input").value);
      const data = await postJson("/api/diagnose", parsed);
      state.lastImport = data;
      const { report, series, text, meta } = data;
      syncGaugeToActiveTab();
      const banner = $("import-banner");
      const pill = $("import-pill");
      banner.className = `panel verdict-banner ${report.verdict}`;
      pill.className = `verdict-pill ${report.verdict}`;
      pill.textContent = report.verdict.toUpperCase();
      $("import-steps").textContent = `${report.loss.steps} steps`;
      $("import-summary").textContent = summarizeVerdict(report, meta);
      $("import-output").textContent = text;
      renderLineChart($("import-loss-chart"), {
        seriesList: [{ name: "loss", values: series.losses, tags: series.loss_tags, color: "var(--navy)", strokeWidth: 2.3 }],
        scale: "linear",
        markerIndices: meta.non_finite_step !== null ? [{ index: meta.non_finite_step, label: `BAD @ ${meta.non_finite_step}` }] : [],
        height: 210,
      });
    } catch (error) {
      setError(errEl, error.message);
    }
  }

  // -- Modules Guide ----------------------------------------------------------
  function renderModules() {
    const wrap = $("module-list");
    wrap.textContent = "";
    (state.meta?.modules || []).forEach((m) => {
      const card = document.createElement("div");
      card.className = "module-card";
      const code = document.createElement("code");
      code.textContent = `src/plimsoll/${m.name}`;
      const p = document.createElement("p");
      p.textContent = m.role;
      card.append(code, p);
      wrap.appendChild(card);
    });
  }

  // -- Wiring -----------------------------------------------------------------
  function bindEvents() {
    $("lr-slider").addEventListener("input", (e) => {
      const val = Math.pow(10, Number(e.target.value));
      const rounded = Number(val.toPrecision(2));
      $("lr-input").value = String(rounded);
      $("lr-badge").textContent = fmt(rounded, 3);
      state.activePresetId = null;
      renderPresets();
    });
    $("lr-input").addEventListener("input", (e) => {
      syncSliderFromLr(Number(e.target.value));
      state.activePresetId = null;
      renderPresets();
    });

    $("run-form").addEventListener("submit", (e) => {
      e.preventDefault();
      runTraining();
    });
    $("reset-btn").addEventListener("click", () => {
      const healthy = state.meta?.presets?.[0];
      if (healthy) {
        state.activePresetId = healthy.id;
        applyPresetToForm(healthy);
        renderPresets();
        runTraining();
      }
    });

    document.querySelectorAll("[data-loss-scale]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.lossScale = btn.dataset.lossScale;
        document.querySelectorAll("[data-loss-scale]").forEach((b) => b.classList.toggle("active", b === btn));
        if (state.lastRun) renderLossChart(state.lastRun);
      });
    });

    document.querySelectorAll("[data-check-filter]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.checkFilter = btn.dataset.checkFilter;
        document.querySelectorAll("[data-check-filter]").forEach((b) => b.classList.toggle("active", b === btn));
        if (state.lastRun) renderChecksTable(state.lastRun.report);
      });
    });

    document.querySelectorAll("[data-out-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.outTab = btn.dataset.outTab;
        document.querySelectorAll("[data-out-tab]").forEach((b) => b.classList.toggle("active", b === btn));
        renderRawOutput();
      });
    });

    $("copy-cli-btn").addEventListener("click", (e) => {
      if (state.lastRun) copyText(state.lastRun.meta.cli_command, e.currentTarget);
    });
    $("copy-output-btn").addEventListener("click", (e) => {
      copyText($("raw-output").textContent, e.currentTarget);
    });
    $("download-json-btn").addEventListener("click", () => {
      if (!state.lastRun) return;
      const blob = new Blob([JSON.stringify(state.lastRun.report, null, 2)], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `plimsoll-report-${state.lastRun.report.verdict}.json`;
      a.click();
      URL.revokeObjectURL(url);
    });

    $("gradcheck-form").addEventListener("submit", (e) => {
      e.preventDefault();
      runGradcheck();
    });
    $("gc-copy-cli").addEventListener("click", (e) => {
      if (state.lastGradcheck) copyText(state.lastGradcheck.meta.cli_command, e.currentTarget);
    });

    document.querySelectorAll("[data-sample]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sample = IMPORT_SAMPLES[btn.dataset.sample];
        $("json-input").value = JSON.stringify(sample, null, 2);
        runImportDiagnose();
      });
    });
    $("diagnose-json-btn").addEventListener("click", runImportDiagnose);
  }

  async function boot() {
    initTheme();
    initTabs();
    bindEvents();
    $("json-input").value = JSON.stringify(IMPORT_SAMPLES.nan, null, 2);
    try {
      const res = await fetch("/api/meta");
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      state.meta = await res.json();
      $("version-pill").textContent = `v${state.meta.version}`;
      renderPresets();
      renderModules();
      await runTraining();
    } catch (error) {
      const status = $("server-status");
      status.classList.add("offline");
      status.textContent = "API offline";
      setError($("run-error"), `Could not reach local plimsoll API: ${error.message}`);
    }
  }

  boot();
})();
