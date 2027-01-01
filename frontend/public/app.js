// Copyright 2026 alrikkk
// SPDX-License-Identifier: Apache-2.0

const SVG_NS = "http://www.w3.org/2000/svg";
const THEME_KEY = "sionna-link-lab-theme";

const apiStatusEl = document.getElementById("api-status");
const themeToggleBtn = document.getElementById("theme-toggle");
const themeLabelEl = document.getElementById("theme-label");
const formEl = document.getElementById("sim-form");
const ofdmFormEl = document.getElementById("ofdm-form");
const neuralFormEl = document.getElementById("neural-form");
const impairmentsFormEl = document.getElementById("impairments-form");
const mimoFormEl = document.getElementById("mimo-form");
const constellationCardEl = document.getElementById("constellation-card");
const constellationChartEl = document.getElementById("constellation-chart");
const constellationMetaEl = document.getElementById("constellation-meta");
const modeTabs = document.querySelectorAll(".mode-tab");
const modePanels = document.querySelectorAll(".mode-panel");
const runBtn = document.getElementById("run-btn");
const compareBtn = document.getElementById("compare-btn");
const compareLdpcBtn = document.getElementById("compare-ldpc-btn");
const compareHarqBtn = document.getElementById("compare-harq-btn");
const overlayRunsBtn = document.getElementById("overlay-runs-btn");
const loadConfigBtn = document.getElementById("load-config-btn");
const exportCsvBtn = document.getElementById("export-csv-btn");
const exportJsonBtn = document.getElementById("export-json-btn");
const exportPyBtn = document.getElementById("export-py-btn");
const exportMcsBtn = document.getElementById("export-mcs-btn");
const exportSvgBtn = document.getElementById("export-svg-btn");
const exportPngBtn = document.getElementById("export-png-btn");
const copyLatexBtn = document.getElementById("copy-latex-btn");
const deleteRunBtn = document.getElementById("delete-run-btn");
const diffBoxEl = document.getElementById("diff-box");
const axisToggleBtn = document.getElementById("axis-toggle-btn");
const lab6gFormEl = document.getElementById("lab6g-form");
let xAxisMode = "ebno";
const refreshRunsBtn = document.getElementById("refresh-runs-btn");
const formErrorEl = document.getElementById("form-error");
const runsListEl = document.getElementById("runs-list");
const chartEl = document.getElementById("ber-chart");
const chartTitleEl = document.getElementById("chart-title");
const chartMetaEl = document.getElementById("chart-meta");
const chartLegendEl = document.getElementById("chart-legend");
const tooltipEl = document.getElementById("tooltip");
const warningsBoxEl = document.getElementById("warnings-box");
const metadataCardEl = document.getElementById("metadata-card");
const metadataGridEl = document.getElementById("metadata-grid");
const tableBodyEl = document.querySelector("#results-table tbody");
const zoomInBtn = document.getElementById("zoom-in-btn");
const zoomOutBtn = document.getElementById("zoom-out-btn");
const zoomResetBtn = document.getElementById("zoom-reset-btn");
const metricBtns = document.querySelectorAll(".metric-btn");
let chartMetric = "ber";

function bitsPerSym(mod) {
  if (mod === "16qam") return 4;
  if (mod === "64qam") return 6;
  if (mod === "256qam") return 8;
  if (mod === "1024qam") return 10;
  return 2;
}

function displayX(run, ebnoDb) {
  if (xAxisMode === "esno") {
    const k = bitsPerSym(run.request?.modulation);
    const rate = run.coding === "ldpc" || run.coding === "polar" ? Number(run.coderate || 0.5) : 1.0;
    return ebnoDb + 10 * Math.log10(Math.max(0.01, k * rate));
  }
  return ebnoDb;
}

function interpEbnoAtTarget(points, target, field = "observed_ber") {
  const valid = points
    .filter((p) => p[field] !== null && p[field] !== undefined && p[field] > 0)
    .sort((a, b) => a.ebno_db - b.ebno_db);
  for (let i = 0; i < valid.length - 1; i++) {
    const a = valid[i];
    const b = valid[i + 1];
    const va = a[field];
    const vb = b[field];
    if ((va >= target && vb <= target) || (va <= target && vb >= target)) {
      const la = Math.log10(va);
      const lb = Math.log10(vb);
      const lt = Math.log10(target);
      const frac = Math.abs(lb - la) > 1e-12 ? (lt - la) / (lb - la) : 0;
      return a.ebno_db + frac * (b.ebno_db - a.ebno_db);
    }
  }
  return null;
}

function handleExportPy() {
  if (!currentRuns.length) return;
  const r = currentRuns[0].request;
  const script = [
    "#!/usr/bin/env python3",
    `# Reproduces Sionna Link Lab run ${currentRuns[0].id}`,
    "from sionna_link_lab.models import SimulationRequest",
    "from sionna_link_lab.simulator import run_simulation",
    "",
    "req = SimulationRequest(",
    `    modulation=${JSON.stringify(r.modulation)},`,
    `    coding=${JSON.stringify(r.coding || "uncoded")},`,
    `    code_rate=${Number(r.code_rate ?? 0.5)},`,
    `    channel=${JSON.stringify(r.channel || "awgn")},`,
    `    ebno_db_start=${Number(r.ebno_db_start ?? 0)},`,
    `    ebno_db_stop=${Number(r.ebno_db_stop ?? 8)},`,
    `    ebno_db_step=${Number(r.ebno_db_step ?? 1)},`,
    `    bit_count=${Number(r.bit_count ?? 100000)},`,
    `    ldpc_iterations=${Number(r.ldpc_iterations ?? 20)},`,
    `    ldpc_k=${Number(r.ldpc_k ?? 500)},`,
    `    polar_decoder_type=${JSON.stringify(r.polar_decoder_type || "SCL")},`,
    `    rician_k_db=${Number(r.rician_k_db ?? 6)},`,
    `    target_errors=${r.target_errors ?? "None"},`,
    `    harq_max_tx=${Number(r.harq_max_tx ?? 1)},`,
    `    seed=${Number(r.seed ?? 42)},`,
    ")",
    "run = run_simulation(req)",
    'print(f"BER points: {len(run.points)}, runtime={run.runtime_seconds}s")',
    "for p in run.points:",
    '    print(f"  {p.ebno_db:5.1f} dB | BER={p.observed_ber:.3e} | BLER={p.observed_bler}")',
  ].join("\n");
  downloadBlob(`repro_${currentRuns[0].id.slice(0, 8)}.py`, script, "text/x-python;charset=utf-8");
}

function handleExportMcs() {
  if (!currentRuns.length) return;
  const targets = [0.1, 0.01, 0.001];
  const lines = ["run_id,modulation,coding,coderate,metric,target_err_rate,min_ebno_db"];
  for (const run of currentRuns) {
    const useBler = run.points.some((p) => p.observed_bler !== null && p.observed_bler !== undefined);
    const field = useBler ? "observed_bler" : "observed_ber";
    for (const t of targets) {
      const db = interpEbnoAtTarget(run.points, t, field);
      lines.push(
        [
          run.id.slice(0, 8),
          run.request.modulation,
          run.coding,
          Number(run.coderate || 1).toFixed(4),
          useBler ? "BLER" : "BER",
          t,
          db !== null ? db.toFixed(2) : "",
        ].join(",")
      );
    }
  }
  downloadBlob(`mcs_table_${currentRuns[0].id.slice(0, 8)}.csv`, lines.join("\n"), "text/csv;charset=utf-8");
}

async function handleLab6gSubmit(event) {
  event.preventDefault();
  showFormError("");
  const btn = lab6gFormEl.querySelector("button[type=submit]");
  btn.disabled = true;
  try {
    const fd = new FormData(lab6gFormEl);
    const exp = String(fd.get("lab_experiment"));
    const mod = String(fd.get("modulation") || "qpsk");
    const cdlModel = String(fd.get("cdl_model") || "A");
    const seed = Number(fd.get("seed") || 42);
    const param = Number(fd.get("param") || 32);

    if (exp === "papr") {
      const res = await apiJson("/api/experiments/papr", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ modulation: mod, fft_size: 64, num_symbols: 512, seed }),
      });
      const r1 = makeSyntheticRun("ofdm-papr", mod, "uncoded", "papr", seed, 0, `OFDM (med ${res.ofdm_median_papr_db} dB)`,
        res.points.map((p) => ({ ebno_db: p.threshold_db, bit_count: res.num_symbols, error_count: Math.round(p.ofdm_ccdf * res.num_symbols), observed_ber: p.ofdm_ccdf, theoretical_ber: 0, theoretical_sigma: 0, low_error_warning: null })));
      const r2 = makeSyntheticRun("dfts-papr", mod, "uncoded", "papr", seed, 0, `DFT-s-OFDM (med ${res.dfts_median_papr_db} dB)`,
        res.points.map((p) => ({ ebno_db: p.threshold_db, bit_count: res.num_symbols, error_count: Math.round(p.dfts_ofdm_ccdf * res.num_symbols), observed_ber: p.dfts_ofdm_ccdf, theoretical_ber: 0, theoretical_sigma: 0, low_error_warning: null })));
      renderRuns([r1, r2]);
      chartTitleEl.textContent = `PAPR CCDF (${mod.toUpperCase()}) — OFDM vs. DFT-s-OFDM`;
    } else if (exp === "otfs") {
      const res = await apiJson("/api/experiments/otfs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ modulation: mod, speed_mps: param || 120, seed }),
      });
      const r1 = makeSyntheticRun("otfs", mod, "uncoded", "otfs", seed, res.runtime_seconds, `OTFS (${res.speed_mps} m/s)`,
        res.points.map((p) => ({ ebno_db: p.ebno_db, bit_count: 10000, error_count: Math.round(p.otfs_ber * 10000), observed_ber: p.otfs_ber, theoretical_ber: 0, theoretical_sigma: 0, low_error_warning: null })));
      const r2 = makeSyntheticRun("otfs-ofdm", mod, "uncoded", "ofdm", seed, res.runtime_seconds, `OFDM (${res.speed_mps} m/s)`,
        res.points.map((p) => ({ ebno_db: p.ebno_db, bit_count: 10000, error_count: Math.round(p.ofdm_ber * 10000), observed_ber: p.ofdm_ber, theoretical_ber: 0, theoretical_sigma: 0, low_error_warning: null })));
      renderRuns([r1, r2]);
      chartTitleEl.textContent = `OTFS vs. OFDM (${mod.toUpperCase()}) — Doubly-Selective (${res.speed_mps} m/s)`;
    } else if (exp === "cdl") {
      const res = await apiJson("/api/experiments/cdl", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ modulation: mod, cdl_model: cdlModel, speed_mps: Math.max(0, Math.min(300, param || 3)), seed }),
      });
      const r1 = makeSyntheticRun(`cdl-${cdlModel.toLowerCase()}`, mod, "uncoded", `cdl-${cdlModel.toLowerCase()}`, seed, res.runtime_seconds, `CDL-${cdlModel} 1×2 (${res.speed_mps} m/s)`,
        res.points.map((p) => ({ ebno_db: p.ebno_db, bit_count: 10000, error_count: Math.round(p.ber * 10000), observed_ber: p.ber, theoretical_ber: 0, theoretical_sigma: 0, low_error_warning: null })));
      renderRuns([r1]);
      chartTitleEl.textContent = `3GPP CDL-${cdlModel} (${mod.toUpperCase()}) Spatial 1×2 SIMO-OFDM (${res.speed_mps} m/s)`;
    } else if (exp === "ris") {
      const nEl = Math.max(4, Math.min(128, Math.round(param || 32)));
      const res = await apiJson("/api/experiments/ris", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ modulation: mod, num_elements: nEl, seed }),
      });
      const r1 = makeSyntheticRun("ris-rand", mod, "uncoded", "ris", seed, 0, `Random RIS (N=${nEl})`,
        res.points.map((p) => ({ ebno_db: p.ebno_db, bit_count: 60000, error_count: Math.round(p.random_ris_ber * 60000), observed_ber: p.random_ris_ber, theoretical_ber: 0, theoretical_sigma: 0, low_error_warning: null })));
      const r2 = makeSyntheticRun("ris-coh", mod, "uncoded", "ris", seed, 0, `Coherent RIS (N=${nEl})`,
        res.points.map((p) => ({ ebno_db: p.ebno_db, bit_count: 60000, error_count: Math.round(p.coherent_ris_ber * 60000), observed_ber: p.coherent_ris_ber, theoretical_ber: 0, theoretical_sigma: 0, low_error_warning: null })));
      renderRuns([r1, r2]);
      chartTitleEl.textContent = `RIS Phase Alignment (${mod.toUpperCase()}) — Random vs. Coherent (N=${nEl})`;
    } else if (exp === "mu-mimo") {
      const res = await apiJson("/api/experiments/mu-mimo", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ seed }),
      });
      const r1 = makeSyntheticRun("mu-zf", mod, "uncoded", "mu-mimo", seed, 0, "MU-MIMO ZF (bps/Hz)",
        res.points.map((p) => ({ ebno_db: p.snr_db, bit_count: 1000, error_count: 0, observed_ber: p.zf_sum_rate_bps_hz, theoretical_ber: 0, theoretical_sigma: 0, low_error_warning: null })));
      const r2 = makeSyntheticRun("mu-mmse", mod, "uncoded", "mu-mimo", seed, 0, "MU-MIMO MMSE (bps/Hz)",
        res.points.map((p) => ({ ebno_db: p.snr_db, bit_count: 1000, error_count: 0, observed_ber: p.mmse_sum_rate_bps_hz, theoretical_ber: 0, theoretical_sigma: 0, low_error_warning: null })));
      renderRuns([r1, r2]);
      chartTitleEl.textContent = "2-User MU-MIMO Sum-Rate (bps/Hz) — ZF vs. MMSE";
    } else if (exp === "shaping") {
      const steps = Math.max(20, Math.min(400, Math.round(param || 120)));
      const res = await apiJson("/api/experiments/shaping", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ebno_db: 10.0, train_steps: steps, seed }),
      });
      currentRuns = [];
      chartEl.innerHTML = "";
      chartLegendEl.innerHTML = "";
      warningsBoxEl.hidden = true;
      metadataCardEl.hidden = true;
      tableBodyEl.innerHTML = `<tr><td colspan="7" class="muted center">Learned 16-pt constellation shown above (${res.train_steps} steps @ ${res.ebno_db} dB).</td></tr>`;
      renderConstellation(res.learned_constellation || [], res.ebno_db, `Shaped BER ${res.shaped_ber_at_ebno} vs uniform ${res.uniform_ber_at_ebno}`);
      chartTitleEl.textContent = `Geometric Shaping (16-pt) — Shaped BER ${res.shaped_ber_at_ebno} vs. Uniform ${res.uniform_ber_at_ebno}`;
      chartMetaEl.textContent = `${res.train_steps} steps @ ${res.ebno_db} dB · learned constellation shown below.`;
    }
  } catch (err) {
    showFormError(err.message);
  } finally {
    btn.disabled = false;
  }
}

function goodputBitsPerSym(run, pt) {
  const k = bitsPerSym(run.request?.modulation);
  const rate = run.coding === "ldpc" ? Number(run.coderate || 0.5) : 1.0;
  const fail =
    pt.observed_bler !== null && pt.observed_bler !== undefined
      ? pt.observed_bler
      : pt.observed_ber;
  return Math.max(0, rate * k * (1 - fail));
}

function pointMetricValue(run, pt) {
  if (chartMetric === "bler") {
    return pt.observed_bler !== null && pt.observed_bler !== undefined ? pt.observed_bler : null;
  }
  if (chartMetric === "goodput") {
    return goodputBitsPerSym(run, pt);
  }
  return pt.observed_ber;
}

const CHART_W = 760;
const CHART_H = 390;
const CHART_PAD = { top: 22, right: 28, bottom: 52, left: 78 };

let activeRunId = null;
let selectedRunIds = new Set();
let currentRuns = [];
let fullView = null;
let view = null;
let dragState = null;

function getThemeColors() {
  const cs = getComputedStyle(document.documentElement);
  return {
    qpsk: cs.getPropertyValue("--qpsk").trim() || "#0a84ff",
    "16qam": cs.getPropertyValue("--qam16").trim() || "#d97706",
    "64qam": cs.getPropertyValue("--qam64").trim() || "#30a46c",
    grid: cs.getPropertyValue("--grid").trim() || "#27272b",
    axis: cs.getPropertyValue("--axis").trim() || "#52525a",
    text: cs.getPropertyValue("--text").trim() || "#f2f2f3",
    muted: cs.getPropertyValue("--muted").trim() || "#9a9aa2",
    chartBg: cs.getPropertyValue("--chart-bg").trim() || "#141416",
    warn: cs.getPropertyValue("--warn").trim() || "#d4a72c",
  };
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  themeLabelEl.textContent = theme === "dark" ? "Light" : "Dark";
  try {
    localStorage.setItem(THEME_KEY, theme);
  } catch {
    // ignore storage errors
  }
  if (currentRuns.length) {
    renderLegend(currentRuns);
    renderChart(currentRuns);
  }
}

function initTheme() {
  let saved = null;
  try {
    saved = localStorage.getItem(THEME_KEY);
  } catch {
    saved = null;
  }
  const preferred = window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
  applyTheme(saved === "light" || saved === "dark" ? saved : preferred);
}

function el(tag, attrs = {}, text = null) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) {
    node.setAttribute(k, String(v));
  }
  if (text !== null) node.textContent = text;
  return node;
}

function fmtBer(val) {
  if (val === 0) return "0.000000";
  return val < 1e-3 ? val.toExponential(2) : val.toFixed(6);
}

function wilsonCI95(errors, n) {
  if (!n || n <= 0) return [0, 0];
  const z = 1.95996398454;
  const z2 = z * z;
  const p = errors / n;
  const denom = 1 + z2 / n;
  const center = (p + z2 / (2 * n)) / denom;
  const half = (z * Math.sqrt((p * (1 - p) + z2 / (4 * n)) / n)) / denom;
  return [Math.max(0, center - half), Math.min(1, center + half)];
}

function handleLoadIntoForm() {
  if (!currentRuns.length) return;
  const run = currentRuns[0];
  const req = run.request || {};
  const setVal = (id, val) => {
    const node = document.getElementById(id);
    if (node && val !== undefined && val !== null) node.value = String(val);
  };
  setVal("modulation", req.modulation);
  let codingVal = run.coding || req.coding || "uncoded";
  if (codingVal === "ldpc") {
    const r = Number(run.coderate || req.code_rate || 0.5);
    if (Math.abs(r - 2 / 3) < 0.03) codingVal = "ldpc-2-3";
    else if (Math.abs(r - 3 / 4) < 0.03) codingVal = "ldpc-3-4";
    else if (Math.abs(r - 5 / 6) < 0.03) codingVal = "ldpc-5-6";
    else codingVal = "ldpc";
  } else if (codingVal === "polar") {
    codingVal = req.polar_decoder_type === "SC" ? "polar-sc" : "polar-scl";
  }
  setVal("coding", codingVal);
  setVal("harq-max-tx", req.harq_max_tx ?? 1);
  setVal("ldpc-iterations", req.ldpc_iterations ?? 20);
  setVal("ldpc-k", req.ldpc_k ?? 500);
  const ch = ["awgn", "rayleigh", "rician"].includes(run.channel)
    ? run.channel
    : req.channel || "awgn";
  setVal("channel", ch);
  setVal("ebno-start", req.ebno_db_start);
  setVal("ebno-stop", req.ebno_db_stop);
  setVal("ebno-step", req.ebno_db_step);
  setVal("bit-count", req.bit_count);
  setVal("target-errors", req.target_errors ?? "");
  setVal("seed", req.seed);
  setVal("label", run.label || "");
  modeTabs.forEach((t) => t.classList.toggle("active", t.dataset.mode === "link"));
  modePanels.forEach((p) => {
    p.hidden = p.dataset.panel !== "link";
  });
  formEl.scrollIntoView({ behavior: "smooth", block: "nearest" });
}

function setBusy(busy) {
  runBtn.disabled = busy;
  compareBtn.disabled = busy;
  compareLdpcBtn.disabled = busy;
  if (compareHarqBtn) compareHarqBtn.disabled = busy;
  runBtn.textContent = busy ? "Running…" : "Run Simulation";
}

function updateOverlayButton() {
  const n = selectedRunIds.size;
  overlayRunsBtn.textContent = `Overlay (${n})`;
  overlayRunsBtn.disabled = n < 2;
}

function hslToRgbHex(h, s, l) {
  const c = (1 - Math.abs(2 * l - 1)) * s;
  const x = c * (1 - Math.abs(((h / 60) % 2) - 1));
  const m = l - c / 2;
  let r = 0, g = 0, b = 0;
  if (h < 60) [r, g, b] = [c, x, 0];
  else if (h < 120) [r, g, b] = [x, c, 0];
  else if (h < 180) [r, g, b] = [0, c, x];
  else if (h < 240) [r, g, b] = [0, x, c];
  else if (h < 300) [r, g, b] = [x, 0, c];
  else [r, g, b] = [c, 0, x];
  const toHex = (v) => Math.round((v + m) * 255).toString(16).padStart(2, "0");
  return `#${toHex(r)}${toHex(g)}${toHex(b)}`;
}

// 64 maximally-distinct hues ordered with golden-angle separation (zero collisions
// for the first 64 runs). Lightness/saturation adapt automatically to light/dark mode.
const DISTINCT_64_HUES = Array.from({ length: 64 }, (_, i) => (i * 137.508) % 360);
const runColorSlot = new Map();

function assignRunColors(runs) {
  // Preserve existing assignments for already-seen IDs; assign lowest unused slot to new ones.
  const used = new Set();
  const visible = new Set(runs.map((r) => r.id));
  for (const [id, slot] of runColorSlot.entries()) {
    if (!visible.has(id)) runColorSlot.delete(id);
    else used.add(slot);
  }
  for (const run of runs) {
    if (runColorSlot.has(run.id)) continue;
    let slot = 0;
    while (used.has(slot) && slot < 64) slot++;
    if (slot >= 64) slot = runColorSlot.size % 64;
    runColorSlot.set(run.id, slot);
    used.add(slot);
  }
}

function runColor(runId) {
  const key = String(runId || "default");
  if (!runColorSlot.has(key)) {
    const used = new Set(runColorSlot.values());
    let slot = 0;
    while (used.has(slot) && slot < 64) slot++;
    if (slot >= 64) slot = runColorSlot.size % 64;
    runColorSlot.set(key, slot);
  }
  const slot = runColorSlot.get(key) % 64;
  const hue = DISTINCT_64_HUES[slot];
  const isLight = document.documentElement.getAttribute("data-theme") === "light";
  // Vary saturation/lightness subtly across the 64 slots for even stronger separation.
  const band = Math.floor(slot / 16);
  const lightness = isLight
    ? [0.38, 0.30, 0.46, 0.34][band]
    : [0.60, 0.72, 0.52, 0.66][band];
  const saturation = isLight
    ? [0.85, 0.72, 0.90, 0.62][band]
    : [0.86, 0.92, 0.75, 0.68][band];
  return hslToRgbHex(hue, saturation, lightness);
}

function runDisplayName(run) {
  const mod = run.request.modulation.toUpperCase();
  const codingTag =
    run.coding === "ldpc"
      ? `LDPC r=${Number(run.coderate || 0.5).toFixed(2)}`
      : "uncoded";
  const shortId = run.id ? run.id.slice(0, 6) : "";
  if (run.label) return `${run.label} (${shortId})`;
  return `${mod} ${codingTag} · ${run.channel.toUpperCase()} (${shortId})`;
}

function seriesColor(run, idx, colors) {
  if (run && run.id) return runColor(run.id);
  const palette = [colors.qpsk, colors["16qam"], colors["64qam"], colors.axis];
  return colors[run.request.modulation] || palette[idx % palette.length];
}

function showFormError(message) {
  if (!message) {
    formErrorEl.hidden = true;
    formErrorEl.textContent = "";
    return;
  }
  formErrorEl.hidden = false;
  formErrorEl.textContent = message;
}

function parseCodingOption(raw) {
  const val = String(raw || "uncoded");
  if (val === "ldpc-2-3") return { coding: "ldpc", code_rate: 2 / 3 };
  if (val === "ldpc-3-4") return { coding: "ldpc", code_rate: 0.75 };
  if (val === "ldpc-5-6") return { coding: "ldpc", code_rate: 5 / 6 };
  if (val === "polar-scl") return { coding: "polar", code_rate: 0.5, polar_decoder_type: "SCL" };
  if (val === "polar-sc") return { coding: "polar", code_rate: 0.5, polar_decoder_type: "SC" };
  if (val === "ldpc") return { coding: "ldpc", code_rate: 0.5 };
  return { coding: "uncoded", code_rate: 0.5 };
}

function readFormPayload() {
  const fd = new FormData(formEl);
  const labelRaw = String(fd.get("label") || "").trim();
  const targetRaw = String(fd.get("target_errors") || "").trim();
  const { coding, code_rate, polar_decoder_type } = parseCodingOption(fd.get("coding"));
  return {
    modulation: String(fd.get("modulation")),
    coding,
    code_rate,
    ldpc_iterations: Number(fd.get("ldpc_iterations") || 20),
    ldpc_k: Number(fd.get("ldpc_k") || 500),
    polar_decoder_type: polar_decoder_type || "SCL",
    harq_max_tx: Number(fd.get("harq_max_tx") || 1),
    channel: String(fd.get("channel") || "awgn"),
    ebno_db_start: Number(fd.get("ebno_db_start")),
    ebno_db_stop: Number(fd.get("ebno_db_stop")),
    ebno_db_step: Number(fd.get("ebno_db_step")),
    bit_count: Number(fd.get("bit_count")),
    target_errors: targetRaw ? Number(targetRaw) : null,
    seed: Number(fd.get("seed")),
    label: labelRaw || null,
  };
}

async function apiJson(url, options = {}) {
  const res = await fetch(url, options);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = Array.isArray(data.detail)
      ? data.detail.map((d) => d.msg).join("; ")
      : data.detail || `Request failed (${res.status})`;
    throw new Error(detail);
  }
  return data;
}

async function checkHealth() {
  try {
    const data = await apiJson("/health");
    apiStatusEl.className = "status-pill status-ok";
    apiStatusEl.innerHTML = `<span class="status-ring" aria-hidden="true"></span><span>API online (v${escapeHtml(data.version)})</span>`;
  } catch {
    apiStatusEl.className = "status-pill status-error";
    apiStatusEl.innerHTML = `<span class="status-ring" aria-hidden="true"></span><span>API offline</span>`;
  }
}

async function loadRunsList() {
  try {
    const runs = await apiJson("/api/simulations?limit=30");
    if (!runs.length) {
      runsListEl.innerHTML = `<p class="muted">No saved runs yet.</p>`;
      return;
    }
    runsListEl.innerHTML = "";
    const colors = getThemeColors();
    const visibleIds = new Set(runs.map((r) => r.id));
    selectedRunIds = new Set([...selectedRunIds].filter((id) => visibleIds.has(id)));
    assignRunColors(runs);
    updateOverlayButton();

    for (const run of runs) {
      const row = document.createElement("div");
      row.className = "run-row";

      const check = document.createElement("input");
      check.type = "checkbox";
      check.className = "run-check";
      check.checked = selectedRunIds.has(run.id);
      check.title = "Select to overlay saved runs";
      check.addEventListener("change", () => {
        if (check.checked) selectedRunIds.add(run.id);
        else selectedRunIds.delete(run.id);
        updateOverlayButton();
        if (selectedRunIds.size >= 1) {
          handleOverlaySelected();
        }
      });

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `run-item${run.id === activeRunId ? " active" : ""}`;
      const codingTag =
        run.coding === "ldpc"
          ? "LDPC"
          : run.coding === "polar"
            ? "Polar"
            : "uncoded";
      const color = runColor(run.id);
      if (run.id === activeRunId || selectedRunIds.has(run.id)) {
        btn.style.borderColor = color;
      }
      btn.innerHTML = `
        <div class="run-item-top">
          <span style="display:inline-flex;align-items:center;gap:6px;">
            <span style="width:8px;height:8px;border-radius:50%;background:${color};flex:0 0 auto;"></span>
            <span>${escapeHtml(run.label || `${run.modulation.toUpperCase()} ${codingTag}`)}</span>
          </span>
          <span style="color:${color}">${escapeHtml(run.modulation.toUpperCase())}</span>
        </div>
        <div class="run-item-sub">
          ${escapeHtml(run.channel.toUpperCase())} · ${escapeHtml(codingTag)} · ${escapeHtml(run.ebno_db_start)}–${escapeHtml(run.ebno_db_stop)} dB · seed ${escapeHtml(run.seed)} · ${escapeHtml(run.id.slice(0, 6))}
        </div>
      `;
      btn.addEventListener("click", () => openSavedRun(run.id));

      const delBtn = document.createElement("button");
      delBtn.type = "button";
      delBtn.className = "run-delete-btn";
      delBtn.title = "Delete saved run";
      delBtn.setAttribute("aria-label", "Delete saved run");
      delBtn.textContent = "×";
      delBtn.addEventListener("click", (evt) => {
        evt.stopPropagation();
        deleteSingleSavedRun(run.id);
      });

      row.append(check, btn, delBtn);
      runsListEl.appendChild(row);
    }
  } catch (err) {
    runsListEl.innerHTML = `<p class="error-text">${escapeHtml(err.message)}</p>`;
  }
}

function escapeHtml(str) {
  return String(str).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;",
    "<": "&lt;",
    ">": "&gt;",
    '"': "&quot;",
    "'": "&#39;",
  })[ch]);
}

async function openSavedRun(runId) {
  showFormError("");
  try {
    const run = await apiJson(`/api/simulations/${encodeURIComponent(runId)}`);
    activeRunId = run.id;
    renderRuns([run]);
    await loadRunsList();
  } catch (err) {
    showFormError(err.message);
  }
}

async function handleRunSubmit(event) {
  event.preventDefault();
  showFormError("");
  setBusy(true);
  try {
    const payload = readFormPayload();
    const run = await apiJson("/api/simulations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    activeRunId = run.id;
    renderRuns([run]);
    await loadRunsList();
  } catch (err) {
    showFormError(err.message);
  } finally {
    setBusy(false);
  }
}

async function handleCompare() {
  showFormError("");
  setBusy(true);
  try {
    const base = readFormPayload();
    if (base.bit_count % 4 !== 0) {
      throw new Error("bit_count must be a multiple of 4 to compare QPSK and 16-QAM.");
    }
    const labelSuffix = base.label ? ` (${base.label})` : "";
    const qpskRun = await apiJson("/api/simulations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...base, modulation: "qpsk", label: `Compare QPSK${labelSuffix}` }),
    });
    const qam16Run = await apiJson("/api/simulations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...base, modulation: "16qam", label: `Compare 16-QAM${labelSuffix}` }),
    });
    activeRunId = qam16Run.id;
    renderRuns([qpskRun, qam16Run]);
    await loadRunsList();
  } catch (err) {
    showFormError(err.message);
  } finally {
    setBusy(false);
  }
}

async function handleCompareLdpc() {
  showFormError("");
  setBusy(true);
  try {
    const base = readFormPayload();
    const k = base.ldpc_k || 500;
    if (base.bit_count % k !== 0) {
      throw new Error(`bit_count must be a multiple of ldpc_k (${k}) to compare LDPC vs. uncoded.`);
    }
    const labelSuffix = base.label ? ` (${base.label})` : "";
    const uncodedRun = await apiJson("/api/simulations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...base, coding: "uncoded", label: `Uncoded ${base.modulation.toUpperCase()}${labelSuffix}` }),
    });
    const ldpcRun = await apiJson("/api/simulations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...base, coding: "ldpc", label: `LDPC ${base.modulation.toUpperCase()}${labelSuffix}` }),
    });
    activeRunId = ldpcRun.id;
    renderRuns([uncodedRun, ldpcRun]);
    await loadRunsList();
  } catch (err) {
    showFormError(err.message);
  } finally {
    setBusy(false);
  }
}

async function handleCompareHarq() {
  showFormError("");
  setBusy(true);
  try {
    const base = readFormPayload();
    const coding = base.coding === "polar" ? "polar" : "ldpc";
    const k = coding === "polar" ? 100 : base.ldpc_k || 500;
    if (base.bit_count % k !== 0) {
      throw new Error(`bit_count must be a multiple of ${k} for ${coding.toUpperCase()} HARQ compare.`);
    }
    const labelSuffix = base.label ? ` (${base.label})` : "";
    const tx1 = await apiJson("/api/simulations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...base, coding, harq_max_tx: 1, label: `${coding.toUpperCase()} 1 TX${labelSuffix}` }),
    });
    const tx3 = await apiJson("/api/simulations", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ...base, coding, harq_max_tx: 3, label: `${coding.toUpperCase()} HARQ 3 TX${labelSuffix}` }),
    });
    activeRunId = tx3.id;
    renderRuns([tx1, tx3]);
    await loadRunsList();
  } catch (err) {
    showFormError(err.message);
  } finally {
    setBusy(false);
  }
}

function downloadBlob(filename, content, mimeType) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function handleExportJson() {
  if (!currentRuns.length) return;
  const payload = currentRuns.length === 1 ? currentRuns[0] : currentRuns;
  const name = `sionna-run-${currentRuns[0].id.slice(0, 8)}.json`;
  downloadBlob(name, JSON.stringify(payload, null, 2), "application/json");
}

function serializeChartSvg() {
  const clone = chartEl.cloneNode(true);
  clone.setAttribute("xmlns", SVG_NS);
  clone.setAttribute("width", String(CHART_W));
  clone.setAttribute("height", String(CHART_H));
  clone.setAttribute("font-family", "-apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif");
  const colors = getThemeColors();
  const bg = document.createElementNS(SVG_NS, "rect");
  bg.setAttribute("x", "0");
  bg.setAttribute("y", "0");
  bg.setAttribute("width", String(CHART_W));
  bg.setAttribute("height", String(CHART_H));
  bg.setAttribute("fill", colors.chartBg);
  clone.insertBefore(bg, clone.firstChild);
  return new XMLSerializer().serializeToString(clone);
}

function handleExportSvg() {
  if (!currentRuns.length) return;
  const svgStr = serializeChartSvg();
  const name = `sionna-ber-${currentRuns[0].id.slice(0, 8)}.svg`;
  downloadBlob(name, svgStr, "image/svg+xml;charset=utf-8");
}

function handleExportPng() {
  if (!currentRuns.length) return;
  const svgStr = serializeChartSvg();
  const svgBlob = new Blob([svgStr], { type: "image/svg+xml;charset=utf-8" });
  const url = URL.createObjectURL(svgBlob);
  const img = new Image();
  img.onload = () => {
    const scale = 2;
    const canvas = document.createElement("canvas");
    canvas.width = CHART_W * scale;
    canvas.height = CHART_H * scale;
    const ctx = canvas.getContext("2d");
    ctx.scale(scale, scale);
    ctx.drawImage(img, 0, 0, CHART_W, CHART_H);
    URL.revokeObjectURL(url);
    canvas.toBlob((blob) => {
      if (!blob) return;
      const pngUrl = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = pngUrl;
      a.download = `sionna-ber-${currentRuns[0].id.slice(0, 8)}.png`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(pngUrl);
    }, "image/png");
  };
  img.onerror = () => {
    URL.revokeObjectURL(url);
    showFormError("Failed to export PNG from SVG chart.");
  };
  img.src = url;
}

function latexEscape(str) {
  return String(str).replace(/[\\&%$#_{}]/g, (ch) => `\\${ch}`);
}

function buildLatexTable(runs) {
  const first = runs[0];
  const caption =
    runs.length === 1
      ? `BER vs. $E_b/N_0$ for ${latexEscape(first.request.modulation.toUpperCase())} (${latexEscape(first.coding)}, ${latexEscape(first.channel.toUpperCase())}, seed=${first.request.seed}).`
      : `BER vs. $E_b/N_0$ comparison (${runs.length} runs, Sionna Link Lab).`;
  const lines = [
    "\\begin{table}[htbp]",
    "\\centering",
    `\\caption{${caption}}`,
    "\\label{tab:sionna-ber}",
    "\\begin{tabular}{llrrrrr}",
    "\\toprule",
    "Run & Mod. & $E_b/N_0$ (dB) & Bits & Errors & Obs. BER & Theory BER \\\\",
    "\\midrule",
  ];
  for (const run of runs) {
    const mod = latexEscape(run.request.modulation.toUpperCase());
    const tag = latexEscape((run.label || `${run.coding} ${run.channel}`).slice(0, 24));
    for (const pt of run.points) {
      const flag = pt.low_error_warning ? "$^*$" : "";
      const theory = pt.theoretical_ber > 0 ? fmtBer(pt.theoretical_ber) : "---";
      lines.push(
        `${tag} & ${mod} & ${pt.ebno_db.toFixed(1)} & ${pt.bit_count.toLocaleString("en-US")} & ${pt.error_count.toLocaleString("en-US")} & ${fmtBer(pt.observed_ber)}${flag} & ${theory} \\\\`
      );
    }
  }
  lines.push("\\bottomrule", "\\end{tabular}", "\\end{table}");
  return lines.join("\n");
}

async function handleCopyLatex() {
  if (!currentRuns.length) return;
  const tex = buildLatexTable(currentRuns);
  try {
    await navigator.clipboard.writeText(tex);
    const orig = copyLatexBtn.textContent;
    copyLatexBtn.textContent = "Copied!";
    setTimeout(() => {
      copyLatexBtn.textContent = orig;
    }, 1500);
  } catch {
    downloadBlob(`sionna-ber-${currentRuns[0].id.slice(0, 8)}.tex`, tex, "application/x-tex;charset=utf-8");
  }
}

function handleExportCsv() {
  if (!currentRuns.length) return;
  const header = [
    "run_id",
    "modulation",
    "coding",
    "channel",
    "seed",
    "ebno_db",
    "bit_count",
    "error_count",
    "observed_ber",
    "ci95_low",
    "ci95_high",
    "block_count",
    "block_error_count",
    "observed_bler",
    "theoretical_ber",
    "low_error_warning",
  ];
  const lines = [header.join(",")];
  for (const run of currentRuns) {
    for (const pt of run.points) {
      const [ciLow, ciHigh] = wilsonCI95(pt.error_count, pt.bit_count);
      lines.push(
        [
          run.id,
          run.request.modulation,
          run.coding,
          run.channel,
          run.request.seed,
          pt.ebno_db,
          pt.bit_count,
          pt.error_count,
          pt.observed_ber,
          ciLow.toExponential(4),
          ciHigh.toExponential(4),
          pt.block_count ?? "",
          pt.block_error_count ?? "",
          pt.observed_bler ?? "",
          pt.theoretical_ber,
          pt.low_error_warning ? `"${pt.low_error_warning.replace(/"/g, '""')}"` : "",
        ].join(",")
      );
    }
  }
  const name = `sionna-run-${currentRuns[0].id.slice(0, 8)}.csv`;
  downloadBlob(name, lines.join("\n"), "text/csv;charset=utf-8");
}

async function deleteSingleSavedRun(runId) {
  showFormError("");
  try {
    const res = await fetch(`/api/simulations/${encodeURIComponent(runId)}`, {
      method: "DELETE",
    });
    if (!res.ok && res.status !== 404) {
      const data = await res.json().catch(() => ({}));
      throw new Error(data.detail || `Delete failed (${res.status})`);
    }
    selectedRunIds.delete(runId);
    const remaining = currentRuns.filter((r) => r.id !== runId);
    if (remaining.length > 0 && remaining.length !== currentRuns.length) {
      activeRunId = remaining.length === 1 ? remaining[0].id : null;
      renderRuns(remaining);
    } else if (remaining.length === 0 && currentRuns.length > 0) {
      currentRuns = [];
      activeRunId = null;
      fullView = null;
      view = null;
      chartEl.innerHTML = "";
      chartLegendEl.innerHTML = "";
      warningsBoxEl.hidden = true;
      metadataCardEl.hidden = true;
      constellationCardEl.hidden = true;
      chartTitleEl.textContent = "Bit-Error Rate (BER) vs. Eb/N0";
      chartMetaEl.textContent = "Run a simulation or pick a saved run to plot simulated vs. theoretical BER.";
      tableBodyEl.innerHTML = `<tr><td colspan="7" class="muted center">No data loaded.</td></tr>`;
    }
    await loadRunsList();
  } catch (err) {
    showFormError(err.message);
  }
}

async function handleDeleteCurrentRun() {
  if (!currentRuns.length) return;
  showFormError("");
  try {
    for (const run of currentRuns) {
      const res = await fetch(`/api/simulations/${encodeURIComponent(run.id)}`, {
        method: "DELETE",
      });
      if (!res.ok && res.status !== 404) {
        const data = await res.json().catch(() => ({}));
        throw new Error(data.detail || `Delete failed (${res.status})`);
      }
    }
    currentRuns = [];
    activeRunId = null;
    fullView = null;
    view = null;
    chartEl.innerHTML = "";
    chartLegendEl.innerHTML = "";
    warningsBoxEl.hidden = true;
    metadataCardEl.hidden = true;
    chartTitleEl.textContent = "Bit-Error Rate (BER) vs. Eb/N0";
    chartMetaEl.textContent = "Run a simulation or pick a saved run to plot simulated vs. theoretical BER.";
    tableBodyEl.innerHTML = `<tr><td colspan="7" class="muted center">No data loaded.</td></tr>`;
    await loadRunsList();
  } catch (err) {
    showFormError(err.message);
  }
}

async function handleOverlaySelected() {
  if (selectedRunIds.size < 1) return;
  showFormError("");
  try {
    const loaded = [];
    for (const id of selectedRunIds) {
      loaded.push(await apiJson(`/api/simulations/${encodeURIComponent(id)}`));
    }
    activeRunId = loaded.length === 1 ? loaded[0].id : null;
    renderRuns(loaded);
    await loadRunsList();
  } catch (err) {
    showFormError(err.message);
  }
}

function makeSyntheticRun(id, mod, coding, channel, seed, runtime, label, points) {
  return {
    id,
    created_at: new Date().toISOString(),
    label,
    coding,
    coderate: 1.0,
    channel,
    device: "cpu",
    request: { modulation: mod, coding, channel, bit_count: points[0]?.bit_count || 0, seed },
    points,
    package_versions: {},
    runtime_seconds: runtime,
    warnings: [],
  };
}

async function handleOfdmSubmit(event) {
  event.preventDefault();
  showFormError("");
  const btn = ofdmFormEl.querySelector("button[type=submit]");
  btn.disabled = true;
  try {
    const fd = new FormData(ofdmFormEl);
    const csiMode = String(fd.get("csi_mode") || "perfect");
    const speedMps = Number(fd.get("speed_mps") || 3);
    const payload = {
      modulation: String(fd.get("modulation")),
      tdl_model: String(fd.get("tdl_model")),
      ebno_db_start: Number(fd.get("ebno_db_start")),
      ebno_db_stop: Number(fd.get("ebno_db_stop")),
      ebno_db_step: Number(fd.get("ebno_db_step")),
      batch_size: Number(fd.get("batch_size")),
      delay_spread_ns: Number(fd.get("delay_spread_ns")),
      speed_mps: speedMps,
      perfect_csi: csiMode === "perfect",
      csi_mode: csiMode,
      seed: Number(fd.get("seed")),
    };
    const res = await apiJson("/api/experiments/ofdm", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const modeLabel = (res.csi_mode || csiMode).toUpperCase();
    const run = makeSyntheticRun(
      `ofdm-${res.tdl_model}-${modeLabel}`,
      res.modulation,
      "uncoded",
      `TDL-${res.tdl_model}`,
      res.seed,
      res.runtime_seconds,
      `OFDM TDL-${res.tdl_model} (${modeLabel}, ${res.speed_mps} m/s)`,
      res.points.map((p) => ({
        ebno_db: p.ebno_db,
        bit_count: p.bit_count,
        error_count: p.error_count,
        observed_ber: p.ber,
        theoretical_ber: 0,
        theoretical_sigma: 0,
        low_error_warning: p.error_count < 100 ? "low errors" : null,
      }))
    );
    activeRunId = res.run_id || null;
    renderRuns([run]);
    chartTitleEl.textContent = `${res.modulation.toUpperCase()} — OFDM + 3GPP TDL-${res.tdl_model} (${modeLabel}, ${res.speed_mps} m/s)`;
    await loadRunsList();
  } catch (err) {
    showFormError(err.message);
  } finally {
    btn.disabled = false;
  }
}

async function handleNeuralSubmit(event) {
  event.preventDefault();
  showFormError("");
  const btn = neuralFormEl.querySelector("button[type=submit]");
  btn.disabled = true;
  try {
    const fd = new FormData(neuralFormEl);
    const payload = {
      modulation: String(fd.get("modulation")),
      ebno_db_start: Number(fd.get("ebno_db_start")),
      ebno_db_stop: Number(fd.get("ebno_db_stop")),
      ebno_db_step: Number(fd.get("ebno_db_step")),
      train_steps: Number(fd.get("train_steps")),
      eval_bits: Number(fd.get("eval_bits")),
      seed: Number(fd.get("seed")),
    };
    const res = await apiJson("/api/experiments/neural-demapper", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const clsRun = makeSyntheticRun(
      "classical-app",
      res.modulation,
      "uncoded",
      "awgn",
      payload.seed,
      res.train_seconds,
      "Classical APP",
      res.points.map((p) => ({
        ebno_db: p.ebno_db,
        bit_count: payload.eval_bits,
        error_count: Math.round(p.classical_ber * payload.eval_bits),
        observed_ber: p.classical_ber,
        theoretical_ber: 0,
        theoretical_sigma: 0,
        low_error_warning: null,
      }))
    );
    const nnRun = makeSyntheticRun(
      "neural-mlp",
      res.modulation,
      "ldpc",
      "awgn",
      payload.seed,
      res.train_seconds,
      `Neural MLP (${res.parameter_count} params)`,
      res.points.map((p) => ({
        ebno_db: p.ebno_db,
        bit_count: payload.eval_bits,
        error_count: Math.round(p.neural_ber * payload.eval_bits),
        observed_ber: p.neural_ber,
        theoretical_ber: 0,
        theoretical_sigma: 0,
        low_error_warning: null,
      }))
    );
    activeRunId = res.run_id || null;
    renderRuns([clsRun, nnRun]);
    chartTitleEl.textContent = `${res.modulation.toUpperCase()} — Classical APP vs. Neural Demapper (${res.parameter_count} params)`;
    chartMetaEl.textContent = `Trained in ${res.train_seconds.toFixed(2)}s · ${payload.eval_bits.toLocaleString()} eval bits/point · CPU`;
    chartLegendEl.innerHTML = `
      <span class="legend-item"><span class="swatch" style="background:var(--qpsk)"></span>Classical APP</span>
      <span class="legend-item"><span class="swatch" style="background:var(--qam16)"></span>Neural MLP</span>
    `;
    await loadRunsList();
  } catch (err) {
    showFormError(err.message);
  } finally {
    btn.disabled = false;
  }
}

async function handleImpairmentsSubmit(event) {
  event.preventDefault();
  showFormError("");
  const btn = impairmentsFormEl.querySelector("button[type=submit]");
  btn.disabled = true;
  try {
    const fd = new FormData(impairmentsFormEl);
    const adcRaw = String(fd.get("adc_bits") || "").trim();
    const paRaw = String(fd.get("pa_backoff_db") || "").trim();
    const payload = {
      modulation: String(fd.get("modulation")),
      ebno_db_start: Number(fd.get("ebno_db_start")),
      ebno_db_stop: Number(fd.get("ebno_db_stop")),
      ebno_db_step: Number(fd.get("ebno_db_step")),
      bit_count: Number(fd.get("bit_count")),
      phase_noise_std_rad: Number(fd.get("phase_noise_std_rad")),
      adc_bits: adcRaw ? Number(adcRaw) : null,
      pa_backoff_db: paRaw ? Number(paRaw) : null,
      cfo_rad_per_sym: Number(fd.get("cfo_rad_per_sym") || 0),
      iq_phase_deg: Number(fd.get("iq_phase_deg") || 0),
      seed: Number(fd.get("seed")),
    };
    const res = await apiJson("/api/experiments/impairments", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const idealRun = makeSyntheticRun(
      "ideal",
      res.modulation,
      "uncoded",
      "awgn",
      res.seed,
      0,
      "Ideal AWGN",
      res.points.map((p) => ({
        ebno_db: p.ebno_db,
        bit_count: payload.bit_count,
        error_count: Math.round(p.ideal_ber * payload.bit_count),
        observed_ber: p.ideal_ber,
        theoretical_ber: 0,
        theoretical_sigma: 0,
        low_error_warning: null,
      }))
    );
    const impRun = makeSyntheticRun(
      "impaired",
      res.modulation,
      "ldpc",
      "awgn",
      res.seed,
      0,
      "Impaired",
      res.points.map((p) => ({
        ebno_db: p.ebno_db,
        bit_count: payload.bit_count,
        error_count: Math.round(p.impaired_ber * payload.bit_count),
        observed_ber: p.impaired_ber,
        theoretical_ber: 0,
        theoretical_sigma: 0,
        low_error_warning: null,
        evm_pct: p.evm_pct,
        evm_db: p.evm_db,
      }))
    );
    activeRunId = res.run_id || null;
    renderRuns([idealRun, impRun]);
    const tags = [];
    if (res.phase_noise_std_rad > 0) tags.push(`phase noise ${res.phase_noise_std_rad} rad`);
    if (res.adc_bits) tags.push(`${res.adc_bits}-bit ADC`);
    if (res.pa_backoff_db !== null && res.pa_backoff_db !== undefined) tags.push(`PA ${res.pa_backoff_db} dB`);
    if (res.cfo_rad_per_sym) tags.push(`CFO ${res.cfo_rad_per_sym}`);
    if (res.iq_phase_deg) tags.push(`I/Q ${res.iq_phase_deg}°`);
    const lastPt = res.points[res.points.length - 1];
    const evmNote = lastPt && lastPt.evm_pct !== undefined ? ` · EVM ${lastPt.evm_pct}% (${lastPt.evm_db} dB)` : "";
    chartTitleEl.textContent = `${res.modulation.toUpperCase()} — Ideal vs. RF Impaired (${tags.join(", ") || "none"})${evmNote}`;
    chartLegendEl.innerHTML = `
      <span class="legend-item"><span class="swatch" style="background:var(--qpsk)"></span>Ideal AWGN</span>
      <span class="legend-item"><span class="swatch" style="background:var(--qam16)"></span>Impaired</span>
    `;
    renderConstellation(res.constellation || [], res.constellation_ebno_db, tags.join(", "));
    await loadRunsList();
  } catch (err) {
    showFormError(err.message);
  } finally {
    btn.disabled = false;
  }
}

function renderConstellation(samples, ebnoDb, label) {
  if (!samples.length) {
    constellationCardEl.hidden = true;
    return;
  }
  constellationCardEl.hidden = false;
  constellationMetaEl.textContent = `${samples.length} impaired I/Q samples @ ${ebnoDb} dB${label ? ` (${label})` : ""}`;
  constellationChartEl.innerHTML = "";
  const colors = getThemeColors();

  const W = 360;
  const H = 320;
  const cx = W / 2;
  const cy = H / 2;
  const maxVal = Math.max(
    1.5,
    ...samples.map((p) => Math.max(Math.abs(p.i), Math.abs(p.q)))
  ) * 1.1;
  const scale = (Math.min(W, H) / 2 - 28) / maxVal;

  constellationChartEl.appendChild(
    el("line", { x1: 24, x2: W - 24, y1: cy, y2: cy, stroke: colors.axis, "stroke-width": 1 })
  );
  constellationChartEl.appendChild(
    el("line", { x1: cx, x2: cx, y1: 18, y2: H - 18, stroke: colors.axis, "stroke-width": 1 })
  );
  constellationChartEl.appendChild(
    el("text", { x: W - 22, y: cy - 6, fill: colors.muted, "font-size": 10, "text-anchor": "end" }, "I")
  );
  constellationChartEl.appendChild(
    el("text", { x: cx + 6, y: 24, fill: colors.muted, "font-size": 10 }, "Q")
  );
  for (const pt of samples) {
    constellationChartEl.appendChild(
      el("circle", {
        cx: cx + pt.i * scale,
        cy: cy - pt.q * scale,
        r: 2.3,
        fill: colors["16qam"],
        opacity: 0.72,
      })
    );
  }
}

async function handleMimoSubmit(event) {
  event.preventDefault();
  showFormError("");
  const btn = mimoFormEl.querySelector("button[type=submit]");
  btn.disabled = true;
  try {
    const fd = new FormData(mimoFormEl);
    const payload = {
      modulation: String(fd.get("modulation")),
      ebno_db_start: Number(fd.get("ebno_db_start")),
      ebno_db_stop: Number(fd.get("ebno_db_stop")),
      ebno_db_step: Number(fd.get("ebno_db_step")),
      bit_count: Number(fd.get("bit_count")),
      seed: Number(fd.get("seed")),
    };
    const res = await apiJson("/api/experiments/mimo", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const sisoRun = makeSyntheticRun(
      "siso",
      res.modulation,
      "uncoded",
      "rayleigh",
      res.seed,
      res.runtime_seconds,
      "SISO Rayleigh",
      res.points.map((p) => ({
        ebno_db: p.ebno_db,
        bit_count: res.bit_count,
        error_count: Math.round(p.siso_ber * res.bit_count),
        observed_ber: p.siso_ber,
        theoretical_ber: 0,
        theoretical_sigma: 0,
        low_error_warning: null,
      }))
    );
    const mimoRun = makeSyntheticRun(
      "alamouti-2x2",
      res.modulation,
      "ldpc",
      "rayleigh",
      res.seed,
      res.runtime_seconds,
      "2x2 Alamouti STBC",
      res.points.map((p) => ({
        ebno_db: p.ebno_db,
        bit_count: res.bit_count,
        error_count: Math.round(p.alamouti_2x2_ber * res.bit_count),
        observed_ber: p.alamouti_2x2_ber,
        theoretical_ber: 0,
        theoretical_sigma: 0,
        low_error_warning: null,
      }))
    );
    const muxRun = makeSyntheticRun(
      "spatial-mux-2x2",
      res.modulation,
      "uncoded",
      "rayleigh",
      res.seed,
      res.runtime_seconds,
      "2x2 Spatial Mux (ZF)",
      res.points.map((p) => ({
        ebno_db: p.ebno_db,
        bit_count: res.bit_count,
        error_count: Math.round((p.spatial_mux_2x2_ber || 0) * res.bit_count),
        observed_ber: p.spatial_mux_2x2_ber || 0,
        theoretical_ber: 0,
        theoretical_sigma: 0,
        low_error_warning: null,
      }))
    );
    const lmmseRun = makeSyntheticRun(
      "lmmse-mux-2x2",
      res.modulation,
      "uncoded",
      "rayleigh",
      res.seed,
      res.runtime_seconds,
      "2x2 Spatial Mux (LMMSE)",
      res.points.map((p) => ({
        ebno_db: p.ebno_db,
        bit_count: res.bit_count,
        error_count: Math.round((p.lmmse_mux_2x2_ber || 0) * res.bit_count),
        observed_ber: p.lmmse_mux_2x2_ber || 0,
        theoretical_ber: 0,
        theoretical_sigma: 0,
        low_error_warning: null,
      }))
    );
    activeRunId = res.run_id || null;
    renderRuns([sisoRun, mimoRun, muxRun, lmmseRun]);
    const condNote = res.mean_cond_number ? ` · mean κ(H)=${res.mean_cond_number}` : "";
    chartTitleEl.textContent = `${res.modulation.toUpperCase()} — SISO vs. Alamouti vs. ZF / LMMSE Mux`;
    chartMetaEl.textContent = `${res.bit_count.toLocaleString()} bits/point · seed ${res.seed} · ${res.runtime_seconds.toFixed(3)}s on CPU${condNote}`;
    chartLegendEl.innerHTML = `
      <span class="legend-item"><span class="swatch" style="background:${runColor("siso")}"></span>SISO Rayleigh</span>
      <span class="legend-item"><span class="swatch" style="background:${runColor("alamouti-2x2")}"></span>2×2 Alamouti STBC</span>
      <span class="legend-item"><span class="swatch" style="background:${runColor("spatial-mux-2x2")}"></span>2×2 Spatial Mux (ZF)</span>
      <span class="legend-item"><span class="swatch" style="background:${runColor("lmmse-mux-2x2")}"></span>2×2 Spatial Mux (LMMSE)</span>
    `;
    await loadRunsList();
  } catch (err) {
    showFormError(err.message);
  } finally {
    btn.disabled = false;
  }
}

function renderRuns(runs) {
  if (!runs.length) return;
  constellationCardEl.hidden = true;
  currentRuns = runs;
  fullView = computeFullView(runs);
  view = { ...fullView };

  const isCompare = runs.length > 1;
  const codingLabel = (r) => (r.coding === "ldpc" ? "5G LDPC r=1/2" : "Uncoded");
  const channelLabel = (r) =>
    r.channel === "rayleigh" ? "Rayleigh" : r.channel === "rician" ? "Rician" : "AWGN";

  if (runs.length > 2) {
    chartTitleEl.textContent = `Overlay: ${runs.length} Saved Runs`;
    chartMetaEl.textContent = runs
      .map((r) => `${r.request.modulation.toUpperCase()} ${r.coding}/${channelLabel(r)}`)
      .join(" · ");
  } else if (isCompare) {
    const [a, b] = runs;
    if (a.request.modulation === b.request.modulation && a.coding !== b.coding) {
      chartTitleEl.textContent = `${a.request.modulation.toUpperCase()} — Uncoded vs. 5G LDPC r=1/2 (${channelLabel(a)})`;
    } else if (a.channel !== b.channel) {
      chartTitleEl.textContent = `${a.request.modulation.toUpperCase()} — ${channelLabel(a)} vs. ${channelLabel(b)}`;
    } else {
      chartTitleEl.textContent = `${a.request.modulation.toUpperCase()} vs. ${b.request.modulation.toUpperCase()} (${codingLabel(a)}, ${channelLabel(a)})`;
    }
    chartMetaEl.textContent = `${a.request.bit_count.toLocaleString()} bits/batch · seed ${a.request.seed} · CPU`;
  } else {
    chartTitleEl.textContent = `${runs[0].request.modulation.toUpperCase()} (${codingLabel(runs[0])}, ${channelLabel(runs[0])}) — Simulated vs. Theory*`;
    chartMetaEl.textContent = `${runs[0].request.bit_count.toLocaleString()} bits/batch · seed ${runs[0].request.seed} · ${runs[0].runtime_seconds.toFixed(3)}s on ${runs[0].device}`;
  }

  renderLegend(runs);
  renderChart(runs);
  renderWarnings(runs);
  renderMetadata(runs);
  renderTable(runs);
}

function computeFullView(runs) {
  const xs = runs.flatMap((r) => r.points.map((p) => displayX(r, p.ebno_db)));
  const allPoints = runs.flatMap((r) => r.points);
  const rawXMin = Math.min(...xs);
  const rawXMax = Math.max(...xs);
  const xSpan = rawXMax - rawXMin;
  const xMin = xSpan === 0 ? rawXMin - 0.5 : rawXMin - xSpan * 0.03;
  const xMax = xSpan === 0 ? rawXMax + 0.5 : rawXMax + xSpan * 0.03;

  const positiveYs = allPoints
    .flatMap((p) => [p.observed_ber, p.theoretical_ber])
    .filter((v) => v > 0);
  const minPos = positiveYs.length ? Math.min(...positiveYs) : 1e-4;
  const maxPos = positiveYs.length ? Math.max(...positiveYs) : 0.2;
  const minExp = Math.min(-4, Math.floor(Math.log10(minPos)));
  const maxExp = Math.max(-0.5, Math.ceil(Math.log10(maxPos)));
  return { xMin, xMax, minExp, maxExp };
}

function zoomAt(factor, normX = 0.5, normY = 0.5) {
  if (!view || !fullView) return;
  const xSpan = view.xMax - view.xMin;
  const ySpan = view.maxExp - view.minExp;

  const nextXSpan = Math.max(0.2, Math.min((fullView.xMax - fullView.xMin) * 2, xSpan * factor));
  const nextYSpan = Math.max(0.5, Math.min((fullView.maxExp - fullView.minExp) * 1.5, ySpan * factor));

  const anchorX = view.xMin + normX * xSpan;
  const anchorY = view.maxExp - normY * ySpan;

  view = {
    xMin: anchorX - normX * nextXSpan,
    xMax: anchorX + (1 - normX) * nextXSpan,
    maxExp: anchorY + normY * nextYSpan,
    minExp: anchorY - (1 - normY) * nextYSpan,
  };
  renderChart(currentRuns);
}

function resetZoom() {
  if (!fullView || !currentRuns.length) return;
  view = { ...fullView };
  renderChart(currentRuns);
}

function renderLegend(runs) {
  const colors = getThemeColors();
  chartLegendEl.innerHTML = "";
  runs.forEach((run, idx) => {
    const mod = run.request.modulation;
    const color = seriesColor(run, idx, colors);
    const codingShort = run.coding === "ldpc" ? "LDPC r=1/2" : "uncoded";
    const mc = document.createElement("span");
    mc.className = "legend-item";
    mc.innerHTML = `<span class="swatch" style="background:${color}"></span>${mod.toUpperCase()} ${codingShort}`;
    chartLegendEl.append(mc);
    if (idx === 0 || runs[0].request.modulation !== run.request.modulation) {
      const th = document.createElement("span");
      th.className = "legend-item";
      th.innerHTML = `<span class="swatch dashed" style="color:${color}"></span>${mod.toUpperCase()} theory*`;
      chartLegendEl.append(th);
    }
  });
}

function renderWarnings(runs) {
  const allWarnings = runs.flatMap((r) =>
    r.warnings.map((w) => `[${r.request.modulation.toUpperCase()}] ${w}`)
  );
  if (!allWarnings.length) {
    warningsBoxEl.hidden = true;
    warningsBoxEl.innerHTML = "";
    return;
  }
  warningsBoxEl.hidden = false;
  warningsBoxEl.innerHTML = `<strong>Reliability warnings:</strong><ul>${allWarnings
    .map((w) => `<li>${escapeHtml(w)}</li>`)
    .join("")}</ul>`;
}

function renderMetadata(runs) {
  metadataCardEl.hidden = false;
  const run = runs[0];
  const versions = Object.entries(run.package_versions)
    .map(([k, v]) => `${k} ${v}`)
    .join(", ");
  const items = [
    ["Run ID", runs.map((r) => r.id.slice(0, 8)).join(" / ")],
    ["Seed", String(run.request.seed)],
    ["Bits / Point", run.request.bit_count.toLocaleString()],
    ["Channel / Coding", `${run.channel.toUpperCase()} / ${run.coding}`],
    ["Created", new Date(run.created_at).toLocaleString()],
    ["Versions", versions || "unavailable"],
  ];
  metadataGridEl.innerHTML = items
    .map(
      ([label, val]) => `
        <div class="meta-box">
          <div class="meta-label">${escapeHtml(label)}</div>
          <div class="meta-val">${escapeHtml(val)}</div>
        </div>`
    )
    .join("");

  if (runs.length >= 2 && diffBoxEl) {
    const diffs = [];
    const fields = [
      ["Mod", (r) => r.request?.modulation],
      ["Coding", (r) => `${r.coding} (r=${Number(r.coderate || 1).toFixed(2)})`],
      ["Channel", (r) => r.channel],
      ["Seed", (r) => String(r.request?.seed)],
      ["Bits/pt", (r) => String(r.request?.bit_count)],
      ["HARQ TX", (r) => String(r.request?.harq_max_tx ?? 1)],
    ];
    for (const [label, fn] of fields) {
      const vals = [...new Set(runs.map(fn))];
      if (vals.length > 1) diffs.push(`${label}: ${vals.join(" vs ")}`);
    }
    const db0 = interpEbnoAtTarget(runs[0].points, 1e-3, "observed_ber");
    const db1 = interpEbnoAtTarget(runs[1].points, 1e-3, "observed_ber");
    const gainNote =
      db0 !== null && db1 !== null
        ? ` · Gain @ BER=1e-3: ${(db0 - db1).toFixed(2)} dB`
        : "";
    if (diffs.length || gainNote) {
      diffBoxEl.hidden = false;
      diffBoxEl.textContent = `Compare diff: ${diffs.join(" · ") || "same config"}${gainNote}`;
    } else {
      diffBoxEl.hidden = true;
    }
  } else if (diffBoxEl) {
    diffBoxEl.hidden = true;
  }
}

function renderTable(runs) {
  const rows = [];
  for (const run of runs) {
    const mod = run.request.modulation.toUpperCase();
    for (const pt of run.points) {
      const status = pt.low_error_warning
        ? `<span class="badge-warn">* Low errors</span>`
        : pt.observed_bler !== null && pt.observed_bler !== undefined
          ? `<span class="badge-ok">BLER ${fmtBer(pt.observed_bler)}</span>`
          : pt.evm_pct !== undefined
            ? `<span class="badge-ok">EVM ${pt.evm_pct}%</span>`
            : `<span class="badge-ok">OK</span>`;
      rows.push(`
        <tr>
          <td>${mod}</td>
          <td>${pt.ebno_db.toFixed(2)}</td>
          <td>${pt.bit_count.toLocaleString()}</td>
          <td>${pt.error_count.toLocaleString()}</td>
          <td>${fmtBer(pt.observed_ber)}</td>
          <td>${fmtBer(pt.theoretical_ber)}</td>
          <td>${status}</td>
        </tr>
      `);
    }
  }
  tableBodyEl.innerHTML = rows.join("");
}

function renderChart(runs) {
  chartEl.innerHTML = "";
  tooltipEl.hidden = true;
  if (!runs.length || !view) return;

  const colors = getThemeColors();
  const W = CHART_W;
  const H = CHART_H;
  const pad = CHART_PAD;
  const innerW = W - pad.left - pad.right;
  const innerH = H - pad.top - pad.bottom;

  const { xMin, xMax, minExp, maxExp } = view;
  const xSpan = Math.max(1e-6, xMax - xMin);
  const ySpan = Math.max(1e-6, maxExp - minExp);

  const isMuMimo = runs.length > 0 && runs.every((r) => r.channel === "mu-mimo");
  const isPapr = runs.length > 0 && runs.every((r) => r.channel === "papr");
  const isLinearY = chartMetric === "goodput" || isMuMimo;
  const goodputMax = Math.max(
    1,
    ...runs.flatMap((r) =>
      r.points.map((p) => (isMuMimo ? p.observed_ber : goodputBitsPerSym(r, p)))
    )
  ) * 1.1;

  const xScale = (x) => pad.left + ((x - xMin) / xSpan) * innerW;
  const yScale = (y) => {
    if (isLinearY) {
      const t = Math.max(0, Math.min(1, y / goodputMax));
      return pad.top + innerH - t * innerH;
    }
    const exp = y > 0 ? Math.log10(y) : minExp;
    const t = (exp - minExp) / ySpan;
    return pad.top + innerH - t * innerH;
  };

  // Clip curves/markers cleanly to the plot area when zoomed
  const defs = el("defs");
  const clip = el("clipPath", { id: "plot-clip" });
  clip.appendChild(el("rect", { x: pad.left, y: pad.top, width: innerW, height: innerH }));
  defs.appendChild(clip);
  chartEl.appendChild(defs);

  if (isLinearY) {
    const steps = 5;
    for (let i = 0; i <= steps; i++) {
      const val = (goodputMax * i) / steps;
      const py = pad.top + innerH - (i / steps) * innerH;
      chartEl.appendChild(
        el("line", { x1: pad.left, x2: W - pad.right, y1: py, y2: py, stroke: colors.grid, "stroke-width": 1 })
      );
      chartEl.appendChild(
        el(
          "text",
          {
            x: pad.left - 10,
            y: py + 4,
            fill: colors.muted,
            "font-size": 11,
            "text-anchor": "end",
            "font-family": "ui-monospace, monospace",
          },
          val.toFixed(2)
        )
      );
    }
  } else {
    // Adaptive Y-axis log ticks (never more than ~8 readable labels)
    const yStart = Math.ceil(minExp);
    const yEnd = Math.floor(maxExp);
    const yCount = Math.max(1, yEnd - yStart);
    const yTickStep = Math.max(1, Math.ceil(yCount / 8));
    for (let exp = yEnd; exp >= yStart; exp -= yTickStep) {
      const py = pad.top + innerH - ((exp - minExp) / ySpan) * innerH;
      if (py < pad.top - 1 || py > H - pad.bottom + 1) continue;
      chartEl.appendChild(
        el("line", {
          x1: pad.left,
          x2: W - pad.right,
          y1: py,
          y2: py,
          stroke: colors.grid,
          "stroke-width": 1,
        })
      );
      chartEl.appendChild(
        el(
          "text",
          {
            x: pad.left - 10,
            y: py + 4,
            fill: colors.muted,
            "font-size": 11,
            "text-anchor": "end",
            "font-family": "ui-monospace, monospace",
          },
          `1e${exp}`
        )
      );
    }
  }

  // Adaptive X-axis ticks (~8 readable ticks regardless of zoom level)
  const rawXStep = xSpan / 8;
  const xStepChoices = [0.1, 0.2, 0.5, 1, 2, 2.5, 5, 10];
  const xTickStep = xStepChoices.find((s) => s >= rawXStep) || Math.ceil(rawXStep);
  const firstTick = Math.ceil(xMin / xTickStep) * xTickStep;
  for (let xVal = firstTick; xVal <= xMax + 1e-9; xVal += xTickStep) {
    const rounded = Math.round(xVal * 100) / 100;
    const px = xScale(rounded);
    chartEl.appendChild(
      el("line", {
        x1: px,
        x2: px,
        y1: pad.top,
        y2: H - pad.bottom,
        stroke: colors.grid,
        "stroke-width": 1,
      })
    );
    chartEl.appendChild(
      el(
        "text",
        {
          x: px,
          y: H - pad.bottom + 18,
          fill: colors.muted,
          "font-size": 11,
          "text-anchor": "middle",
          "font-family": "ui-monospace, monospace",
        },
        `${rounded}`
      )
    );
  }

  // Axes
  chartEl.appendChild(
    el("line", {
      x1: pad.left,
      x2: pad.left,
      y1: pad.top,
      y2: H - pad.bottom,
      stroke: colors.axis,
      "stroke-width": 1.2,
    })
  );
  chartEl.appendChild(
    el("line", {
      x1: pad.left,
      x2: W - pad.right,
      y1: H - pad.bottom,
      y2: H - pad.bottom,
      stroke: colors.axis,
      "stroke-width": 1.2,
    })
  );

  // Axis labels
  chartEl.appendChild(
    el(
      "text",
      {
        x: pad.left + innerW / 2,
        y: H - 14,
        fill: colors.text,
        "font-size": 12,
        "text-anchor": "middle",
      },
      isPapr ? "PAPR Threshold (dB)" : isMuMimo ? "SNR (dB)" : xAxisMode === "esno" ? "Es/N0 (dB)" : "Eb/N0 (dB)"
    )
  );
  chartEl.appendChild(
    el(
      "text",
      {
        x: 18,
        y: pad.top + innerH / 2,
        fill: colors.text,
        "font-size": 12,
        "text-anchor": "middle",
        transform: `rotate(-90 18 ${pad.top + innerH / 2})`,
      },
      isMuMimo
        ? "Sum-Rate (bps/Hz)"
        : isPapr
          ? "CCDF Pr(PAPR > x)"
          : chartMetric === "goodput"
            ? "Goodput (bits/symbol)"
            : chartMetric === "bler"
              ? "Block-Error Rate (log scale)"
              : "Bit-Error Rate (log scale)"
    )
  );

  // Clipped data layer
  const dataLayer = el("g", { "clip-path": "url(#plot-clip)" });
  chartEl.appendChild(dataLayer);

  const lineMeta = runs.map((run, idx) => {
    const color = seriesColor(run, idx, colors);
    const pts = run.points
      .filter((p) => p.observed_ber > 0)
      .map((p) => ({ x: xScale(displayX(run, p.ebno_db)), y: yScale(p.observed_ber), raw: p }));
    return { run, color, displayName: runDisplayName(run), pts };
  });

  function distToSegment(px, py, x1, y1, x2, y2) {
    const dx = x2 - x1;
    const dy = y2 - y1;
    const lenSq = dx * dx + dy * dy;
    if (lenSq === 0) return Math.hypot(px - x1, py - y1);
    const t = Math.max(0, Math.min(1, ((px - x1) * dx + (py - y1) * dy) / lenSq));
    return Math.hypot(px - (x1 + t * dx), py - (y1 + t * dy));
  }

  function findOverlappingLinesAt(svgX, svgY) {
    const hits = [];
    for (const meta of lineMeta) {
      if (meta.pts.length < 2) continue;
      for (let i = 0; i < meta.pts.length - 1; i++) {
        const a = meta.pts[i];
        const b = meta.pts[i + 1];
        if (distToSegment(svgX, svgY, a.x, a.y, b.x, b.y) <= 8) {
          hits.push(meta);
          break;
        }
      }
    }
    return hits;
  }

  function findOverlappingDotsAt(cx, cy) {
    const hits = [];
    for (const meta of lineMeta) {
      for (const pt of meta.run.points) {
        const px = xScale(displayX(meta.run, pt.ebno_db));
        const py = pt.observed_ber > 0 ? yScale(pt.observed_ber) : H - pad.bottom - 5;
        if (Math.hypot(px - cx, py - cy) <= 8) {
          hits.push({ meta, pt });
          break;
        }
      }
    }
    return hits;
  }

  // Detect any pair of runs whose curves overlap closely and note it in chart meta.
  if (runs.length > 1) {
    const overlapNames = new Set();
    for (let i = 0; i < lineMeta.length; i++) {
      for (let j = i + 1; j < lineMeta.length; j++) {
        let shared = false;
        for (const p1 of lineMeta[i].pts) {
          for (const p2 of lineMeta[j].pts) {
            if (Math.hypot(p1.x - p2.x, p1.y - p2.y) <= 5) {
              shared = true;
              break;
            }
          }
          if (shared) break;
        }
        if (shared) {
          overlapNames.add(`${lineMeta[i].displayName} & ${lineMeta[j].displayName}`);
        }
      }
    }
    const baseMeta = chartMetaEl.textContent.replace(/\s·\sOverlapping:.*$/, "");
    if (overlapNames.size > 0) {
      chartMetaEl.textContent = `${baseMeta} · Overlapping: ${[...overlapNames].join("; ")}`;
    } else {
      chartMetaEl.textContent = baseMeta;
    }
  }

  runs.forEach((run, idx) => {
    const mod = run.request.modulation;
    const color = seriesColor(run, idx, colors);

    // Theoretical dashed curve (BER view only)
    const theoryPts =
      chartMetric === "ber"
        ? run.points
            .filter((p) => p.theoretical_ber > 0)
            .map((p) => `${xScale(displayX(run, p.ebno_db)).toFixed(1)},${yScale(p.theoretical_ber).toFixed(1)}`)
            .join(" ")
        : "";
    if (theoryPts) {
      dataLayer.appendChild(
        el("polyline", {
          points: theoryPts,
          fill: "none",
          stroke: color,
          "stroke-width": 1.8,
          "stroke-dasharray": "6,4",
          opacity: 0.9,
        })
      );
    }

    // Observed solid curve for active metric (BER, BLER, or Goodput)
    const obsPts = run.points
      .map((p) => ({ ebno: p.ebno_db, val: pointMetricValue(run, p) }))
      .filter((d) => d.val !== null && (chartMetric === "goodput" || d.val > 0))
      .map((d) => `${xScale(displayX(run, d.ebno)).toFixed(1)},${yScale(d.val).toFixed(1)}`)
      .join(" ");
    const displayName = runDisplayName(run);
    if (obsPts) {
      const visibleLine = el("polyline", {
        points: obsPts,
        fill: "none",
        stroke: color,
        "stroke-width": 2.4,
      });
      const hitLine = el("polyline", {
        points: obsPts,
        fill: "none",
        stroke: "transparent",
        "stroke-width": 14,
        style: "cursor:pointer",
      });
      const showLineTip = (evt) => {
        const rect = chartEl.parentElement.getBoundingClientRect();
        const svgRect = chartEl.getBoundingClientRect();
        const svgX = ((evt.clientX - svgRect.left) / svgRect.width) * W;
        const svgY = ((evt.clientY - svgRect.top) / svgRect.height) * H;
        const hits = findOverlappingLinesAt(svgX, svgY);
        const list = hits.length > 0 ? hits : [{ run, color, displayName }];

        visibleLine.setAttribute("stroke-width", "4");
        tooltipEl.hidden = false;
        const header =
          list.length > 1
            ? `<div style="color:${colors.warn};margin-bottom:4px;">Overlapping curves (${list.length})</div>`
            : "";
        tooltipEl.innerHTML =
          header +
          list
            .map(
              (m) => `
              <div style="margin-bottom:${list.length > 1 ? "4px" : "0"}">
                <span style="color:${m.color}">●</span> <strong>${escapeHtml(m.displayName)}</strong>
                <div style="color:${colors.muted}">${m.run.request.modulation.toUpperCase()} · ${m.run.coding} · ${m.run.channel.toUpperCase()} · seed ${m.run.request.seed} · ${m.color}</div>
              </div>`
            )
            .join("");
        tooltipEl.style.left = `${Math.min(evt.clientX - rect.left + 12, rect.width - 260)}px`;
        tooltipEl.style.top = `${Math.max(evt.clientY - rect.top - 10, 8)}px`;
      };
      hitLine.addEventListener("mouseenter", showLineTip);
      hitLine.addEventListener("mousemove", showLineTip);
      hitLine.addEventListener("mouseleave", () => {
        visibleLine.setAttribute("stroke-width", "2.4");
        tooltipEl.hidden = true;
      });
      dataLayer.appendChild(visibleLine);
      dataLayer.appendChild(hitLine);
    }

    // Data point circles (concentric minimal style; no glow) + 95% Wilson CI whiskers
    for (const pt of run.points) {
      const mVal = pointMetricValue(run, pt);
      if (mVal === null) continue;
      const cx = xScale(displayX(run, pt.ebno_db));
      const cy = chartMetric === "goodput" || mVal > 0 ? yScale(mVal) : H - pad.bottom - 5;
      const ciErrs = chartMetric === "bler" ? pt.block_error_count || 0 : pt.error_count;
      const ciN = chartMetric === "bler" ? pt.block_count || 0 : pt.bit_count;
      const [ciLow, ciHigh] = wilsonCI95(ciErrs, ciN);
      if (chartMetric !== "goodput" && mVal > 0 && ciHigh > 0 && ciLow > 0) {
        const yTop = yScale(ciHigh);
        const yBot = yScale(ciLow);
        if (Math.abs(yBot - yTop) > 2) {
          dataLayer.appendChild(
            el("line", { x1: cx, x2: cx, y1: yTop, y2: yBot, stroke: color, "stroke-width": 1.1, opacity: 0.55 })
          );
          dataLayer.appendChild(
            el("line", { x1: cx - 3.5, x2: cx + 3.5, y1: yTop, y2: yTop, stroke: color, "stroke-width": 1.1, opacity: 0.55 })
          );
          dataLayer.appendChild(
            el("line", { x1: cx - 3.5, x2: cx + 3.5, y1: yBot, y2: yBot, stroke: color, "stroke-width": 1.1, opacity: 0.55 })
          );
        }
      }
      if (pt.low_error_warning && chartMetric === "ber") {
        dataLayer.appendChild(
          el("circle", {
            cx,
            cy,
            r: 8,
            fill: "none",
            stroke: colors.warn,
            "stroke-width": 1.25,
            "stroke-dasharray": "2,2",
          })
        );
      }
      const dot = el("circle", {
        cx,
        cy,
        r: 4,
        fill: chartMetric === "goodput" || mVal > 0 ? color : colors.chartBg,
        stroke: color,
        "stroke-width": 2,
        style: "cursor:pointer",
      });
      dot.addEventListener("mouseenter", (evt) => {
        const rect = chartEl.parentElement.getBoundingClientRect();
        const hits = findOverlappingDotsAt(cx, cy);
        tooltipEl.hidden = false;
        if (hits.length > 1) {
          tooltipEl.innerHTML =
            `<div style="color:${colors.warn};margin-bottom:4px;">Overlapping points (${hits.length}) @ ${pt.ebno_db.toFixed(2)} dB</div>` +
            hits
              .map(
                ({ meta, pt: p }) => `
                <div style="margin-bottom:4px">
                  <span style="color:${meta.color}">●</span> <strong>${escapeHtml(meta.displayName)}</strong>
                  <div>Obs: ${fmtBer(p.observed_ber)} · Err: ${p.error_count.toLocaleString()} / ${p.bit_count.toLocaleString()}</div>
                </div>`
              )
              .join("");
        } else {
          tooltipEl.innerHTML = `
            <div><span style="color:${color}">●</span> <strong>${escapeHtml(displayName)}</strong></div>
            <div>${mod.toUpperCase()} @ ${pt.ebno_db.toFixed(2)} dB · seed ${run.request.seed}</div>
            <div>Errors: ${pt.error_count.toLocaleString()} / ${pt.bit_count.toLocaleString()}</div>
            <div>Observed: ${fmtBer(pt.observed_ber)}</div>
            <div>95% CI: [${fmtBer(ciLow)}, ${fmtBer(ciHigh)}]</div>
            ${pt.observed_bler !== null && pt.observed_bler !== undefined ? `<div>BLER: ${fmtBer(pt.observed_bler)} (${pt.block_error_count}/${pt.block_count} blks)</div>` : ""}
            <div>Theory*: ${fmtBer(pt.theoretical_ber)}</div>
            ${pt.low_error_warning ? `<div style="color:${colors.warn}">* Low error count</div>` : ""}
          `;
        }
        tooltipEl.style.left = `${Math.min(evt.clientX - rect.left + 12, rect.width - 260)}px`;
        tooltipEl.style.top = `${Math.max(evt.clientY - rect.top - 10, 8)}px`;
      });
      dot.addEventListener("mouseleave", () => {
        tooltipEl.hidden = true;
      });
      dataLayer.appendChild(dot);
    }
  });
}

function getSvgPointerNorm(evt) {
  const rect = chartEl.getBoundingClientRect();
  const svgX = ((evt.clientX - rect.left) / rect.width) * CHART_W;
  const svgY = ((evt.clientY - rect.top) / rect.height) * CHART_H;
  const innerW = CHART_W - CHART_PAD.left - CHART_PAD.right;
  const innerH = CHART_H - CHART_PAD.top - CHART_PAD.bottom;
  return {
    svgX,
    svgY,
    normX: Math.min(1, Math.max(0, (svgX - CHART_PAD.left) / innerW)),
    normY: Math.min(1, Math.max(0, (svgY - CHART_PAD.top) / innerH)),
  };
}

chartEl.addEventListener(
  "wheel",
  (evt) => {
    if (!view || !currentRuns.length) return;
    evt.preventDefault();
    const { normX, normY } = getSvgPointerNorm(evt);
    const factor = evt.deltaY < 0 ? 0.78 : 1.28;
    zoomAt(factor, normX, normY);
  },
  { passive: false }
);

chartEl.addEventListener("pointerdown", (evt) => {
  if (!view || !currentRuns.length || evt.button !== 0) return;
  dragState = {
    startX: evt.clientX,
    startY: evt.clientY,
    startView: { ...view },
  };
  chartEl.classList.add("dragging");
  chartEl.setPointerCapture(evt.pointerId);
});

chartEl.addEventListener("pointermove", (evt) => {
  if (!dragState || !view) return;
  const rect = chartEl.getBoundingClientRect();
  const innerW = (CHART_W - CHART_PAD.left - CHART_PAD.right) * (rect.width / CHART_W);
  const innerH = (CHART_H - CHART_PAD.top - CHART_PAD.bottom) * (rect.height / CHART_H);
  const dx = evt.clientX - dragState.startX;
  const dy = evt.clientY - dragState.startY;
  const xShift = -(dx / Math.max(1, innerW)) * (dragState.startView.xMax - dragState.startView.xMin);
  const yShift = (dy / Math.max(1, innerH)) * (dragState.startView.maxExp - dragState.startView.minExp);
  view = {
    xMin: dragState.startView.xMin + xShift,
    xMax: dragState.startView.xMax + xShift,
    minExp: dragState.startView.minExp + yShift,
    maxExp: dragState.startView.maxExp + yShift,
  };
  renderChart(currentRuns);
});

function endDrag() {
  dragState = null;
  chartEl.classList.remove("dragging");
}

chartEl.addEventListener("pointerup", endDrag);
chartEl.addEventListener("pointercancel", endDrag);
chartEl.addEventListener("dblclick", resetZoom);

zoomInBtn.addEventListener("click", () => zoomAt(0.7));
zoomOutBtn.addEventListener("click", () => zoomAt(1.4));
zoomResetBtn.addEventListener("click", resetZoom);
metricBtns.forEach((btn) => {
  btn.addEventListener("click", () => {
    chartMetric = btn.dataset.metric || "ber";
    metricBtns.forEach((b) => b.classList.toggle("active", b === btn));
    if (currentRuns.length) renderChart(currentRuns);
  });
});

themeToggleBtn.addEventListener("click", () => {
  const current = document.documentElement.getAttribute("data-theme") || "dark";
  applyTheme(current === "dark" ? "light" : "dark");
});

modeTabs.forEach((tab) => {
  tab.addEventListener("click", () => {
    const mode = tab.dataset.mode;
    modeTabs.forEach((t) => t.classList.toggle("active", t === tab));
    modePanels.forEach((panel) => {
      panel.hidden = panel.dataset.panel !== mode;
    });
    showFormError("");
  });
});

formEl.addEventListener("submit", handleRunSubmit);
ofdmFormEl.addEventListener("submit", handleOfdmSubmit);
neuralFormEl.addEventListener("submit", handleNeuralSubmit);
impairmentsFormEl.addEventListener("submit", handleImpairmentsSubmit);
mimoFormEl.addEventListener("submit", handleMimoSubmit);
compareBtn.addEventListener("click", handleCompare);
compareLdpcBtn.addEventListener("click", handleCompareLdpc);
if (compareHarqBtn) compareHarqBtn.addEventListener("click", handleCompareHarq);
overlayRunsBtn.addEventListener("click", handleOverlaySelected);
loadConfigBtn.addEventListener("click", handleLoadIntoForm);
exportCsvBtn.addEventListener("click", handleExportCsv);
exportJsonBtn.addEventListener("click", handleExportJson);
exportPyBtn.addEventListener("click", handleExportPy);
exportMcsBtn.addEventListener("click", handleExportMcs);
exportSvgBtn.addEventListener("click", handleExportSvg);
exportPngBtn.addEventListener("click", handleExportPng);
copyLatexBtn.addEventListener("click", handleCopyLatex);
deleteRunBtn.addEventListener("click", handleDeleteCurrentRun);
lab6gFormEl.addEventListener("submit", handleLab6gSubmit);
axisToggleBtn.addEventListener("click", () => {
  xAxisMode = xAxisMode === "ebno" ? "esno" : "ebno";
  axisToggleBtn.textContent = xAxisMode === "ebno" ? "Eb/N0" : "Es/N0";
  if (currentRuns.length) {
    fullView = computeFullView(currentRuns);
    view = { ...fullView };
    renderChart(currentRuns);
  }
});
refreshRunsBtn.addEventListener("click", loadRunsList);

initTheme();
checkHealth();
loadRunsList();
