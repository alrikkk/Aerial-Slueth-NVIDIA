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
const overlayRunsBtn = document.getElementById("overlay-runs-btn");
const exportCsvBtn = document.getElementById("export-csv-btn");
const exportJsonBtn = document.getElementById("export-json-btn");
const deleteRunBtn = document.getElementById("delete-run-btn");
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

function setBusy(busy) {
  runBtn.disabled = busy;
  compareBtn.disabled = busy;
  compareLdpcBtn.disabled = busy;
  runBtn.textContent = busy ? "Running…" : "Run Simulation";
}

function updateOverlayButton() {
  const n = selectedRunIds.size;
  overlayRunsBtn.textContent = `Overlay (${n})`;
  overlayRunsBtn.disabled = n < 2;
}

function seriesColor(run, idx, colors) {
  const palette = [colors.qpsk, colors["16qam"], colors["64qam"], colors.axis];
  if (currentRuns.length > 2) {
    return palette[idx % palette.length];
  }
  // When comparing LDPC vs uncoded for the same modulation, give LDPC the secondary accent.
  if (currentRuns.length === 2 && currentRuns[0].request.modulation === currentRuns[1].request.modulation) {
    return run.coding === "ldpc" ? colors["16qam"] : colors.qpsk;
  }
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

function readFormPayload() {
  const fd = new FormData(formEl);
  const labelRaw = String(fd.get("label") || "").trim();
  const targetRaw = String(fd.get("target_errors") || "").trim();
  return {
    modulation: String(fd.get("modulation")),
    coding: String(fd.get("coding") || "uncoded"),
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
    apiStatusEl.innerHTML = `<span class="status-ring" aria-hidden="true"></span><span>API online (v${data.version})</span>`;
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
      });

      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `run-item${run.id === activeRunId ? " active" : ""}`;
      const codingTag = run.coding === "ldpc" ? "LDPC r=1/2" : "uncoded";
      btn.innerHTML = `
        <div class="run-item-top">
          <span>${escapeHtml(run.label || `${run.modulation.toUpperCase()} ${codingTag}`)}</span>
          <span style="color:${colors[run.modulation] || colors.text}">${run.modulation.toUpperCase()}</span>
        </div>
        <div class="run-item-sub">
          ${run.channel.toUpperCase()} · ${codingTag} · ${run.ebno_db_start}–${run.ebno_db_stop} dB · seed ${run.seed}
        </div>
      `;
      btn.addEventListener("click", () => openSavedRun(run.id));
      row.append(check, btn);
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
    if (base.bit_count % 500 !== 0) {
      throw new Error("bit_count must be a multiple of 500 to compare LDPC vs. uncoded.");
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
    "theoretical_ber",
    "low_error_warning",
  ];
  const lines = [header.join(",")];
  for (const run of currentRuns) {
    for (const pt of run.points) {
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
          pt.theoretical_ber,
          pt.low_error_warning ? `"${pt.low_error_warning.replace(/"/g, '""')}"` : "",
        ].join(",")
      );
    }
  }
  const name = `sionna-run-${currentRuns[0].id.slice(0, 8)}.csv`;
  downloadBlob(name, lines.join("\n"), "text/csv;charset=utf-8");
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
  if (selectedRunIds.size < 2) return;
  showFormError("");
  try {
    const loaded = [];
    for (const id of selectedRunIds) {
      loaded.push(await apiJson(`/api/simulations/${encodeURIComponent(id)}`));
    }
    activeRunId = null;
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
    const payload = {
      modulation: String(fd.get("modulation")),
      tdl_model: String(fd.get("tdl_model")),
      ebno_db_start: Number(fd.get("ebno_db_start")),
      ebno_db_stop: Number(fd.get("ebno_db_stop")),
      ebno_db_step: Number(fd.get("ebno_db_step")),
      batch_size: Number(fd.get("batch_size")),
      delay_spread_ns: Number(fd.get("delay_spread_ns")),
      perfect_csi: String(fd.get("perfect_csi")) === "true",
      seed: Number(fd.get("seed")),
    };
    const res = await apiJson("/api/experiments/ofdm", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const run = makeSyntheticRun(
      `ofdm-${res.tdl_model}`,
      res.modulation,
      "uncoded",
      `TDL-${res.tdl_model}`,
      res.seed,
      res.runtime_seconds,
      `OFDM TDL-${res.tdl_model} (${res.perfect_csi ? "perfect CSI" : "LS"})`,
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
    activeRunId = null;
    renderRuns([run]);
    chartTitleEl.textContent = `${res.modulation.toUpperCase()} — OFDM + 3GPP TDL-${res.tdl_model} (${res.perfect_csi ? "Perfect CSI" : "LS Estimator"})`;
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
    activeRunId = null;
    renderRuns([clsRun, nnRun]);
    chartTitleEl.textContent = `${res.modulation.toUpperCase()} — Classical APP vs. Neural Demapper (${res.parameter_count} params)`;
    chartMetaEl.textContent = `Trained in ${res.train_seconds.toFixed(2)}s · ${payload.eval_bits.toLocaleString()} eval bits/point · CPU`;
    chartLegendEl.innerHTML = `
      <span class="legend-item"><span class="swatch" style="background:var(--qpsk)"></span>Classical APP</span>
      <span class="legend-item"><span class="swatch" style="background:var(--qam16)"></span>Neural MLP</span>
    `;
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
    const payload = {
      modulation: String(fd.get("modulation")),
      ebno_db_start: Number(fd.get("ebno_db_start")),
      ebno_db_stop: Number(fd.get("ebno_db_stop")),
      ebno_db_step: Number(fd.get("ebno_db_step")),
      bit_count: Number(fd.get("bit_count")),
      phase_noise_std_rad: Number(fd.get("phase_noise_std_rad")),
      adc_bits: adcRaw ? Number(adcRaw) : null,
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
      }))
    );
    activeRunId = null;
    renderRuns([idealRun, impRun]);
    const tags = [];
    if (res.phase_noise_std_rad > 0) tags.push(`phase noise ${res.phase_noise_std_rad} rad`);
    if (res.adc_bits) tags.push(`${res.adc_bits}-bit ADC`);
    chartTitleEl.textContent = `${res.modulation.toUpperCase()} — Ideal vs. RF Impaired (${tags.join(", ") || "none"})`;
    chartLegendEl.innerHTML = `
      <span class="legend-item"><span class="swatch" style="background:var(--qpsk)"></span>Ideal AWGN</span>
      <span class="legend-item"><span class="swatch" style="background:var(--qam16)"></span>Impaired</span>
    `;
    renderConstellation(res.constellation || [], res.constellation_ebno_db, tags.join(", "));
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
    activeRunId = null;
    renderRuns([sisoRun, mimoRun]);
    chartTitleEl.textContent = `${res.modulation.toUpperCase()} — SISO Rayleigh vs. 2×2 Alamouti STBC`;
    chartMetaEl.textContent = `${res.bit_count.toLocaleString()} bits/point · seed ${res.seed} · ${res.runtime_seconds.toFixed(3)}s on CPU`;
    chartLegendEl.innerHTML = `
      <span class="legend-item"><span class="swatch" style="background:var(--qpsk)"></span>SISO Rayleigh</span>
      <span class="legend-item"><span class="swatch" style="background:var(--qam16)"></span>2×2 Alamouti STBC</span>
    `;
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
  const channelLabel = (r) => (r.channel === "rayleigh" ? "Rayleigh" : "AWGN");
  const sameMod = isCompare && runs[0].request.modulation === runs[1].request.modulation;
  chartTitleEl.textContent = isCompare
    ? sameMod
      ? `${runs[0].request.modulation.toUpperCase()} — Uncoded vs. 5G LDPC r=1/2 (${channelLabel(runs[0])})`
      : `QPSK vs. 16-QAM at Equal Eb/N0 (${codingLabel(runs[0])}, ${channelLabel(runs[0])})`
    : `${runs[0].request.modulation.toUpperCase()} (${codingLabel(runs[0])}, ${channelLabel(runs[0])}) — Simulated vs. Theory*`;
  chartMetaEl.textContent = isCompare
    ? `${runs[0].request.bit_count.toLocaleString()} bits/batch · seed ${runs[0].request.seed} · CPU`
    : `${runs[0].request.bit_count.toLocaleString()} bits/batch · seed ${runs[0].request.seed} · ${runs[0].runtime_seconds.toFixed(3)}s on ${runs[0].device}`;

  renderLegend(runs);
  renderChart(runs);
  renderWarnings(runs);
  renderMetadata(runs);
  renderTable(runs);
}

function computeFullView(runs) {
  const allPoints = runs.flatMap((r) => r.points);
  const xs = allPoints.map((p) => p.ebno_db);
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
}

function renderTable(runs) {
  const rows = [];
  for (const run of runs) {
    const mod = run.request.modulation.toUpperCase();
    for (const pt of run.points) {
      const status = pt.low_error_warning
        ? `<span class="badge-warn">* Low errors</span>`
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

  const xScale = (x) => pad.left + ((x - xMin) / xSpan) * innerW;
  const yScale = (y) => {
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
      "Eb/N0 (dB)"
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
      "Bit-Error Rate (log scale)"
    )
  );

  // Clipped data layer
  const dataLayer = el("g", { "clip-path": "url(#plot-clip)" });
  chartEl.appendChild(dataLayer);

  runs.forEach((run, idx) => {
    const mod = run.request.modulation;
    const color = seriesColor(run, idx, colors);

    // Theoretical dashed curve
    const theoryPts = run.points
      .filter((p) => p.theoretical_ber > 0)
      .map((p) => `${xScale(p.ebno_db).toFixed(1)},${yScale(p.theoretical_ber).toFixed(1)}`)
      .join(" ");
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

    // Observed solid curve (skip 0 BER points on log line)
    const obsPts = run.points
      .filter((p) => p.observed_ber > 0)
      .map((p) => `${xScale(p.ebno_db).toFixed(1)},${yScale(p.observed_ber).toFixed(1)}`)
      .join(" ");
    if (obsPts) {
      dataLayer.appendChild(
        el("polyline", {
          points: obsPts,
          fill: "none",
          stroke: color,
          "stroke-width": 2.4,
        })
      );
    }

    // Data point circles (concentric minimal style; no glow)
    for (const pt of run.points) {
      const cx = xScale(pt.ebno_db);
      const cy = pt.observed_ber > 0 ? yScale(pt.observed_ber) : H - pad.bottom - 5;
      if (pt.low_error_warning) {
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
        fill: pt.observed_ber > 0 ? color : colors.chartBg,
        stroke: color,
        "stroke-width": 2,
        style: "cursor:pointer",
      });
      dot.addEventListener("mouseenter", (evt) => {
        const rect = chartEl.parentElement.getBoundingClientRect();
        tooltipEl.hidden = false;
        tooltipEl.innerHTML = `
          <div><strong>${mod.toUpperCase()}</strong> @ ${pt.ebno_db.toFixed(2)} dB</div>
          <div>Errors: ${pt.error_count.toLocaleString()} / ${pt.bit_count.toLocaleString()}</div>
          <div>Observed: ${fmtBer(pt.observed_ber)}</div>
          <div>Theory*: ${fmtBer(pt.theoretical_ber)}</div>
          ${pt.low_error_warning ? `<div style="color:${colors.warn}">* Low error count</div>` : ""}
        `;
        tooltipEl.style.left = `${Math.min(evt.clientX - rect.left + 12, rect.width - 210)}px`;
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
overlayRunsBtn.addEventListener("click", handleOverlaySelected);
exportCsvBtn.addEventListener("click", handleExportCsv);
exportJsonBtn.addEventListener("click", handleExportJson);
deleteRunBtn.addEventListener("click", handleDeleteCurrentRun);
refreshRunsBtn.addEventListener("click", loadRunsList);

initTheme();
checkHealth();
loadRunsList();
