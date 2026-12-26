const SVG_NS = "http://www.w3.org/2000/svg";
const COLORS = {
  qpsk: "#38bdf8",
  "16qam": "#f59e0b",
};

const apiStatusEl = document.getElementById("api-status");
const formEl = document.getElementById("sim-form");
const runBtn = document.getElementById("run-btn");
const compareBtn = document.getElementById("compare-btn");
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

let activeRunId = null;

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
  runBtn.textContent = busy ? "Running…" : "Run Simulation";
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
  return {
    modulation: String(fd.get("modulation")),
    ebno_db_start: Number(fd.get("ebno_db_start")),
    ebno_db_stop: Number(fd.get("ebno_db_stop")),
    ebno_db_step: Number(fd.get("ebno_db_step")),
    bit_count: Number(fd.get("bit_count")),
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
    apiStatusEl.innerHTML = `<span class="dot"></span><span>API online (v${data.version})</span>`;
  } catch {
    apiStatusEl.className = "status-pill status-error";
    apiStatusEl.innerHTML = `<span class="dot"></span><span>API offline</span>`;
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
    for (const run of runs) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = `run-item${run.id === activeRunId ? " active" : ""}`;
      btn.innerHTML = `
        <div class="run-item-top">
          <span>${escapeHtml(run.label || `${run.modulation.toUpperCase()} sweep`)}</span>
          <span style="color:${COLORS[run.modulation] || "#e5edf7"}">${run.modulation.toUpperCase()}</span>
        </div>
        <div class="run-item-sub">
          ${run.ebno_db_start}–${run.ebno_db_stop} dB · ${run.bit_count.toLocaleString()} bits · seed ${run.seed}
        </div>
      `;
      btn.addEventListener("click", () => openSavedRun(run.id));
      runsListEl.appendChild(btn);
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
    const [qpskRun, qam16Run] = await Promise.all([
      apiJson("/api/simulations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...base, modulation: "qpsk", label: `Compare QPSK${labelSuffix}` }),
      }),
      apiJson("/api/simulations", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...base, modulation: "16qam", label: `Compare 16-QAM${labelSuffix}` }),
      }),
    ]);
    activeRunId = qam16Run.id;
    renderRuns([qpskRun, qam16Run]);
    await loadRunsList();
  } catch (err) {
    showFormError(err.message);
  } finally {
    setBusy(false);
  }
}

function renderRuns(runs) {
  if (!runs.length) return;
  const isCompare = runs.length > 1;
  chartTitleEl.textContent = isCompare
    ? "QPSK vs. 16-QAM at Equal Eb/N0 (Uncoded AWGN)"
    : `${runs[0].request.modulation.toUpperCase()} — Monte Carlo vs. Theory (Uncoded AWGN)`;
  chartMetaEl.textContent = isCompare
    ? `${runs[0].request.bit_count.toLocaleString()} bits/point · seed ${runs[0].request.seed} · CPU`
    : `${runs[0].request.bit_count.toLocaleString()} bits/point · seed ${runs[0].request.seed} · ${runs[0].runtime_seconds.toFixed(3)}s on ${runs[0].device}`;

  renderLegend(runs);
  renderChart(runs);
  renderWarnings(runs);
  renderMetadata(runs);
  renderTable(runs);
}

function renderLegend(runs) {
  chartLegendEl.innerHTML = "";
  for (const run of runs) {
    const mod = run.request.modulation;
    const color = COLORS[mod] || "#e5edf7";
    const mc = document.createElement("span");
    mc.className = "legend-item";
    mc.innerHTML = `<span class="swatch" style="background:${color}"></span>${mod.toUpperCase()} simulated`;
    const th = document.createElement("span");
    th.className = "legend-item";
    th.innerHTML = `<span class="swatch dashed" style="color:${color}"></span>${mod.toUpperCase()} theory`;
    chartLegendEl.append(mc, th);
  }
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
        ? `<span class="badge-warn">Low errors</span>`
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

  const W = 760;
  const H = 390;
  const pad = { top: 22, right: 28, bottom: 52, left: 74 };
  const innerW = W - pad.left - pad.right;
  const innerH = H - pad.top - pad.bottom;

  const allPoints = runs.flatMap((r) => r.points);
  const xs = allPoints.map((p) => p.ebno_db);
  const xMin = Math.min(...xs);
  const xMax = Math.max(...xs) === xMin ? xMin + 1 : Math.max(...xs);

  const positiveYs = allPoints
    .flatMap((p) => [p.observed_ber, p.theoretical_ber])
    .filter((v) => v > 0);
  const minExp = Math.min(-4, Math.floor(Math.log10(Math.min(...positiveYs, 1e-4))));
  const maxExp = Math.max(-0.5, Math.ceil(Math.log10(Math.max(...positiveYs, 0.2))));

  const xScale = (x) => pad.left + ((x - xMin) / (xMax - xMin)) * innerW;
  const yScale = (y) => {
    const clamped = Math.max(y, 10 ** minExp);
    const t = (Math.log10(clamped) - minExp) / (maxExp - minExp);
    return pad.top + innerH - t * innerH;
  };

  // Horizontal log grid lines
  for (let exp = Math.ceil(minExp); exp <= Math.floor(maxExp); exp++) {
    const yVal = 10 ** exp;
    const py = yScale(yVal);
    chartEl.appendChild(
      el("line", {
        x1: pad.left,
        x2: W - pad.right,
        y1: py,
        y2: py,
        stroke: "#1f2c40",
        "stroke-width": 1,
      })
    );
    chartEl.appendChild(
      el(
        "text",
        {
          x: pad.left - 10,
          y: py + 4,
          fill: "#93a4bd",
          "font-size": 11,
          "text-anchor": "end",
          "font-family": "ui-monospace, monospace",
        },
        `1e${exp}`
      )
    );
  }

  // Vertical Eb/N0 ticks
  const uniqueXs = [...new Set(xs)].sort((a, b) => a - b);
  const tickStep = Math.max(1, Math.ceil(uniqueXs.length / 10));
  for (let i = 0; i < uniqueXs.length; i += tickStep) {
    const xVal = uniqueXs[i];
    const px = xScale(xVal);
    chartEl.appendChild(
      el("line", {
        x1: px,
        x2: px,
        y1: pad.top,
        y2: H - pad.bottom,
        stroke: "#182334",
        "stroke-width": 1,
      })
    );
    chartEl.appendChild(
      el(
        "text",
        {
          x: px,
          y: H - pad.bottom + 18,
          fill: "#93a4bd",
          "font-size": 11,
          "text-anchor": "middle",
          "font-family": "ui-monospace, monospace",
        },
        `${xVal}`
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
      stroke: "#3b4d68",
      "stroke-width": 1.2,
    })
  );
  chartEl.appendChild(
    el("line", {
      x1: pad.left,
      x2: W - pad.right,
      y1: H - pad.bottom,
      y2: H - pad.bottom,
      stroke: "#3b4d68",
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
        fill: "#cbd5e1",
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
        fill: "#cbd5e1",
        "font-size": 12,
        "text-anchor": "middle",
        transform: `rotate(-90 18 ${pad.top + innerH / 2})`,
      },
      "Bit-Error Rate (log scale)"
    )
  );

  // Curves & markers
  for (const run of runs) {
    const mod = run.request.modulation;
    const color = COLORS[mod] || "#e5edf7";

    // Theoretical dashed curve
    const theoryPts = run.points
      .filter((p) => p.theoretical_ber > 0)
      .map((p) => `${xScale(p.ebno_db).toFixed(1)},${yScale(p.theoretical_ber).toFixed(1)}`)
      .join(" ");
    if (theoryPts) {
      chartEl.appendChild(
        el("polyline", {
          points: theoryPts,
          fill: "none",
          stroke: color,
          "stroke-width": 1.8,
          "stroke-dasharray": "6,4",
          opacity: 0.85,
        })
      );
    }

    // Observed solid curve (skip 0 BER points on log line)
    const obsPts = run.points
      .filter((p) => p.observed_ber > 0)
      .map((p) => `${xScale(p.ebno_db).toFixed(1)},${yScale(p.observed_ber).toFixed(1)}`)
      .join(" ");
    if (obsPts) {
      chartEl.appendChild(
        el("polyline", {
          points: obsPts,
          fill: "none",
          stroke: color,
          "stroke-width": 2.4,
        })
      );
    }

    // Data point dots
    for (const pt of run.points) {
      const cx = xScale(pt.ebno_db);
      const cy = pt.observed_ber > 0 ? yScale(pt.observed_ber) : H - pad.bottom - 2;
      if (pt.low_error_warning) {
        chartEl.appendChild(
          el("circle", {
            cx,
            cy,
            r: 8,
            fill: "none",
            stroke: "#facc15",
            "stroke-width": 1.4,
            "stroke-dasharray": "2,2",
          })
        );
      }
      const dot = el("circle", {
        cx,
        cy,
        r: 4.5,
        fill: pt.observed_ber > 0 ? color : "#0b1120",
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
          <div>Theory: ${fmtBer(pt.theoretical_ber)}</div>
          ${pt.low_error_warning ? `<div style="color:#facc15">⚠ Low error count</div>` : ""}
        `;
        tooltipEl.style.left = `${Math.min(evt.clientX - rect.left + 12, rect.width - 210)}px`;
        tooltipEl.style.top = `${Math.max(evt.clientY - rect.top - 10, 8)}px`;
      });
      dot.addEventListener("mouseleave", () => {
        tooltipEl.hidden = true;
      });
      chartEl.appendChild(dot);
    }
  }
}

formEl.addEventListener("submit", handleRunSubmit);
compareBtn.addEventListener("click", handleCompare);
refreshRunsBtn.addEventListener("click", loadRunsList);

checkHealth();
loadRunsList();
