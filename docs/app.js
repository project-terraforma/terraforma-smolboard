const TABLE_COLUMNS = [
  "model",
  "f1",
  "average_latency",
  "precision",
  "accuracy",
  "recall",
  "tokens_per_second",
  "benchmark_date",
];

let leaderboard = [];
let sortState = { key: "smolboard_score", direction: "desc" };

const MODEL_SUBMISSIONS_FILE = "data/model_submissions.json";

async function fetchSubmissions() {
  try {
    const response = await fetch("/api/model-submissions");
    if (!response.ok) return [];
    const data = await response.json();
    return Array.isArray(data) ? data : [];
  } catch {
    return [];
  }
}

async function saveSavedModels(models) {
  const response = await fetch("/api/model-submissions", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(models),
  });

  if (!response.ok) {
    throw new Error("Unable to save model to JSON file.");
  }
}

function makeModelEntry(formData) {
  const modelName = String(formData.get("modelName") || "").trim();
  const huggingFaceUrl = String(formData.get("huggingFaceUrl") || "").trim();
  const parameterCount = Number(formData.get("parameterCount") || 0);

  if (!modelName || !huggingFaceUrl || !Number.isFinite(parameterCount) || parameterCount <= 0) {
    throw new Error("Please complete all fields with valid values.");
  }

  return {
    model: modelName,
    hugging_face_url: huggingFaceUrl,
    parameter_count: parameterCount,
    parameter_bucket: parameterCount < 5000000000 ? "<5B" : parameterCount < 10000000000 ? "<10B" : "<20B",
    benchmark_date: new Date().toISOString().slice(0, 10),
    f1: 0,
    average_latency: 0,
    precision: 0,
    accuracy: 0,
    recall: 0,
    tokens_per_second: 0,
  };
}

function setupModelForm() {
  const form = document.getElementById("model-form");
  const statusEl = document.getElementById("form-status");
  if (!form || !statusEl) return;

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const formData = new FormData(form);

    try {
      const entry = makeModelEntry(formData);
      const existing = await fetchSubmissions();
      const duplicate = existing.find((item) => item.model.toLowerCase() === entry.model.toLowerCase());
      if (duplicate) {
        throw new Error("A model with this name already exists.");
      }

      existing.push(entry);
      await saveSavedModels(existing);
      statusEl.textContent = "Saved to data/model_submissions.json.";
      statusEl.className = "form-status success";
      form.reset();

      if (typeof leaderboard !== "undefined") {
        leaderboard = [...leaderboard, entry];
        renderTable();
        populateModelCheckboxes();
        renderMetricCharts();
      }
    } catch (error) {
      statusEl.textContent = error.message || "Unable to save model.";
      statusEl.className = "form-status error";
    }
  });
}

const METRIC_LABELS = {
  smolboard_score: "SMOLBoard Score",
  acc_match: "Match Accuracy",
  acc_easy_negative: "Easy Negative Accuracy",
  acc_hard_negative: "Hard Negative Accuracy",
  case_accuracy: "Case Accuracy",
  accuracy: "Accuracy",
  precision: "Precision",
  recall: "Recall",
  f1: "F1",
  average_latency: "Latency",
  tokens_per_second: "Token Throughput",
};

const METRIC_DESCRIPTIONS = {
  smolboard_score: "Best overall score, weighting hard negatives most.",
  acc_hard_negative: "Best at telling apart different places that look alike.",
  f1: "Best balance of precision and recall across place-match decisions.",
  accuracy: "Correctly classified the largest share of place pairs.",
  precision: "Made the fewest false-match predictions among its predicted matches.",
  recall: "Found the largest share of true place matches.",
  average_latency: "Returned benchmark responses fastest on average.",
  tokens_per_second: "Generated the most output tokens per second.",
};

const METRIC_COLORS = {
  accuracy: "#0d4f36",
  precision: "#0d4f36",
  recall: "#0d4f36",
  f1: "#0d4f36",
  average_latency: "#0d4f36",
};

const BAR_COLOR = "#303b52";
const RADAR_PALETTE = ["#344968", "#725a78", "#85634e", "#536574"];
const SITE_BASE = new URL(".", document.currentScript.src);

function rgbaFromHex(hex, alpha) {
  const value = Number.parseInt(hex.slice(1), 16);
  return `rgba(${value >> 16}, ${(value >> 8) & 255}, ${value & 255}, ${alpha})`;
}

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (character) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[character]);
}

function modelProfileUrl(name) {
  const url = new URL("model.html", SITE_BASE);
  url.searchParams.set("model", name);
  const data = new URLSearchParams(window.location.search).get("data");
  if (data) url.searchParams.set("data", data);
  return url.href;
}

function modelLink(name) {
  return `<a class="model-link" href="${escapeHtml(modelProfileUrl(name))}">${escapeHtml(name)}</a>`;
}

async function loadData() {
  // Add ?data=<file> to the URL to preview another data file, e.g. ?data=leaderboard_FAKE.json
  const dataFile = new URLSearchParams(window.location.search).get("data") || "leaderboard.json";
  const response = await fetch(new URL(`data/${dataFile.replace(/[^\w.-]/g, "")}`, SITE_BASE));
  if (!response.ok) throw new Error(`Unable to load benchmark data (${response.status}).`);
  const fileRows = await response.json();
  const savedModels = await fetchSubmissions();
  leaderboard = [...fileRows, ...savedModels];

  if (document.getElementById("leaderboard-body")) {
    populateCaseFilter();
    renderTable();
  }

  if (document.getElementById("model-checkboxes")) {
    populateModelCheckboxes();
    applyStateFromUrl();
  }

  if (document.getElementById("metric-charts")) {
    renderMetricCharts();
  }

  if (document.getElementById("home-metric-charts")) {
    renderHome();
  }

  if (document.getElementById("model-profile")) {
    renderModelProfile();
  }
}

// Case tags from golden_dataset_formation/tag_cases.py. Cases with fewer pairs
// than MIN_CASE_PAIRS are left out of the filter because their accuracy is too noisy.
const CASE_LABELS = {
  same_name_diff_address: "Same name, different address",
  incomplete_data: "Incomplete data",
  name_variant: "Name variants and typos",
  non_latin_script: "Non-Latin names",
  colocated_same_address: "Different places, same address",
  conflicting_evidence: "Conflicting evidence",
};
const MIN_CASE_PAIRS = 20;

// Some cases only contain one kind of pair, so a biased model can ace them.
const CASE_NOTES = {
  same_name_diff_address: "Every pair here is two different places, so a model that always says NO_MATCH scores 1.000. Read it next to the SMOLBoard Score.",
  colocated_same_address: "Every pair here is two different places, so a model that always says NO_MATCH scores 1.000. Read it next to the SMOLBoard Score.",
  name_variant: "Every pair here is the same place, so a model that always says MATCH scores 1.000. Read it next to the SMOLBoard Score.",
  conflicting_evidence: "Every pair here is the same place, so a model that always says MATCH scores 1.000. Read it next to the SMOLBoard Score.",
};

function getActiveCase() {
  return document.getElementById("case-filter")?.value || "";
}

function populateCaseFilter() {
  const select = document.getElementById("case-filter");
  if (!select) return;
  const sizes = {};
  leaderboard.forEach((row) => Object.entries(row.cases || {}).forEach(([key, value]) => {
    sizes[key] = Math.max(sizes[key] || 0, value.n || 0);
  }));
  const shown = Object.keys(CASE_LABELS).filter((key) => (sizes[key] || 0) >= MIN_CASE_PAIRS);
  const hidden = Object.keys(sizes).filter((key) => !shown.includes(key));
  select.innerHTML = `<option value="">All pairs</option>` + shown
    .map((key) => `<option value="${key}">${CASE_LABELS[key]} (${sizes[key]} pairs)</option>`).join("");
  const note = document.getElementById("case-filter-note");
  if (note) {
    note.textContent = !shown.length ? "No case tags in this data yet."
      : hidden.length ? `Hidden (under ${MIN_CASE_PAIRS} pairs): ${hidden.map((key) => CASE_LABELS[key] || key).join(", ")}` : "";
  }
  const hiddenNote = note ? note.textContent : "";
  select.addEventListener("change", () => {
    if (note) note.textContent = select.value ? (CASE_NOTES[select.value] || "") : hiddenNote;
    if (select.value) sortState = { key: "case_accuracy", direction: "desc" };
    else if (sortState.key === "case_accuracy") sortState = { key: "smolboard_score", direction: "desc" };
    renderTable();
  });
}

function formatValue(key, value) {
  if (value == null) return "—";
  if (key === "smolboard_score") return Number(value).toFixed(1);
  if (key.startsWith("acc_") || key === "case_accuracy") return Number(value).toFixed(3);
  if (key === "benchmark_date") return new Date(value).toISOString().slice(0, 10);
  if (["accuracy", "precision", "recall", "f1"].includes(key)) return Number(value).toFixed(3);
  if (key === "average_latency") return Number(value).toFixed(3);
  if (key === "tokens_per_second") return Number(value).toFixed(1);
  return value;
}

function getFilteredRows() {
  const activeTab = getActiveFilter();
  let rows = [...leaderboard];

  if (activeTab && activeTab !== "all" && activeTab !== "graphs") {
    rows = rows.filter((row) => row.parameter_bucket === activeTab);
  }

  const caseKey = getActiveCase();
  rows = rows.map((row) => ({ ...row, case_accuracy: caseKey ? row.cases?.[caseKey]?.accuracy ?? null : null }));

  rows.sort((a, b) => {
    const dir = sortState.direction === "asc" ? 1 : -1;
    const aVal = a[sortState.key];
    const bVal = b[sortState.key];
    if (aVal == null && bVal == null) return 0;
    if (aVal == null) return 1;
    if (bVal == null) return -1;
    if (typeof aVal === "string" && typeof bVal === "string") {
      return aVal.localeCompare(bVal) * dir;
    }
    return (Number(aVal) - Number(bVal)) * dir;
  });

  return rows;
}

function renderTable() {
  const rows = getFilteredRows();
  const tbody = document.getElementById("leaderboard-body");
  if (!tbody) return;
  const caseKey = getActiveCase();
  const caseHeader = document.querySelector('#leaderboard-table th[data-key="case_accuracy"]');
  if (caseHeader) {
    caseHeader.hidden = !caseKey;
  }
  const columns = [...document.querySelectorAll("#leaderboard-table th[data-key]")]
    .filter((header) => !header.hidden)
    .map((header) => header.dataset.key);

  tbody.innerHTML = rows.map((row) => `
    <tr>
      ${columns.map((key) => `<td>${key === "model" && row.model ? modelLink(row.model) : escapeHtml(key === "model" ? "unknown" : formatValue(key, row[key]))}</td>`).join("")}
    </tr>
  `).join("");

  renderMetricLeaders(rows);
}

function renderMetricLeaders(rows) {
  const container = document.getElementById("metric-leaders");
  if (!container) return;

  const metrics = ["smolboard_score", "acc_hard_negative", "f1", "accuracy", "precision", "recall", "average_latency", "tokens_per_second"];
  container.innerHTML = `
    <div class="metric-leaders-heading">
      <h2>Metric leaders</h2>
      <p>Top model within the selected parameter range</p>
    </div>
    <div class="metric-leader-grid">
      ${metrics.map((metric) => {
        const eligible = rows.filter((row) => row[metric] != null && Number.isFinite(Number(row[metric])));
        const winner = [...eligible].sort((a, b) =>
          metric === "average_latency"
            ? Number(a[metric]) - Number(b[metric])
            : Number(b[metric]) - Number(a[metric])
        )[0];
        if (!winner) return "";
        const value = formatValue(metric, winner[metric]);
        return `
          <article class="metric-leader-card">
            <p class="metric-leader-label">${METRIC_LABELS[metric]}</p>
            <h3>${winner.model ? modelLink(winner.model) : "Unknown model"}</h3>
            <strong>${value}${metric === "average_latency" ? " sec" : metric === "tokens_per_second" ? " tok/s" : ""}</strong>
            <p>${METRIC_DESCRIPTIONS[metric]}</p>
          </article>
        `;
      }).join("")}
    </div>
  `;
}

function populateModelCheckboxes() {
  const container = document.getElementById("model-checkboxes");
  if (!container) return;

  const uniqueModels = [...new Set(leaderboard.map((row) => row.model).filter(Boolean))];
  container.innerHTML = uniqueModels
    .map((name) => `
      <div class="model-picker-item">
        <input type="checkbox" class="model-checkbox" value="${escapeHtml(name)}" aria-label="Compare ${escapeHtml(name)}">
        ${modelLink(name)}
      </div>
    `)
    .join("");
}

function getSelectedModels() {
  return Array.from(document.querySelectorAll(".model-checkbox:checked")).map((el) => el.value);
}

function getSelectedMetrics() {
  return ["f1", "accuracy", "precision", "recall", "average_latency", "tokens_per_second"];
}

function getPageMode() {
  const path = window.location.pathname.split("/").pop() || "index.html";
  if (path.endsWith("compare.html")) return "compare";
  if (path.endsWith("add-model.html")) return "add-model";
  if (path.endsWith("leaderboard.html")) return "leaderboard";
  return "home";
}
/*
  if (!selectedModels.length) {
    container.innerHTML = "<p class=\"chart-empty-state\">Select one or more models to compare.</p>";
  const params = new URLSearchParams(window.location.search);
  return {
    models: (params.get("models") || "").split(",").map((item) => item.trim()).filter(Boolean),
  const sortMetric = document.getElementById("metric-sort")?.value || "f1";
  const rows = leaderboard.filter((row) => selectedModels.includes(row.model))
    .sort((a, b) => Number(b[sortMetric] || 0) - Number(a[sortMetric] || 0));
  container.innerHTML = rows.map((row) => `
    <div class="metric-chart">
      <h3>${row.model}</h3>
      <canvas data-model="${row.model}"></canvas>
      input.checked = models.length ? models.includes(input.value) : false;
    });
  }
  container.querySelectorAll("canvas[data-model]").forEach((canvas, index) => {
    const row = rows.find((item) => item.model === canvas.dataset.model);
    createRadarChart(canvas, row, undefined, index, true);
  const currentUrl = new URL(window.location.href);
  const currentPath = currentUrl.pathname;

function radarValues(row) {
  const maxTokens = Math.max(...leaderboard.map((item) => Number(item.tokens_per_second) || 0), 1);
  const maxLatency = Math.max(...leaderboard.map((item) => Number(item.average_latency) || 0), 1);
  return [Number(row?.f1) || 0, Number(row?.accuracy) || 0, Number(row?.precision) || 0,
    Number(row?.recall) || 0, Math.max(0, 1 - (Number(row?.average_latency) || 0) / maxLatency),
    Math.min(1, (Number(row?.tokens_per_second) || 0) / maxTokens)];
}

function chartFont(size = 12) {
  return { family: "Chivo, sans-serif", size };
}

function formatRadarMetric(row, index) {
  const values = [row?.f1, row?.accuracy, row?.precision, row?.recall, row?.average_latency, row?.tokens_per_second];
  if (index === 4) return `${Number(values[index] || 0).toFixed(3)} seconds`;
  if (index === 5) return `${Number(values[index] || 0).toFixed(1)} tokens/second`;
  return `${Number(values[index] || 0).toFixed(3)} score`;
}

function createBarChart(canvas, metric, rows) {
  if (typeof Chart === "undefined") return null;
  const chart = new Chart(canvas, {
    type: "bar",
    data: { labels: rows.map((row) => compactModelLabel(row.model)), datasets: [{
      label: METRIC_LABELS[metric], data: rows.map((row) => Number(row[metric]) || 0),
      backgroundColor: BAR_COLOR, borderColor: BAR_COLOR, borderWidth: 1, borderRadius: 3,
      barPercentage: 0.52, categoryPercentage: 0.72,
    }] },
    options: {
      responsive: true, maintainAspectRatio: false,
      animation: { duration: 650, easing: "easeOutQuart" },
      plugins: { legend: { display: false }, tooltip: { enabled: true } },
      scales: {
        x: { grid: { display: false }, ticks: { color: "#0d5138", font: chartFont(14), maxRotation: 0 } },
        y: { beginAtZero: true, grid: { color: "rgba(13, 81, 56, 0.28)", borderDash: [3, 4] }, ticks: { color: "#0d5138", font: chartFont(), maxTicksLimit: 5 } },
      },
    },
  });
  return chart;
}

function createRadarChart(canvas, row, values = radarValues(row), paletteIndex = 0, interactive = true) {
  if (typeof Chart === "undefined") return null;
  const color = interactive ? RADAR_PALETTE[paletteIndex % RADAR_PALETTE.length] : "#52af4b";
  return new Chart(canvas, {
    type: "radar",
    data: { labels: ["F1 Score", "Accuracy", "Precision", "Recall", "Latency", "Token Usage"], datasets: [{
      label: row?.model || "Model metrics", data: values,
      backgroundColor: interactive ? rgbaFromHex(color, 0.5) : "rgba(126, 224, 118, 0.7)",
      borderColor: color, borderWidth: 2, pointBackgroundColor: color, pointBorderColor: color,
      pointRadius: interactive ? 5 : 0, pointHoverRadius: interactive ? 9 : 0, pointHitRadius: interactive ? 32 : 0,
    }] },
    options: {
      responsive: true, maintainAspectRatio: false,
      animation: { duration: 700, easing: "easeInOutCubic" },
      events: interactive ? ["mousemove", "mouseout", "click", "touchstart", "touchmove"] : [],
      interaction: interactive ? { mode: "nearest", intersect: false } : { mode: "none" },
      plugins: { legend: { display: false }, tooltip: { enabled: interactive, callbacks: {
        title: (items) => items[0]?.label || "Metric",
        label: (context) => ` ${formatRadarMetric(row, context.dataIndex)}`,
      } } },
      scales: { r: { min: 0, max: 1, beginAtZero: true,
        angleLines: { color: "rgba(13, 81, 56, 0.28)" }, grid: { color: "rgba(13, 81, 56, 0.34)", borderDash: [2, 3] },
        pointLabels: { color: "#161616", font: chartFont() }, ticks: { display: false, stepSize: 0.2 } } },
    },
  });
}

function startRadarAnimation(chart, baseValues) {
  if (!chart) return;
  let current = [...baseValues]; let target = [...baseValues]; let lastTargetAt = performance.now();
  const tick = (now) => {
    if (now - lastTargetAt >= 1600) { target = baseValues.map(() => 0.24 + Math.random() * 0.76); lastTargetAt = now; }
    current = current.map((value, index) => value + (target[index] - value) * 0.018);
    chart.data.datasets[0].data = current; chart.update("none"); window.requestAnimationFrame(tick);
  };
  window.requestAnimationFrame(tick);
}

function renderHome() {
  const radar = document.getElementById("home-radar"); const chartContainer = document.getElementById("home-metric-charts");
  if (!radar || !chartContainer || typeof Chart === "undefined") return;
  const rows = [...leaderboard].sort((a, b) => Number(b.f1 || 0) - Number(a.f1 || 0));
  const metrics = ["f1", "tokens_per_second", "accuracy", "precision", "recall", "average_latency"];
  chartContainer.innerHTML = metrics.map((metric) => `<article class="home-metric" id="${metric === "tokens_per_second" ? "token-usage" : metric === "average_latency" ? "latency" : metric}"><h3>${METRIC_LABELS[metric]}</h3><canvas></canvas></article>`).join("");
  chartContainer.querySelectorAll("canvas").forEach((canvas, index) => createBarChart(canvas, metrics[index], rows.slice(0, 5)));
  startRadarAnimation(createRadarChart(radar, rows[0], undefined, 0, false), radarValues(rows[0] || {}));
}
  const basePath = currentPath.endsWith("/")
    ? currentPath
    : (currentPath.includes(".") ? currentPath.slice(0, currentPath.lastIndexOf("/") + 1) : `${currentPath}/`);
  const base = new URL(basePath, currentUrl.origin);
  return new URL(targetUrl, base).toString();
}

function getActiveFilter() {
  return document.querySelector(".filter-pill.is-active")?.dataset.filter
    || document.querySelector(".tab.is-active")?.dataset.filter
    || "all";
}

function adjustColor(hex, amount) {
  const raw = hex.replace("#", "");
  const num = Number.parseInt(raw, 16);
  const r = Math.min(255, Math.max(0, (num >> 16) + amount));
  const g = Math.min(255, Math.max(0, ((num >> 8) & 0x00ff) + amount));
  const b = Math.min(255, Math.max(0, (num & 0x0000ff) + amount));
  return `rgb(${r}, ${g}, ${b})`;
}

function compactModelLabel(model) {
  if (!model) return "";
  const cleaned = model.replace(/[_/]+/g, " ").trim();
  const parts = cleaned.split(/\s+/).filter(Boolean);
  if (parts.length <= 2) return parts.join(" ");
  return `${parts[0]} ${parts[1]} ${parts[2]}`.trim();
}

function drawBarChart(canvas, metric, rows, hoveredIndex = null) {
  const ctx = canvas.getContext("2d");
  const width = canvas.width;
  const height = canvas.height;
  const pad = { top: 20, right: 18, bottom: 96, left: 70 };
  const chartWidth = width - pad.left - pad.right;
  const chartHeight = height - pad.top - pad.bottom;
  const values = rows.map((row) => Number(row[metric] ?? 0));
  const maxValue = Math.max(...values, 0.0001);
  const steps = 5;
  const groupGap = rows.length ? chartWidth / rows.length : chartWidth;
  const barWidth = rows.length ? groupGap * 0.72 : chartWidth;

  ctx.clearRect(0, 0, width, height);
  ctx.fillStyle = "#dfead8";
  ctx.fillRect(0, 0, width, height);

  ctx.fillStyle = "#0c4d2d";
  ctx.lineWidth = 1;
  ctx.textAlign = "right";

  for (let i = 0; i <= steps; i += 1) {
    const tickValue = (maxValue / steps) * i;
    const y = pad.top + chartHeight - (chartHeight * i) / steps;
    const progress = (y - pad.top) / chartHeight;
    const alpha = 0.95 - progress * 0.8;
    ctx.strokeStyle = `rgba(12, 77, 45, ${Math.max(alpha, 0.15)})`;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(width - pad.right, y);
    ctx.stroke();
    ctx.fillText(tickValue.toFixed(metric === "average_latency" ? 1 : 3), pad.left - 10, y + 4);
  }

  for (let i = 0; i <= 12; i += 1) {
    const y = pad.top + (chartHeight / 12) * i;
    const alpha = 0.95 - (i / 12) * 0.75;
    ctx.strokeStyle = `rgba(12, 77, 45, ${Math.max(alpha, 0.15)})`;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + 4, y);
    ctx.stroke();
  }

  const leftAxisGradient = ctx.createLinearGradient(0, pad.top, 0, pad.top + chartHeight);
  leftAxisGradient.addColorStop(0, "rgba(12, 77, 45, 0.9)");
  leftAxisGradient.addColorStop(0.5, "rgba(12, 77, 45, 0.55)");
  leftAxisGradient.addColorStop(1, "rgba(12, 77, 45, 0.2)");
  ctx.strokeStyle = leftAxisGradient;
  ctx.beginPath();
  ctx.moveTo(pad.left, pad.top);
  ctx.lineTo(pad.left, pad.top + chartHeight);
  ctx.stroke();

  const bottomAxisGradient = ctx.createLinearGradient(pad.left, 0, width - pad.right, 0);
  bottomAxisGradient.addColorStop(0, "rgba(12, 77, 45, 0.9)");
  bottomAxisGradient.addColorStop(0.5, "rgba(12, 77, 45, 0.55)");
  bottomAxisGradient.addColorStop(1, "rgba(12, 77, 45, 0.2)");
  ctx.strokeStyle = bottomAxisGradient;
  ctx.beginPath();
  ctx.moveTo(pad.left, pad.top + chartHeight);
  ctx.lineTo(width - pad.right, pad.top + chartHeight);
  ctx.stroke();

  ctx.font = "11px sans-serif";
  ctx.textAlign = "center";
  rows.forEach((row, index) => {
    const value = Number(row[metric] ?? 0);
    const x = pad.left + index * groupGap + (groupGap - barWidth) / 2;
    const barHeight = (value / maxValue) * chartHeight;
    const y = pad.top + chartHeight - barHeight;
    const isHovered = hoveredIndex === index;
    const baseColor = METRIC_COLORS[metric] || "#4c78a8";

    ctx.fillStyle = isHovered ? adjustColor(baseColor, 30) : baseColor;
    ctx.fillRect(x, y, barWidth, barHeight);

    if (isHovered) {
      ctx.strokeStyle = "#0c4d2d";
      ctx.lineWidth = 2;
      ctx.strokeRect(x - 1, y - 1, barWidth + 2, barHeight + 2);

      const tooltipValue = value.toFixed(metric === "average_latency" ? 1 : 3);
      const tooltipWidth = 92;
      const tooltipHeight = 38;
      const tooltipX = Math.min(Math.max(x + barWidth / 2 - tooltipWidth / 2, 18), width - tooltipWidth - 18);
      const tooltipY = Math.max(y - tooltipHeight - 12, 18);

      ctx.fillStyle = "rgba(11, 48, 31, 0.9)";
      ctx.fillRect(tooltipX, tooltipY, tooltipWidth, tooltipHeight);
      ctx.strokeStyle = "rgba(255, 255, 255, 0.2)";
      ctx.strokeRect(tooltipX, tooltipY, tooltipWidth, tooltipHeight);
      ctx.fillStyle = "#eaf7ef";
      ctx.font = "bold 11px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText(`${METRIC_LABELS[metric] || metric}`, tooltipX + tooltipWidth / 2, tooltipY + 15);
      ctx.font = "11px sans-serif";
      ctx.fillText(tooltipValue, tooltipX + tooltipWidth / 2, tooltipY + 30);
    }

    ctx.fillStyle = "#0c4d2d";
    const label = compactModelLabel(row.model);
    const shouldRotate = rows.length > 7;
    ctx.save();
    ctx.translate(x + barWidth / 2, height - 62);
    ctx.rotate(shouldRotate ? -Math.PI / 20 : 0);
    ctx.textAlign = "center";
    ctx.textBaseline = "top";
    ctx.fillText(label, 0, 0);
    ctx.restore();
  });

  ctx.fillStyle = "#0c4d2d";
  ctx.font = "bold 12px sans-serif";
  ctx.textAlign = "center";
  ctx.fillText(METRIC_LABELS[metric] || metric, width / 2, 16);
  ctx.save();
  ctx.translate(18, height / 2);
  ctx.rotate(-Math.PI / 2);
  ctx.fillText("Value", 0, 0);
  ctx.restore();
  ctx.fillText("Model", width / 2, height - 12);
  canvas.__chartMeta = { rows, metric, groupGap, barWidth, pad, chartHeight };
}

function renderMetricCharts() {
  const container = document.getElementById("metric-charts");
  if (!container) return;

  const selectedModels = getSelectedModels();
  const selectedMetrics = getSelectedMetrics();

  if (!selectedModels.length || !selectedMetrics.length) {
    container.innerHTML = "<p class=\"chart-empty-state\">Select at least one model and one metric.</p>";
    return;
  }

  const selectedCount = selectedMetrics.length;
  const maxWidth = selectedCount === 1 ? "min(1000px, 68vw)" : selectedCount === 2 ? "50vw" : "none";
  container.style.setProperty("--chart-max-width", maxWidth);

  const rows = leaderboard.filter((row) => selectedModels.includes(row.model));
  container.innerHTML = selectedMetrics.map((metric) => `
    <div class="metric-chart">
      <h3>${METRIC_LABELS[metric] || metric}</h3>
      <canvas width="640" height="360" data-metric="${metric}"></canvas>
    </div>
  `).join("");

  container.querySelectorAll("canvas[data-metric]").forEach((canvas) => {
    const metric = canvas.dataset.metric;
    const renderHover = (event) => {
      const rect = canvas.getBoundingClientRect();
      const x = ((event.clientX - rect.left) / rect.width) * canvas.width;
      const y = ((event.clientY - rect.top) / rect.height) * canvas.height;
      const meta = canvas.__chartMeta || { rows, metric, groupGap: canvas.width / Math.max(rows.length, 1), barWidth: (canvas.width / Math.max(rows.length, 1)) * 0.72, pad: { left: 70, top: 20, right: 18, bottom: 70 } };
      const groupGap = meta.groupGap;
      const barWidth = meta.barWidth;
      const idx = rows.findIndex((_, index) => {
        const left = meta.pad.left + index * groupGap + (groupGap - barWidth) / 2;
        const right = left + barWidth;
        const top = meta.pad.top;
        const bottom = meta.pad.top + meta.chartHeight;
        return x >= left && x <= right && y >= top && y <= bottom;
      });
      drawBarChart(canvas, metric, rows, idx >= 0 ? idx : null);
    };

    canvas.onmousemove = renderHover;
    canvas.onmouseleave = () => drawBarChart(canvas, metric, rows, null);
    drawBarChart(canvas, metric, rows, null);
  });
}

*/

function getUrlState() {
  const params = new URLSearchParams(window.location.search);
  return {
    models: (params.get("models") || "").split(",").map((item) => item.trim()).filter(Boolean),
    metrics: (params.get("metrics") || "").split(",").map((item) => item.trim()).filter(Boolean),
  };
}

function applyStateFromUrl() {
  const { models } = getUrlState();
  const hasSelection = new URLSearchParams(window.location.search).has("models");
  document.querySelectorAll(".model-checkbox").forEach((input) => {
    input.checked = hasSelection ? models.includes(input.value) : true;
  });
  updateModelCount();
}

function syncStateToUrl() {
  const selectedModels = getSelectedModels();
  const params = new URLSearchParams(window.location.search);
  params.set("models", selectedModels.join(","));
  const nextUrl = `${window.location.pathname}${params.toString() ? `?${params.toString()}` : ""}`;
  window.history.replaceState({}, "", nextUrl);
}

function resolveSiteUrl(targetUrl) {
  return new URL(targetUrl, window.location.href).toString();
}

function getActiveFilter() {
  return document.querySelector(".filter-pill.is-active")?.dataset.filter || "all";
}

function renderMetricCharts() {
  const container = document.getElementById("metric-charts");
  if (!container) return;
  if (typeof Chart === "undefined") {
    container.textContent = "Charts could not be loaded. Please check your connection and refresh.";
    return;
  }
  container.querySelectorAll("canvas").forEach((canvas) => Chart.getChart(canvas)?.destroy());
  const selectedModels = getSelectedModels();
  const unavailable = ["average_latency", "tokens_per_second"]
    .filter((metric) => !leaderboard.some((row) => row[metric] != null && Number.isFinite(Number(row[metric]))));
  const note = document.getElementById("unavailable-metrics");
  if (note) note.textContent = unavailable.length
    ? `Not shown: ${unavailable.map((metric) => METRIC_LABELS[metric]).join(" and ")}. No measurements are available in this dataset.`
    : "";
  if (!selectedModels.length) {
    container.innerHTML = "<p class=\"chart-empty-state\">Select one or more models to compare.</p>";
    return;
  }
  const sortMetric = document.getElementById("metric-sort")?.value || "f1";
  const rows = leaderboard.filter((row) => selectedModels.includes(row.model))
    .sort((a, b) => {
      if (a[sortMetric] == null) return b[sortMetric] == null ? 0 : 1;
      if (b[sortMetric] == null) return -1;
      return (Number(a[sortMetric]) - Number(b[sortMetric])) * (sortMetric === "average_latency" ? 1 : -1);
    });
  container.innerHTML = rows.map((row) => `<div class="metric-chart"><h3>${modelLink(row.model)}</h3><canvas data-model="${escapeHtml(row.model)}"></canvas></div>`).join("");
  container.querySelectorAll("canvas[data-model]").forEach((canvas, index) => {
    const row = rows.find((item) => item.model === canvas.dataset.model);
    createRadarChart(canvas, row, undefined, index, true);
  });
}

function radarValues(row) {
  const maxTokens = Math.max(...leaderboard.map((item) => Number(item.tokens_per_second) || 0), 1);
  const maxLatency = Math.max(...leaderboard.map((item) => Number(item.average_latency) || 0), 1);
  return [row?.f1, row?.accuracy, row?.precision, row?.recall,
    row?.average_latency == null ? null : Math.max(0, 1 - Number(row.average_latency) / maxLatency),
    row?.tokens_per_second == null ? null : Math.min(1, Number(row.tokens_per_second) / maxTokens)];
}

function chartFont(size = 12) { return { family: "Segoe UI, sans-serif", size }; }

function compactModelLabel(model) {
  if (!model) return "";
  const parts = model.replace(/[_/]+/g, " ").trim().split(/\s+/).filter(Boolean);
  return parts.slice(0, 3).join(" ");
}

function formatRadarMetric(row, index) {
  const values = [row?.f1, row?.accuracy, row?.precision, row?.recall, row?.average_latency, row?.tokens_per_second];
  if (index === 4) return `${Number(values[index] || 0).toFixed(3)} seconds`;
  if (index === 5) return `${Number(values[index] || 0).toFixed(1)} tokens/second`;
  return `${Number(values[index] || 0).toFixed(3)} score`;
}

function createBarChart(canvas, metric, rows) {
  if (typeof Chart === "undefined") return null;
  return new Chart(canvas, { type: "bar", data: { labels: rows.map((row) => row.model), datasets: [{
    label: METRIC_LABELS[metric], data: rows.map((row) => Number(row[metric])), backgroundColor: BAR_COLOR,
    borderRadius: 2, barThickness: 13,
  }] }, options: { indexAxis: "y", responsive: true, maintainAspectRatio: false, animation: { duration: 400 },
    plugins: { legend: { display: false }, tooltip: { enabled: true } },
    scales: { y: { grid: { display: false }, ticks: { color: "#30343c", font: chartFont(12), autoSkip: false } },
      x: { beginAtZero: true, grid: { color: "#e9e9e7" }, ticks: { color: "#626772", font: chartFont(11), maxTicksLimit: 5 } } } } });
}

function createRadarChart(canvas, row, values = radarValues(row), paletteIndex = 0, interactive = true) {
  if (typeof Chart === "undefined") return null;
  const color = RADAR_PALETTE[paletteIndex % RADAR_PALETTE.length];
  const metrics = ["f1", "accuracy", "precision", "recall", "average_latency", "tokens_per_second"];
  const labels = ["F1 Score", "Accuracy", "Precision", "Recall", "Latency", "Token Throughput"];
  const availableIndices = metrics.map((metric, index) =>
    leaderboard.some((item) => item[metric] != null && Number.isFinite(Number(item[metric]))) ? index : -1
  ).filter((index) => index >= 0);
  const availableValues = availableIndices.map((index) => values[index] == null ? null : Number(values[index]));
  return new Chart(canvas, { type: "radar", data: { labels: availableIndices.map((index) => labels[index]), datasets: [{
    label: row?.model || "Model metrics", data: availableValues, fill: availableValues.every((value) => value != null), backgroundColor: rgbaFromHex(color, 0.16),
    borderColor: color, borderWidth: 2, pointBackgroundColor: color, pointBorderColor: color, pointRadius: interactive ? 4 : 0,
    pointHoverRadius: interactive ? 9 : 0, pointHitRadius: interactive ? 32 : 0,
  }] }, options: { responsive: true, maintainAspectRatio: false, animation: { duration: 700, easing: "easeInOutCubic" },
    events: interactive ? ["mousemove", "mouseout", "click", "touchstart", "touchmove"] : [], interaction: interactive ? { mode: "nearest", intersect: false } : { mode: "none" },
    plugins: { legend: { display: false }, tooltip: { enabled: interactive, callbacks: { title: (items) => items[0]?.label || "Metric", label: (context) => ` ${formatRadarMetric(row, availableIndices[context.dataIndex])}` } } },
    scales: { r: { min: 0, max: 1, beginAtZero: true, angleLines: { color: "#d9dce1" }, grid: { color: "#d9dce1" }, pointLabels: { color: "#474c56", font: chartFont(canvas.closest(".profile-radar-card") ? 14 : 11) }, ticks: { display: false, stepSize: 0.2 } } } } });
}

function renderHome() {
  const chartContainer = document.getElementById("home-metric-charts");
  if (!chartContainer) return;
  const metrics = ["f1", "tokens_per_second", "accuracy", "precision", "recall", "average_latency"];
  chartContainer.innerHTML = metrics.map((metric) => {
    const rows = leaderboard.filter((row) => row[metric] != null && Number.isFinite(Number(row[metric])))
      .sort((a, b) => (Number(a[metric]) - Number(b[metric])) * (metric === "average_latency" ? 1 : -1)).slice(0, 10);
    const id = metric === "tokens_per_second" ? "token-usage" : metric === "average_latency" ? "latency" : metric;
    const max = Math.max(...rows.map((row) => Number(row[metric])), 0);
    const bars = rows.map((row) => {
      const value = Number(row[metric]);
      const width = max > 0 ? Math.max(0, Math.min(100, value / max * 100)) : 0;
      return `<div class="home-bar-row">${modelLink(row.model)}<div class="home-bar-track"><span class="home-bar" style="width: ${width}%"></span></div><span class="home-bar-value">${escapeHtml(formatValue(metric, value))}</span></div>`;
    }).join("");
    return `<article class="home-metric" id="${id}"><div class="chart-heading"><h3>${METRIC_LABELS[metric]}</h3><span>${metric === "average_latency" ? "Lower is better" : "Higher is better"}</span></div>${rows.length ? `<div class="home-bars" aria-label="${METRIC_LABELS[metric]} model rankings">${bars}</div>` : '<p class="chart-no-data">No measurements available yet.</p>'}</article>`;
  }).join("");
}

const PROFILE_METRICS = [
  "smolboard_score", "accuracy", "f1", "precision", "recall",
  "acc_match", "acc_easy_negative", "acc_hard_negative",
  "parse_failure_rate", "average_latency", "tokens_per_second",
];
const PROFILE_DETAILS = ["model_name", "dataset", "prompt", "n_pairs", "benchmark_date", "parameter_count", "parameter_bucket"];
const PROFILE_LABELS = {
  ...METRIC_LABELS,
  model_name: "Model name",
  dataset: "Dataset",
  prompt: "Prompt",
  n_pairs: "Pairs evaluated",
  benchmark_date: "Benchmark date",
  parameter_count: "Parameters",
  parameter_bucket: "Parameter bucket",
  parse_failure_rate: "Parse failure rate",
  n: "Pairs",
};

function profileLabel(key) {
  return PROFILE_LABELS[key] || CASE_LABELS[key] || key.replace(/_/g, " ").replace(/^./, (letter) => letter.toUpperCase());
}

function profileValue(key, value) {
  if (value == null || value === "") return "Not available";
  if (typeof value === "object") return JSON.stringify(value);
  if ((key === "parameter_count" || key === "n_pairs" || key === "n") && typeof value === "number") {
    return value.toLocaleString("en-US");
  }
  if (key === "average_latency") return `${value} seconds`;
  if (key === "tokens_per_second") return `${value} tokens/second`;
  return String(value);
}

function profileFields(entries) {
  return `<dl class="profile-fields">${entries.map(([key, value]) => `
    <div><dt>${escapeHtml(profileLabel(key))}</dt><dd>${escapeHtml(profileValue(key, value))}</dd></div>
  `).join("")}</dl>`;
}

function renderModelProfile() {
  const container = document.getElementById("model-profile");
  if (!container) return;
  const params = new URLSearchParams(window.location.search);
  const name = params.get("model");
  const leaderboardUrl = new URL("leaderboard.html", SITE_BASE);
  if (params.get("data")) leaderboardUrl.searchParams.set("data", params.get("data"));
  const backLink = escapeHtml(leaderboardUrl.href);
  const rows = leaderboard.filter((row) => row.model === name);
  if (!name || !rows.length) {
    container.innerHTML = `<p class="eyebrow">Model profile</p><h1 class="page-title">Model not found</h1><p class="page-intro">${name ? `No benchmark results found for ${escapeHtml(name)} in this dataset.` : "Choose a model from the leaderboard or graphs page."}</p><a class="profile-back" href="${backLink}">View leaderboard →</a>`;
    return;
  }

  document.title = `${name} | Terraforma SMOLBoard`;
  container.innerHTML = `
    <a class="profile-back" href="${backLink}">← Leaderboard</a>
    <p class="eyebrow">Model profile</p>
    <h1 class="page-title profile-title">${escapeHtml(name)}</h1>
    ${rows.map((row, index) => {
      const metricEntries = PROFILE_METRICS.map((key) => [key, row[key]]);
      const detailEntries = PROFILE_DETAILS.filter((key) => key in row).map((key) => [key, row[key]]);
      const extraEntries = Object.entries(row).filter(([key]) =>
        key !== "model" && key !== "cases" && !PROFILE_METRICS.includes(key) && !PROFILE_DETAILS.includes(key)
      );
      const cases = Object.entries(row.cases || {});
      return `<section class="profile-record">
        ${rows.length > 1 ? `<h2 class="profile-record-title">Benchmark record ${index + 1}</h2>` : ""}
        <div class="profile-overview">
          <div class="profile-statistics">
            <h2>Benchmark statistics</h2>
            <p class="profile-note">Values are shown as recorded in the benchmark data.</p>
            ${profileFields(metricEntries)}
            <h2>Benchmark details</h2>
            ${profileFields([...detailEntries, ...extraEntries])}
          </div>
          <div class="profile-radar-card">
            <h2>Model performance</h2>
            <p class="profile-note">Hover over points for measured values. Latency and token throughput are normalized across the dataset; unavailable metrics are omitted.</p>
            <div class="profile-radar-wrap"><canvas id="profile-radar-${index}" role="img" aria-label="Radar chart for ${escapeHtml(name)}. Benchmark values are listed alongside this chart."></canvas></div>
            <p class="profile-chart-status" id="profile-chart-status-${index}"></p>
          </div>
        </div>
        <div class="profile-cases">
          <h2>Case-level results</h2>
          <p class="profile-note">Accuracy and pair counts for all available case tags, including small samples.</p>
          ${cases.length ? `<div class="profile-case-grid">${cases.map(([key, value]) => `<article class="profile-case"><h3>${escapeHtml(profileLabel(key))}</h3>${profileFields(value && typeof value === "object" && !Array.isArray(value) ? Object.entries(value) : [["value", value]])}</article>`).join("")}</div>` : '<p class="profile-note">No case-level results available.</p>'}
        </div>
      </section>`;
    }).join("")}
  `;
  rows.forEach((row, index) => {
    const canvas = document.getElementById(`profile-radar-${index}`);
    const status = document.getElementById(`profile-chart-status-${index}`);
    if (typeof Chart === "undefined") {
      canvas.hidden = true;
      status.textContent = "The chart could not be loaded. Please check your connection and refresh.";
    } else if (!["f1", "accuracy", "precision", "recall", "average_latency", "tokens_per_second"].some((key) => row[key] != null && Number.isFinite(Number(row[key])))) {
      canvas.hidden = true;
      status.textContent = "No radar chart measurements are available for this model.";
    } else {
      createRadarChart(canvas, row);
    }
  });
}

function updateModelCount() {
  const count = document.getElementById("model-count");
  if (count) count.textContent = `${getSelectedModels().length} of ${document.querySelectorAll(".model-checkbox").length} selected`;
}

function attachEvents() {
  document.querySelectorAll(".filter-pill").forEach((button) => {
    button.setAttribute("aria-pressed", String(button.classList.contains("is-active")));
    button.addEventListener("click", () => {
      document.querySelectorAll(".filter-pill").forEach((pill) => {
        pill.classList.remove("is-active");
        pill.setAttribute("aria-pressed", "false");
      });
      button.classList.add("is-active");
      button.setAttribute("aria-pressed", "true");
      renderTable();
    });
  });

  document.querySelectorAll("#leaderboard-table th[data-key]").forEach((header) => {
    header.addEventListener("click", () => {
      const key = header.dataset.key;
      if (sortState.key === key) {
        sortState.direction = sortState.direction === "asc" ? "desc" : "asc";
      } else {
        sortState.key = key;
        sortState.direction = "desc";
      }
      renderTable();
    });
  });

  document.addEventListener("change", (event) => {
    if (event.target.matches(".model-checkbox") || event.target.matches("#metric-checkboxes input")) {
      syncStateToUrl();
      updateModelCount();
      renderMetricCharts();
    }
  });

  document.getElementById("metric-sort")?.addEventListener("change", renderMetricCharts);
  document.getElementById("model-search")?.addEventListener("input", (event) => {
    const query = event.target.value.trim().toLowerCase();
    document.querySelectorAll("#model-checkboxes .model-picker-item").forEach((item) => {
      item.hidden = !item.textContent.toLowerCase().includes(query);
    });
  });
  [["select-all-models", true], ["clear-models", false]].forEach(([id, checked]) => {
    document.getElementById(id)?.addEventListener("click", () => {
      document.querySelectorAll(".model-checkbox").forEach((input) => { input.checked = checked; });
      syncStateToUrl();
      updateModelCount();
      renderMetricCharts();
    });
  });
}

setupModelForm();
attachEvents();
loadData().catch((error) => {
  console.error(error);
  const container = document.getElementById("model-profile") || document.getElementById("home-metric-charts") || document.getElementById("metric-charts") || document.getElementById("leaderboard-body");
  if (container) {
    if (container.tagName === "TBODY") {
      const row = container.insertRow();
      const cell = row.insertCell();
      cell.colSpan = document.querySelectorAll("#leaderboard-table th").length;
      cell.textContent = "Benchmark data could not be loaded. Please refresh and try again.";
    } else {
      container.textContent = "Benchmark data could not be loaded. Please refresh and try again.";
    }
  }
});
