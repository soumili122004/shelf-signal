// Chart.js configuration builders. Every chart is created through `renderChart`
// so it can be rebuilt with the new palette when the theme changes.

import { palette, withAlpha } from "./theme.js";

const registry = new Map(); // canvasId -> config builder

const MODEL_NAMES = {
  LinearSVC: "Linear SVM",
  LogisticRegression: "Logistic regression",
  RandomForestClassifier: "Random forest",
};
export const friendlyModelName = (name) => MODEL_NAMES[name] || name;

const percent = (value, digits = 0) => `${(value * 100).toFixed(digits)}%`;

function applyDefaults(p) {
  Chart.defaults.font.family = getComputedStyle(document.body).fontFamily;
  Chart.defaults.font.size = 12;
  Chart.defaults.color = p.muted;
  Chart.defaults.borderColor = withAlpha(p.border, 0.7);
  Chart.defaults.plugins.tooltip.backgroundColor = p.text;
  Chart.defaults.plugins.tooltip.titleColor = p.surface;
  Chart.defaults.plugins.tooltip.bodyColor = p.surface;
  Chart.defaults.plugins.tooltip.padding = 10;
  Chart.defaults.plugins.tooltip.cornerRadius = 10;
  Chart.defaults.plugins.legend.labels.usePointStyle = true;
  Chart.defaults.plugins.legend.labels.boxHeight = 8;
  Chart.defaults.animation.duration = window.matchMedia("(prefers-reduced-motion: reduce)").matches ? 0 : 700;
}

/** Create (or recreate) a chart on the given canvas. */
export function renderChart(canvasId, buildConfig) {
  const canvas = document.getElementById(canvasId);
  Chart.getChart(canvas)?.destroy();
  const p = palette();
  applyDefaults(p);
  registry.set(canvasId, buildConfig);
  return new Chart(canvas, buildConfig(p));
}

/** Redraw every chart, e.g. after a theme switch. */
export function refreshCharts() {
  for (const [id, build] of registry) renderChart(id, build);
}

// ---------------------------------------------------------------------------
// Explore section
// ---------------------------------------------------------------------------

export const helpfulnessChart = (hist) => (p) => ({
  type: "bar",
  data: {
    labels: hist.bins,
    datasets: [
      { label: "Popular", data: hist.popular, backgroundColor: withAlpha(p.primary, 0.85), borderRadius: 6 },
      { label: "Unpopular", data: hist.unpopular, backgroundColor: withAlpha(p.negative, 0.6), borderRadius: 6 },
    ],
  },
  options: {
    maintainAspectRatio: false,
    scales: {
      x: { stacked: true, grid: { display: false }, title: { display: true, text: "Helpfulness ratio (helpful ÷ total votes)" } },
      y: { stacked: true, title: { display: true, text: "Reviews" }, ticks: { precision: 0 } },
    },
    plugins: {
      legend: { position: "top", align: "end" },
      tooltip: { mode: "index", intersect: false },
    },
  },
});

export const categoryChart = (categories, selected, onSelect) => (p) => {
  const rows = [...categories].sort((a, b) => b.popular_rate - a.popular_rate);
  return {
    type: "bar",
    data: {
      labels: rows.map((r) => r.name),
      datasets: [{
        label: "Popular share",
        data: rows.map((r) => r.popular_rate),
        backgroundColor: rows.map((r) =>
          r.name === selected ? p.primary : withAlpha(p.secondary, 0.35)),
        borderRadius: 6,
      }],
    },
    options: {
      indexAxis: "y",
      maintainAspectRatio: false,
      onClick: (_, elements) => elements.length && onSelect(rows[elements[0].index].name),
      onHover: (event, elements) => { event.native.target.style.cursor = elements.length ? "pointer" : "default"; },
      scales: {
        x: { min: 0, max: 1, ticks: { callback: (v) => percent(v) } },
        y: { grid: { display: false } },
      },
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { label: (ctx) => ` ${percent(ctx.raw, 1)} popular · ${rows[ctx.dataIndex].count} books` } },
      },
    },
  };
};

export const votesChart = (trend) => (p) => ({
  data: {
    labels: trend.labels,
    datasets: [
      {
        type: "line", label: "Popular share", data: trend.popular_rate, yAxisID: "rate",
        borderColor: p.primary, backgroundColor: withAlpha(p.primary, 0.12), fill: true,
        tension: 0.35, pointRadius: 4, pointBackgroundColor: p.primary,
      },
      {
        type: "bar", label: "Books", data: trend.count, yAxisID: "count",
        backgroundColor: withAlpha(p.secondary, 0.25), borderRadius: 6,
      },
    ],
  },
  options: {
    maintainAspectRatio: false,
    interaction: { mode: "index", intersect: false },
    scales: {
      x: { grid: { display: false }, title: { display: true, text: "Helpfulness votes received" } },
      rate: { position: "left", min: 0, max: 1, ticks: { callback: (v) => percent(v) } },
      count: { position: "right", grid: { display: false }, ticks: { precision: 0 } },
    },
    plugins: {
      legend: { position: "top", align: "end" },
      tooltip: { callbacks: { label: (ctx) => ctx.dataset.yAxisID === "rate" ? ` ${percent(ctx.raw, 1)} popular` : ` ${ctx.raw} books` } },
    },
  },
});

// ---------------------------------------------------------------------------
// Model section
// ---------------------------------------------------------------------------

export const modelChart = (comparison, baseline, selectedModel) => (p) => {
  const rows = [
    ...comparison.map((m) => ({ name: friendlyModelName(m.model), value: m.cv_accuracy, std: m.cv_std, best: m.model === selectedModel })),
    { name: "Majority-class guess", value: baseline, std: 0, baseline: true },
  ];
  // Zoom the axis to the range of scores (in 10% steps) so differences stay visible.
  const values = rows.map((r) => r.value);
  const axisMin = Math.max(0, Math.floor((Math.min(...values) - 0.05) * 10) / 10);
  const axisMax = Math.min(1, Math.ceil((Math.max(...values) + 0.03) * 10) / 10);
  return {
    type: "bar",
    data: {
      labels: rows.map((r) => r.name),
      datasets: [{
        data: rows.map((r) => r.value),
        backgroundColor: rows.map((r) => r.best ? p.primary : r.baseline ? withAlpha(p.accent, 0.55) : withAlpha(p.secondary, 0.45)),
        borderRadius: 8,
        barThickness: 26,
      }],
    },
    options: {
      indexAxis: "y",
      maintainAspectRatio: false,
      scales: {
        x: { min: axisMin, max: axisMax, ticks: { callback: (v) => percent(v) } },
        y: { grid: { display: false } },
      },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (ctx) => {
              const row = rows[ctx.dataIndex];
              const spread = row.std ? ` ± ${percent(row.std, 1)}` : "";
              return ` ${percent(row.value, 1)}${spread}${row.best ? " · selected" : ""}`;
            },
          },
        },
      },
    },
  };
};

export const featuresChart = (features, direction) => (p) => {
  const rows = features
    .filter((f) => f.direction === direction)
    .map((f) => ({ ...f, size: Math.abs(f.weight) }))
    .sort((a, b) => b.size - a.size)
    .slice(0, 12);
  const color = direction === "Popular" ? p.primary : p.negative;
  return {
    type: "bar",
    data: {
      labels: rows.map((r) => `${r.label}  ·  ${r.source.toLowerCase()}`),
      datasets: [{ data: rows.map((r) => r.size), backgroundColor: withAlpha(color, 0.8), borderRadius: 6 }],
    },
    options: {
      indexAxis: "y",
      maintainAspectRatio: false,
      scales: {
        x: { title: { display: true, text: "Weight (strength of the signal)" } },
        y: { grid: { display: false } },
      },
      plugins: {
        legend: { display: false },
        tooltip: { callbacks: { label: (ctx) => ` weight ${rows[ctx.dataIndex].weight.toFixed(3)}` } },
      },
    },
  };
};
