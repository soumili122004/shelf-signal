// Hero stats, "Explore", "Model" and "Pipeline" sections, all driven by /api/insights.

import {
  categoryChart,
  featuresChart,
  friendlyModelName,
  helpfulnessChart,
  modelChart,
  renderChart,
  votesChart,
} from "./charts.js";

const el = (id) => document.getElementById(id);
const percent = (value, digits = 1) => `${(value * 100).toFixed(digits)}%`;

// ---------------------------------------------------------------------------
// Hero
// ---------------------------------------------------------------------------

/** Count a number up from zero; `format` turns the running value into text. */
function countUp(node, target, format) {
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduce) { node.textContent = format(target); return; }
  const start = performance.now();
  const duration = 1200;
  const step = (now) => {
    const t = Math.min(1, (now - start) / duration);
    node.textContent = format(target * (1 - (1 - t) ** 3));
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

export function renderHeroStats({ dataset, metrics }) {
  const stat = (name) => document.querySelector(`[data-stat="${name}"]`);
  countUp(stat("books"), dataset.clean_rows, (v) => Math.round(v).toLocaleString());
  countUp(stat("accuracy"), metrics.accuracy, (v) => percent(v));
  countUp(stat("roc_auc"), metrics.roc_auc, (v) => v.toFixed(2));
  const lift = (metrics.accuracy - metrics.baseline_cv_accuracy) * 100;
  countUp(stat("lift"), lift, (v) => `+${v.toFixed(0)} pts`);
}

// ---------------------------------------------------------------------------
// Explore
// ---------------------------------------------------------------------------

function renderCategoryFacts(stats) {
  const facts = [
    ["Books", stats.count.toLocaleString()],
    ["Popular", percent(stats.popular_rate, 0)],
    ["Median price", stats.median_price == null ? "–" : `$${stats.median_price.toFixed(2)}`],
    ["Avg. votes", stats.avg_votes.toFixed(1)],
  ];
  const container = el("category-facts");
  container.replaceChildren(...facts.map(([label, value]) => {
    const item = document.createElement("div");
    item.innerHTML = "<dt></dt><dd></dd>";
    item.querySelector("dt").textContent = label;
    item.querySelector("dd").textContent = value;
    return item;
  }));
}

function renderQuality(dataset) {
  const items = [
    { value: dataset.raw_rows.toLocaleString(), label: "raw rows loaded" },
    { value: dataset.removed_rows.toLocaleString(), label: "duplicates & unlabelled rows removed" },
    ...Object.entries(dataset.missing_pct).map(([name, pct]) => ({
      value: `${pct}%`, label: `${name} missing (imputed or flagged)`, bar: pct,
    })),
  ];
  el("quality").replaceChildren(...items.map((item) => {
    const node = document.createElement("div");
    node.className = "quality__item";
    node.innerHTML = "<strong></strong><span></span>";
    node.querySelector("strong").textContent = item.value;
    node.querySelector("span").textContent = item.label;
    if (item.bar != null) {
      const bar = document.createElement("div");
      bar.className = "quality__bar";
      bar.innerHTML = `<i style="width:${Math.min(100, item.bar * 3)}%"></i>`; // ×3 so small shares stay visible
      node.append(bar);
    }
    return node;
  }));
}

export function initExplore(insights) {
  const { categories, helpfulness, votes_trend: votesTrend, overall, dataset } = insights;
  const chips = el("category-chips");
  const names = ["All", ...categories.map((c) => c.name)];

  const select = (name) => {
    chips.querySelectorAll(".chip").forEach((chip) => {
      const active = chip.dataset.category === name;
      chip.classList.toggle("is-active", active);
      chip.setAttribute("aria-selected", String(active));
    });
    renderChart("helpfulness-chart", helpfulnessChart(helpfulness[name]));
    renderCategoryFacts(name === "All" ? overall : categories.find((c) => c.name === name));
    renderChart("category-chart", categoryChart(categories, name, (picked) => {
      select(picked);
      el("category-chips").scrollIntoView({ behavior: "smooth", block: "center" });
    }));
  };

  chips.replaceChildren(...names.map((name) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "chip";
    chip.role = "tab";
    chip.dataset.category = name;
    chip.textContent = name;
    chip.addEventListener("click", () => select(name));
    return chip;
  }));

  select("All");
  renderChart("votes-chart", votesChart(votesTrend));
  renderQuality(dataset);
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

function renderMetricTiles(metrics) {
  const tiles = [
    ["Accuracy", metrics.accuracy, "share of correct predictions"],
    ["Precision", metrics.precision, "predicted popular that were"],
    ["Recall", metrics.recall, "popular books we caught"],
    ["F1 score", metrics.f1, "balance of the two"],
    ["ROC-AUC", metrics.roc_auc, "ranking quality (0.5 = random)"],
  ];
  el("metric-tiles").replaceChildren(...tiles.map(([name, value, hint]) => {
    const tile = document.createElement("div");
    tile.className = "metric";
    tile.innerHTML = `<div class="metric__name"></div><div class="metric__value"></div><div class="metric__hint"></div>`;
    tile.querySelector(".metric__name").textContent = name;
    tile.querySelector(".metric__value").textContent = name === "ROC-AUC" ? value.toFixed(3) : percent(value);
    tile.querySelector(".metric__hint").textContent = hint;
    return tile;
  }));
}

function renderConfusion(matrix) {
  // matrix rows = actual [Unpopular, Popular], columns = predicted.
  const container = el("confusion");
  const caption = el("confusion-caption");
  const max = Math.max(...matrix.flat());
  const labels = ["Unpopular", "Popular"];
  const describe = {
    "0-0": (n) => `${n} unpopular books correctly identified.`,
    "0-1": (n) => `${n} unpopular books mistaken for popular (false alarms).`,
    "1-0": (n) => `${n} popular books the model missed.`,
    "1-1": (n) => `${n} popular books correctly spotted.`,
  };

  const axis = (text) => {
    const node = document.createElement("div");
    node.className = "confusion__axis";
    node.textContent = text;
    return node;
  };

  const nodes = [axis(""), axis("Predicted unpopular"), axis("Predicted popular")];
  matrix.forEach((row, actual) => {
    nodes.push(axis(`Actually ${labels[actual].toLowerCase()}`));
    row.forEach((count, predicted) => {
      const correct = actual === predicted;
      const strength = 0.18 + 0.62 * (count / max);
      const cell = document.createElement("div");
      cell.className = "confusion__cell";
      cell.tabIndex = 0;
      cell.style.background = correct
        ? `color-mix(in srgb, var(--primary) ${Math.round(strength * 100)}%, var(--surface))`
        : `color-mix(in srgb, var(--negative) ${Math.round(strength * 70)}%, var(--surface))`;
      cell.innerHTML = `<strong>${count}</strong><span>${correct ? "correct" : "mistake"}</span>`;
      const text = describe[`${actual}-${predicted}`](count);
      const show = () => { caption.textContent = text; };
      cell.addEventListener("mouseenter", show);
      cell.addEventListener("focus", show);
      nodes.push(cell);
    });
  });
  container.replaceChildren(...nodes);
}

export function initModel(insights) {
  const { metrics, model_comparison: comparison, top_features: features, model_name: modelName } = insights;

  el("model-lead").textContent =
    `${comparison.length} models were tuned with 5-fold cross-validation. The ${friendlyModelName(modelName)} ` +
    `won and was then tested on books it had never seen.`;

  renderMetricTiles(metrics);
  renderChart("model-chart", modelChart(comparison, metrics.baseline_cv_accuracy, modelName));
  if (metrics.confusion_matrix) renderConfusion(metrics.confusion_matrix);

  // Tree models only report unsigned importances, so the direction toggle is hidden.
  const signed = features.some((f) => f.direction === "Popular");
  const toggle = document.querySelector(".segmented");
  toggle.hidden = !signed;
  const show = (direction) => renderChart("features-chart", featuresChart(features, direction));

  toggle.querySelectorAll(".segmented__btn").forEach((button) => {
    button.addEventListener("click", () => {
      toggle.querySelectorAll(".segmented__btn").forEach((b) => b.classList.toggle("is-active", b === button));
      show(button.dataset.direction);
    });
  });
  show(signed ? "Popular" : "importance");
}

// ---------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------

const STEPS = [
  {
    title: "Load",
    summary: "Read the catalog, every column as text.",
    details: [
      "<code>load_raw_data()</code> reads the CSV with <code>dtype=str</code>, so nothing is silently mis-parsed.",
      "Types are then corrected on purpose, one column at a time.",
    ],
  },
  {
    title: "Fix data types",
    summary: "Turn messy strings into real values.",
    details: [
      "Prices like <code>$12.99</code>, <code>USD 12.99</code> or <code>N/A</code> become floats.",
      "Helpfulness <code>7/9</code> is split into helpful and total votes.",
      "<code>['Fiction']</code> becomes the main category; author lists become author counts.",
      "Labels like <code> popular</code> are normalised; duplicates and unlabelled rows are dropped.",
    ],
  },
  {
    title: "Engineer features",
    summary: "Derive signals the model can use.",
    details: [
      "Helpfulness ratio (left empty when nobody voted).",
      "Log-scaled vote counts and prices to tame long tails.",
      "Word counts for review, summary, description and title.",
    ],
  },
  {
    title: "Vectorise & scale",
    summary: "Convert text and numbers into one matrix.",
    details: [
      "A separate TF-IDF vocabulary for each text column (words and two-word phrases).",
      "Median imputation plus missing-value flags, then standard scaling.",
      "One-hot categories, with rare ones grouped together.",
    ],
  },
  {
    title: "Tune",
    summary: "Search models and settings with cross-validation.",
    details: [
      "Grid search over logistic regression, linear SVM and random forest.",
      "Also tunes TF-IDF n-grams, vocabulary size and whether title text helps.",
      "5-fold stratified CV on training data only, so there is no leakage.",
    ],
  },
  {
    title: "Evaluate & serve",
    summary: "Test on unseen books, then power this page.",
    details: [
      "20% of books were held back for a final, honest test.",
      "The whole pipeline is saved as one file and loaded by this web app.",
    ],
  },
];

export function renderSteps() {
  const list = el("steps");
  list.replaceChildren(...STEPS.map((step, index) => {
    const item = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    button.className = "step";
    button.setAttribute("aria-expanded", index === 0 ? "true" : "false");
    button.innerHTML = `
      <span class="step__num">${index + 1}</span>
      <div class="step__title">${step.title}</div>
      <div class="step__summary">${step.summary}</div>
      <div class="step__detail"><div><ul>${step.details.map((d) => `<li>${d}</li>`).join("")}</ul></div></div>`;
    button.addEventListener("click", () => {
      const open = button.getAttribute("aria-expanded") === "true";
      button.setAttribute("aria-expanded", String(!open));
    });
    item.append(button);
    return item;
  }));
}
