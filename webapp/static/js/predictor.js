// "Predict" section: form handling, example presets, live prediction and the
// explanation of what lifted or held back the score.

import { getRandomBook, predictBook } from "./api.js";
import { friendlyModelName } from "./charts.js";

const GAUGE_CIRCUMFERENCE = 2 * Math.PI * 52; // matches r="52" in the SVG

const PRESETS = {
  loved: {
    title: "The Golden Garden",
    category: "Fiction",
    price: 13.99,
    authors: "Emily Walker",
    helpful_votes: 9,
    total_votes: 10,
    review_summary: "A must read",
    review_text: "I absolutely loved this novel. Engaging from the first page to the last. The author writes with clarity and warmth. I have already bought copies for my friends.",
    description: "From the bestselling, award-winning author. A moving journey through the characters. Perfect for readers who enjoy the characters.",
  },
  mixed: {
    title: "The Little Kitchen",
    category: "Cooking",
    price: 22.5,
    authors: "Paul Baker",
    helpful_votes: 2,
    total_votes: 3,
    review_summary: "Decent read",
    review_text: "The book covers home cooking in some detail. Some chapters are stronger than others. A wonderful, inspiring read. Not worth the price.",
    description: "Packed with practical examples and illustrations.",
  },
  struggling: {
    title: "Practical Code Handbook",
    category: "Computers",
    price: 49.99,
    authors: "Mark Lee, Sarah King",
    helpful_votes: 0,
    total_votes: 1,
    review_summary: "Disappointing",
    review_text: "I was disappointed by this manual. The coverage of programming is shallow and outdated. Poorly edited, with many errors.",
    description: "",
  },
};

const el = (id) => document.getElementById(id);
let form;
let latestRequest = 0;

const debounce = (fn, wait) => {
  let timer;
  return (...args) => { clearTimeout(timer); timer = setTimeout(() => fn(...args), wait); };
};

function readForm() {
  return Object.fromEntries(new FormData(form).entries());
}

function fillForm(book) {
  for (const [name, value] of Object.entries(book)) {
    const field = form.elements.namedItem(name);
    if (field) field.value = value ?? "";
  }
  updateVotesBar();
}

/** Only predict once the user has described *something* about the book. */
function hasContent(book) {
  const text = ["title", "review_summary", "review_text", "description"].some((k) => book[k]?.trim());
  return text || Number(book.total_votes) > 0;
}

function updateVotesBar() {
  const helpful = Number(form.elements.helpful_votes.value) || 0;
  const total = Number(form.elements.total_votes.value) || 0;
  el("votes-bar-fill").style.width = total > 0 ? `${Math.min(100, (helpful / total) * 100)}%` : "0%";
}

function showEmpty() {
  el("result-empty").hidden = false;
  el("result-content").hidden = true;
  el("form-error").textContent = "";
}

function animateNumber(node, target) {
  const start = Number(node.textContent) || 0;
  const startTime = performance.now();
  const duration = 700;
  const step = (now) => {
    const t = Math.min(1, (now - startTime) / duration);
    const eased = 1 - (1 - t) ** 3;
    node.textContent = Math.round(start + (target - start) * eased);
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

function renderDrivers(listId, items, maxImpact) {
  const list = el(listId);
  list.replaceChildren();
  if (!items.length) {
    const empty = document.createElement("li");
    empty.className = "drivers__empty";
    empty.textContent = "Nothing notable.";
    list.append(empty);
    return;
  }
  for (const item of items) {
    const li = document.createElement("li");
    li.className = "driver";
    li.innerHTML = `
      <div class="driver__text">
        <span class="driver__source"></span>
        <span class="driver__label"></span>
        <span class="driver__detail"></span>
      </div>
      <div class="driver__bar"><span style="width:0"></span></div>`;
    // textContent (not innerHTML) for user-derived words keeps the page safe.
    li.querySelector(".driver__source").textContent = item.source;
    li.querySelector(".driver__label").textContent = item.label;
    li.querySelector(".driver__detail").textContent = item.detail ? `· ${item.detail}` : "";
    li.title = `Impact ${item.impact > 0 ? "+" : ""}${item.impact.toFixed(3)}`;
    list.append(li);
    const width = `${Math.max(6, (Math.abs(item.impact) / maxImpact) * 100)}%`;
    requestAnimationFrame(() => { li.querySelector(".driver__bar span").style.width = width; });
  }
}

function renderResult(result) {
  el("result-empty").hidden = true;
  el("result-content").hidden = false;

  const negative = !result.is_popular;
  // Clamp to 1–99: "higher than 100% of books" reads as a bug rather than a strong result.
  const percentile = Math.min(99, Math.max(1, Math.round(result.percentile)));

  el("gauge").classList.toggle("is-negative", negative);
  el("gauge-value").style.strokeDashoffset = GAUGE_CIRCUMFERENCE * (1 - percentile / 100);
  animateNumber(el("gauge-number"), percentile);

  const verdict = el("verdict");
  verdict.textContent = negative ? "Likely unpopular" : "Likely popular";
  verdict.classList.toggle("is-negative", negative);

  el("result-summary").textContent = `Scores higher than ${percentile}% of books in the catalog.`;
  const scoreText = result.score_type === "probability"
    ? `${Math.round(result.score * 100)}% probability of being popular`
    : `decision score ${result.score > 0 ? "+" : ""}${result.score.toFixed(2)}`;
  el("result-meta").textContent = `${friendlyModelName(result.model)} · ${scoreText}`;

  const { explanation } = result;
  const all = [...explanation.lifting, ...explanation.holding_back];
  const maxImpact = Math.max(...all.map((i) => Math.abs(i.impact)), 1e-6);
  renderDrivers("drivers-up", explanation.lifting, maxImpact);
  renderDrivers("drivers-down", explanation.holding_back, maxImpact);
}

async function predict() {
  const book = readForm();
  if (!hasContent(book)) return showEmpty();

  const requestId = ++latestRequest;
  el("result").classList.add("is-loading");
  try {
    const result = await predictBook(book);
    if (requestId !== latestRequest) return; // a newer request has started; ignore this one
    el("form-error").textContent = "";
    renderResult(result);
  } catch (error) {
    if (requestId === latestRequest) el("form-error").textContent = error.message;
  } finally {
    if (requestId === latestRequest) el("result").classList.remove("is-loading");
  }
}

function setActivePreset(button) {
  document.querySelectorAll("[data-preset]").forEach((b) => b.classList.toggle("is-active", b === button));
}

export function initPredictor(categories) {
  form = el("book-form");

  const select = el("category-select");
  for (const name of categories) select.add(new Option(name, name));

  const livePredict = debounce(predict, 450);
  form.addEventListener("input", () => { updateVotesBar(); setActivePreset(null); livePredict(); });
  form.addEventListener("submit", (event) => { event.preventDefault(); predict(); });
  form.addEventListener("reset", () => {
    setActivePreset(null);
    setTimeout(() => { updateVotesBar(); showEmpty(); }); // let the browser clear fields first
  });

  document.querySelectorAll("[data-preset]").forEach((button) => {
    button.addEventListener("click", () => {
      fillForm(PRESETS[button.dataset.preset]);
      setActivePreset(button);
      predict();
    });
  });

  el("random-book").addEventListener("click", async () => {
    try {
      fillForm(await getRandomBook());
      setActivePreset(null);
      predict();
    } catch (error) {
      el("form-error").textContent = error.message;
    }
  });
}
