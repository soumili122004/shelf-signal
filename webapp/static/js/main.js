// Entry point: loads data from the API and initialises every section.

import { getCategories, getInsights } from "./api.js";
import { refreshCharts } from "./charts.js";
import { initExplore, initModel, renderHeroStats, renderSteps } from "./dashboard.js";
import { initPredictor } from "./predictor.js";
import { initThemeToggle } from "./theme.js";

/** Fade sections in gently as they scroll into view. */
function initReveal() {
  const observer = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (entry.isIntersecting) {
        entry.target.classList.add("is-visible");
        observer.unobserve(entry.target);
      }
    }
  }, { threshold: 0.12 });
  document.querySelectorAll(".reveal").forEach((node) => observer.observe(node));
}

/** Highlight the nav link of the section currently on screen. */
function initActiveNav() {
  const links = new Map([...document.querySelectorAll(".nav__link")].map((a) => [a.hash.slice(1), a]));
  const observer = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (entry.isIntersecting) {
        links.forEach((link, id) => link.classList.toggle("is-active", id === entry.target.id));
      }
    }
  }, { rootMargin: "-45% 0px -50% 0px" });
  links.forEach((_, id) => observer.observe(document.getElementById(id)));
}

async function main() {
  initThemeToggle(refreshCharts);
  initReveal();
  initActiveNav();
  renderSteps();

  try {
    const [insights, categories] = await Promise.all([getInsights(), getCategories()]);
    initPredictor(categories);
    renderHeroStats(insights);
    initExplore(insights);
    initModel(insights);
  } catch (error) {
    console.error(error);
    document.getElementById("form-error").textContent =
      "Could not reach the model. Is the server running?";
  }
}

main();
