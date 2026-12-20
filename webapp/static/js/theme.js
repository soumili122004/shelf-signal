// Light / dark theme handling and access to the CSS colour tokens.

const css = () => getComputedStyle(document.documentElement);

/** Current palette, read from the CSS custom properties so JS and CSS never drift apart. */
export function palette() {
  const style = css();
  const token = (name) => style.getPropertyValue(`--${name}`).trim();
  return {
    text: token("text"),
    muted: token("text-muted"),
    border: token("border"),
    surface: token("surface"),
    surface2: token("surface-2"),
    primary: token("primary"),
    primarySoft: token("primary-soft"),
    secondary: token("secondary"),
    secondarySoft: token("secondary-soft"),
    accent: token("accent"),
    negative: token("negative"),
    negativeSoft: token("negative-soft"),
  };
}

/** "#5b8a68" + 0.4 -> "rgba(91, 138, 104, 0.4)" */
export function withAlpha(hex, alpha) {
  const value = hex.replace("#", "");
  const [r, g, b] = [0, 2, 4].map((i) => parseInt(value.slice(i, i + 2), 16));
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

/** Wire the toggle button; `onChange` runs after the theme switches (e.g. to redraw charts). */
export function initThemeToggle(onChange) {
  const button = document.getElementById("theme-toggle");
  button.addEventListener("click", () => {
    const root = document.documentElement;
    const next = root.dataset.theme === "dark" ? "light" : "dark";
    root.dataset.theme = next;
    localStorage.setItem("theme", next);
    onChange?.();
  });
}
