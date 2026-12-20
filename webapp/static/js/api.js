// Thin wrappers around the Flask JSON API.

async function request(url, options = {}) {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(body.error || `Request failed (${response.status})`);
  }
  return body;
}

export const getInsights = () => request("/api/insights");
export const getCategories = () => request("/api/categories");
export const getRandomBook = () => request("/api/random-book");
export const predictBook = (book) =>
  request("/api/predict", { method: "POST", body: JSON.stringify(book) });
