"""
Flask application: serves the single-page UI and a small JSON API.

Routes
    GET  /                  the web page
    GET  /api/insights      dataset + model dashboard data
    GET  /api/categories    category names for the form dropdown
    GET  /api/random-book   a random unlabelled book from new_books.csv (form-ready)
    POST /api/predict       score a book described by form fields

Run:
    python -m webapp.app            # http://127.0.0.1:5050
"""

import argparse
import warnings

from flask import Flask, jsonify, render_template, request

from src import config
from src.data_cleaning import load_raw_data
from webapp.insights import build_insights
from webapp.predictor import InvalidBookError, PopularityPredictor, raw_row_to_form

# Spurious Apple Accelerate matmul warnings (see main.py).
warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)


def create_app() -> Flask:
    """Application factory: loads the model and dashboard data once at start-up."""
    app = Flask(__name__)

    predictor = PopularityPredictor.load()
    insights = build_insights()
    insights["model_name"] = predictor.model_name
    categories = sorted(c["name"] for c in insights["categories"] if c["name"] != "Unknown")
    new_books = load_raw_data(config.NEW_BOOKS_PATH) if config.NEW_BOOKS_PATH.exists() else None

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/insights")
    def api_insights():
        return jsonify(insights)

    @app.get("/api/categories")
    def api_categories():
        return jsonify(categories)

    @app.get("/api/random-book")
    def api_random_book():
        if new_books is None or new_books.empty:
            return jsonify({"error": "No new_books.csv available."}), 404
        return jsonify(raw_row_to_form(new_books.sample(1).iloc[0]))

    @app.post("/api/predict")
    def api_predict():
        form = request.get_json(silent=True)
        if not isinstance(form, dict):
            return jsonify({"error": "Send the book as a JSON object."}), 400
        try:
            return jsonify(predictor.predict(form))
        except InvalidBookError as exc:
            return jsonify({"error": str(exc)}), 400

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the book-popularity web app.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5050)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()
    create_app().run(host=args.host, port=args.port, debug=args.debug)
