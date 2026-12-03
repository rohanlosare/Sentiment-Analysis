import os
import pickle
import numpy as np
from flask import Flask, render_template_string, request

app = Flask(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VECTORIZER_PATH = os.path.join(BASE_DIR, "vectorizer.pkl")
MODEL_PATH = os.path.join(BASE_DIR, "sentiment.pkl")

with open(VECTORIZER_PATH, "rb") as vec_file:
    vectorizer = pickle.load(vec_file)

with open(MODEL_PATH, "rb") as model_file:
    model = pickle.load(model_file)

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Review Sentiment Analyzer</title>
  <style>
    :root {
      --bg: #0f172a;
      --card: #1e293b;
      --card-border: #334155;
      --text: #f8fafc;
      --muted: #94a3b8;
      --accent: #6366f1;
      --accent-hover: #4f46e5;
      --pos: #10b981;
      --pos-bg: rgba(16, 185, 129, 0.14);
      --neg: #f43f5e;
      --neg-bg: rgba(244, 63, 94, 0.14);
    }

    * {
      box-sizing: border-box;
      margin: 0;
      padding: 0;
    }

    body {
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: radial-gradient(circle at top, #1e1b4b 0%, var(--bg) 55%);
      color: var(--text);
      min-height: 100vh;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px;
    }

    .container {
      width: 100%;
      max-width: 680px;
      background: var(--card);
      border: 1px solid var(--card-border);
      border-radius: 20px;
      padding: 32px;
      box-shadow: 0 24px 60px rgba(0, 0, 0, 0.45);
    }

    .header {
      margin-bottom: 24px;
    }

    .badge {
      display: inline-block;
      font-size: 12px;
      font-weight: 600;
      letter-spacing: 0.05em;
      text-transform: uppercase;
      color: #a5b4fc;
      background: rgba(99, 102, 241, 0.15);
      border: 1px solid rgba(99, 102, 241, 0.35);
      padding: 4px 10px;
      border-radius: 999px;
      margin-bottom: 10px;
    }

    h1 {
      font-size: 28px;
      font-weight: 700;
      margin-bottom: 6px;
    }

    .subtitle {
      color: var(--muted);
      font-size: 14px;
    }

    label {
      display: block;
      font-size: 14px;
      font-weight: 600;
      margin-bottom: 8px;
      color: #e2e8f0;
    }

    textarea {
      width: 100%;
      min-height: 140px;
      padding: 14px 16px;
      border-radius: 14px;
      border: 1px solid var(--card-border);
      background: #0f172a;
      color: var(--text);
      font-size: 15px;
      line-height: 1.5;
      resize: vertical;
      transition: border-color 0.2s, box-shadow 0.2s;
    }

    textarea:focus {
      outline: none;
      border-color: var(--accent);
      box-shadow: 0 0 0 3px rgba(99, 102, 241, 0.25);
    }

    .actions {
      display: flex;
      gap: 12px;
      margin-top: 16px;
      flex-wrap: wrap;
    }

    button {
      background: var(--accent);
      color: #fff;
      border: none;
      border-radius: 12px;
      padding: 12px 22px;
      font-size: 15px;
      font-weight: 600;
      cursor: pointer;
      transition: background 0.2s, transform 0.1s;
    }

    button:hover {
      background: var(--accent-hover);
    }

    button:active {
      transform: scale(0.99);
    }

    .btn-secondary {
      background: transparent;
      border: 1px solid var(--card-border);
      color: var(--muted);
    }

    .btn-secondary:hover {
      background: rgba(255, 255, 255, 0.05);
      color: var(--text);
    }

    .result-card {
      margin-top: 26px;
      padding: 22px;
      border-radius: 16px;
      border: 1px solid var(--card-border);
      background: #0f172a;
    }

    .result-top {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 12px;
      margin-bottom: 16px;
      flex-wrap: wrap;
    }

    .sentiment-pill {
      display: inline-flex;
      align-items: center;
      gap: 8px;
      padding: 6px 14px;
      border-radius: 999px;
      font-weight: 700;
      font-size: 15px;
      text-transform: capitalize;
    }

    .sentiment-positive {
      color: var(--pos);
      background: var(--pos-bg);
      border: 1px solid rgba(16, 185, 129, 0.35);
    }

    .sentiment-negative {
      color: var(--neg);
      background: var(--neg-bg);
      border: 1px solid rgba(244, 63, 94, 0.35);
    }

    .sentiment-neutral {
      color: #fbbf24;
      background: rgba(251, 191, 36, 0.14);
      border: 1px solid rgba(251, 191, 36, 0.35);
    }

    .score-box {
      text-align: right;
    }

    .score-label {
      font-size: 12px;
      color: var(--muted);
      display: block;
    }

    .score-value {
      font-size: 22px;
      font-weight: 700;
    }

    .meter-group {
      margin-top: 12px;
    }

    .meter-header {
      display: flex;
      justify-content: space-between;
      font-size: 13px;
      color: var(--muted);
      margin-bottom: 6px;
      text-transform: capitalize;
    }

    .meter-track {
      width: 100%;
      height: 10px;
      background: #1e293b;
      border-radius: 999px;
      overflow: hidden;
    }

    .meter-fill {
      height: 100%;
      border-radius: 999px;
      transition: width 0.4s ease;
    }

    .fill-positive {
      background: var(--pos);
    }

    .fill-negative {
      background: var(--neg);
    }

    .review-quote {
      margin-top: 16px;
      padding-top: 14px;
      border-top: 1px solid var(--card-border);
      font-size: 13px;
      color: var(--muted);
      word-break: break-word;
    }

    .error-msg {
      margin-top: 16px;
      padding: 12px 16px;
      border-radius: 12px;
      background: var(--neg-bg);
      border: 1px solid rgba(244, 63, 94, 0.35);
      color: #fda4af;
      font-size: 14px;
    }
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <span class="badge">TF-IDF + MultinomialNB</span>
      <h1>Review Sentiment Analyzer</h1>
      <p class="subtitle">Enter a review below to predict its sentiment and confidence score.</p>
    </div>

    <form method="POST" action="/">
      <label for="review">Your Review</label>
      <textarea
        id="review"
        name="review"
        placeholder="e.g., The storyline was gripping and the acting was top-notch..."
        required
      >{{ review or "" }}</textarea>

      <div class="actions">
        <button type="submit">Analyze Sentiment</button>
        <button type="button" class="btn-secondary" onclick="clearForm()">Clear</button>
      </div>
    </form>

    {% if error %}
      <div class="error-msg">{{ error }}</div>
    {% endif %}

    {% if prediction %}
      {% set label_lower = prediction.label|lower %}
      {% set pill_class = "sentiment-positive" if "pos" in label_lower else ("sentiment-negative" if "neg" in label_lower else "sentiment-neutral") %}
      <div class="result-card">
        <div class="result-top">
          <span class="sentiment-pill {{ pill_class }}">
            {{ prediction.label }}
          </span>
          <div class="score-box">
            <span class="score-label">Confidence Score</span>
            <span class="score-value">{{ "%.2f%%"|format(prediction.confidence * 100) }}</span>
          </div>
        </div>

        {% for item in prediction.class_scores %}
          {% set cls_lower = item.label|lower %}
          {% set fill_class = "fill-positive" if "pos" in cls_lower else "fill-negative" %}
          <div class="meter-group">
            <div class="meter-header">
              <span>{{ item.label }}</span>
              <span>{{ "%.4f"|format(item.score) }} ({{ "%.1f%%"|format(item.score * 100) }})</span>
            </div>
            <div class="meter-track">
              <div class="meter-fill {{ fill_class }}" style="width: {{ "%.1f%%"|format(item.score * 100) }};"></div>
            </div>
          </div>
        {% endfor %}

        <div class="review-quote">
          <strong>Analyzed Review:</strong> "{{ review }}"
        </div>
      </div>
    {% endif %}
  </div>

  <script>
    function clearForm() {
      document.getElementById("review").value = "";
      const card = document.querySelector(".result-card");
      const err = document.querySelector(".error-msg");
      if (card) card.remove();
      if (err) err.remove();
    }
  </script>
</body>
</html>
"""


def predict_review(text: str):
    features = vectorizer.transform([text])
    pred_label = str(model.predict(features)[0])

    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features)[0]
        classes = [str(c) for c in model.classes_]
        class_scores = [
            {"label": cls, "score": float(prob)}
            for cls, prob in zip(classes, probs)
        ]
        confidence = float(np.max(probs))
    else:
        decision = model.decision_function(features)[0]
        prob_pos = float(1 / (1 + np.exp(-decision)))
        class_scores = [
            {"label": "negative", "score": 1.0 - prob_pos},
            {"label": "positive", "score": prob_pos},
        ]
        confidence = max(prob_pos, 1.0 - prob_pos)

    return {
        "label": pred_label,
        "confidence": confidence,
        "class_scores": class_scores,
    }


@app.route("/", methods=["GET", "POST"])
def index():
    review = ""
    prediction = None
    error = None

    if request.method == "POST":
        review = request.form.get("review", "").strip()
        if not review:
            error = "Please enter a review before clicking Analyze Sentiment."
        else:
            prediction = predict_review(review)

    return render_template_string(
        HTML_TEMPLATE,
        review=review,
        prediction=prediction,
        error=error,
    )


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
