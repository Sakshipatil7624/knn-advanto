"""
Flask app that serves knn.pkl (a scikit-learn KNeighborsClassifier trained on
two features: cgpa and iq).

Run locally:   python app.py
Run on Render: gunicorn app:app
"""

import math
import os
import pickle

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template_string, request

# --------------------------------------------------------------------------
# Settings you may want to edit
# --------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "knn.pkl")

APP_TITLE = "Placement Predictor"
FEATURES = ["cgpa", "iq"]                      # must match the model's training columns
LABELS = {0: "Not placed", 1: "Placed"}        # what each predicted class means
VERDICTS = {0: "Unlikely to be placed", 1: "Likely to be placed"}
POSITIVE_CLASS = 1                             # class drawn in teal on the chart

CGPA_RANGE = (2.0, 10.0)                       # allowed input range
IQ_RANGE = (20, 250)
GRID_SIZE = 40                                 # resolution of the shaded decision map

# --------------------------------------------------------------------------
# Load the model once, when the server starts
# --------------------------------------------------------------------------
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

if list(getattr(model, "feature_names_in_", FEATURES)) != FEATURES:
    raise RuntimeError(
        f"Model expects features {list(model.feature_names_in_)}, "
        f"but app.py is set up for {FEATURES}. Update FEATURES in app.py."
    )

# The training points stored inside the KNN model, used to draw the chart.
train_X = np.asarray(model._fit_X, dtype=float)
train_y = model.classes_[np.asarray(model._y)]
TRAIN_MIN = train_X.min(axis=0)
TRAIN_MAX = train_X.max(axis=0)
K = int(model.n_neighbors)


def build_decision_grid():
    """Ask the model for its prediction across the whole chart area."""
    (x0, x1), (y0, y1) = CGPA_RANGE, IQ_RANGE
    xs = x0 + (np.arange(GRID_SIZE) + 0.5) * (x1 - x0) / GRID_SIZE
    ys = y0 + (np.arange(GRID_SIZE) + 0.5) * (y1 - y0) / GRID_SIZE
    gx, gy = np.meshgrid(xs, ys)  # row 0 = lowest IQ
    frame = pd.DataFrame({FEATURES[0]: gx.ravel(), FEATURES[1]: gy.ravel()})
    return model.predict(frame).tolist()


CHART_DATA = {
    "points": [
        {"x": round(float(x), 2), "y": round(float(y), 2), "c": int(c)}
        for (x, y), c in zip(train_X, train_y)
    ],
    "grid": {"nx": GRID_SIZE, "ny": GRID_SIZE, "cells": build_decision_grid()},
    "domain": {"x": list(CGPA_RANGE), "y": list(IQ_RANGE)},
    "labels": {str(k): v for k, v in LABELS.items()},
    "positive": POSITIVE_CLASS,
    "k": K,
}

app = Flask(__name__)


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.get("/")
def home():
    return render_template_string(
        PAGE,
        title=APP_TITLE,
        chart=CHART_DATA,
        labels=LABELS,
        k=K,
        n_train=len(train_X),
        cgpa_min=CGPA_RANGE[0],
        cgpa_max=CGPA_RANGE[1],
        iq_min=IQ_RANGE[0],
        iq_max=IQ_RANGE[1],
        cgpa_lo=round(float(TRAIN_MIN[0]), 1),
        cgpa_hi=round(float(TRAIN_MAX[0]), 1),
        iq_lo=int(TRAIN_MIN[1]),
        iq_hi=int(TRAIN_MAX[1]),
    )


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True) or request.form
    try:
        cgpa = float(payload.get("cgpa", ""))
        iq = float(payload.get("iq", ""))
    except (TypeError, ValueError):
        return jsonify(error="Enter a number for both CGPA and IQ."), 400

    if not (math.isfinite(cgpa) and math.isfinite(iq)):
        return jsonify(error="Enter a number for both CGPA and IQ."), 400
    if not CGPA_RANGE[0] <= cgpa <= CGPA_RANGE[1]:
        return jsonify(error=f"CGPA must be between {CGPA_RANGE[0]:g} and {CGPA_RANGE[1]:g}."), 400
    if not IQ_RANGE[0] <= iq <= IQ_RANGE[1]:
        return jsonify(error=f"IQ must be between {IQ_RANGE[0]} and {IQ_RANGE[1]}."), 400

    # Same column names the model was trained with, so scikit-learn stays quiet.
    row = pd.DataFrame([[cgpa, iq]], columns=FEATURES)
    prediction = int(model.predict(row)[0])
    distances, indices = model.kneighbors(row)

    neighbours = [
        {
            "cgpa": round(float(train_X[i][0]), 2),
            "iq": round(float(train_X[i][1]), 2),
            "label": int(train_y[i]),
            "distance": round(float(d), 2),
        }
        for d, i in zip(distances[0], indices[0])
    ]

    warnings = []
    if not TRAIN_MIN[0] <= cgpa <= TRAIN_MAX[0]:
        warnings.append(
            f"A CGPA of {cgpa:g} is outside the {TRAIN_MIN[0]:g} to {TRAIN_MAX[0]:g} "
            "range the model learned from, so treat this result with caution."
        )
    if not TRAIN_MIN[1] <= iq <= TRAIN_MAX[1]:
        warnings.append(
            f"An IQ of {iq:g} is outside the {TRAIN_MIN[1]:g} to {TRAIN_MAX[1]:g} "
            "range the model learned from, so treat this result with caution."
        )

    return jsonify(
        prediction=prediction,
        label=LABELS.get(prediction, str(prediction)),
        verdict=VERDICTS.get(prediction, LABELS.get(prediction, str(prediction))),
        votes=sum(n["label"] == prediction for n in neighbours),
        k=K,
        neighbours=neighbours,
        warnings=warnings,
    )


@app.get("/health")
def health():
    return jsonify(status="ok")


# --------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------
PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ title }}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Bricolage+Grotesque:opsz,wght@12..96,500..800&family=DM+Sans:wght@400;500;700&display=swap" rel="stylesheet">
<style>
  :root {
    --paper: #ECF1EE;
    --card: #FBFCFB;
    --ink: #17262B;
    --muted: #55696D;
    --line: #CBD8D2;
    --yes: #0E8C86;
    --yes-soft: #D3EDEA;
    --no: #CC4167;
    --no-soft: #F6DAE3;
    --display: "Bricolage Grotesque", "DM Sans", system-ui, sans-serif;
    --body: "DM Sans", system-ui, -apple-system, "Segoe UI", sans-serif;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--paper);
    color: var(--ink);
    font-family: var(--body);
    line-height: 1.55;
  }
  :focus-visible { outline: 3px solid #1B6EF3; outline-offset: 3px; }
  .wrap { max-width: 1180px; margin: 0 auto; padding: clamp(20px, 4vw, 48px); }

  header h1 {
    font-family: var(--display);
    font-weight: 700;
    font-size: clamp(2.1rem, 5vw, 3.4rem);
    line-height: 1.04;
    letter-spacing: -0.025em;
    margin: 0 0 12px;
  }
  header p { margin: 0; max-width: 58ch; color: var(--muted); font-size: 1.05rem; }

  .layout {
    display: grid;
    grid-template-columns: minmax(300px, 380px) 1fr;
    gap: 24px;
    margin-top: 32px;
    align-items: start;
  }
  @media (max-width: 920px) { .layout { grid-template-columns: 1fr; } }

  .panel {
    background: var(--card);
    border: 1px solid var(--line);
    border-radius: 18px;
    padding: 24px;
  }
  .panel h2 {
    font-family: var(--display);
    font-size: 1.3rem;
    font-weight: 700;
    letter-spacing: -0.01em;
    margin: 0 0 4px;
  }
  .caption { margin: 0 0 16px; color: var(--muted); font-size: 0.95rem; max-width: 70ch; }

  /* ---- form ---- */
  .field { margin-bottom: 22px; }
  .field-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; }
  .field-head label { font-weight: 700; font-size: 1.02rem; }
  input[type=number] {
    width: 104px;
    padding: 8px 10px;
    border: 1px solid var(--line);
    border-radius: 10px;
    background: #fff;
    color: var(--ink);
    font: 700 1.15rem var(--body);
    text-align: right;
  }
  input[type=range] {
    -webkit-appearance: none; appearance: none;
    width: 100%; height: 6px; margin: 16px 0 8px;
    border-radius: 999px; background: var(--line);
  }
  input[type=range]::-webkit-slider-thumb {
    -webkit-appearance: none; appearance: none;
    width: 22px; height: 22px; border-radius: 50%;
    background: var(--ink); border: 3px solid var(--card);
    box-shadow: 0 0 0 1px var(--ink); cursor: pointer;
  }
  input[type=range]::-moz-range-thumb {
    width: 16px; height: 16px; border-radius: 50%;
    background: var(--ink); border: 3px solid var(--card);
    box-shadow: 0 0 0 1px var(--ink); cursor: pointer;
  }
  .hint { margin: 0; font-size: 0.86rem; color: var(--muted); }
  .btn {
    width: 100%;
    padding: 14px 18px;
    border: 0;
    border-radius: 10px;
    background: var(--ink);
    color: #fff;
    font: 700 1rem var(--body);
    cursor: pointer;
    transition: background 0.15s;
  }
  .btn:hover { background: var(--yes); }

  /* ---- result ---- */
  #result { margin-top: 22px; }
  .verdict { border-radius: 12px; padding: 16px 18px; }
  .verdict.yes { background: var(--yes-soft); }
  .verdict.no { background: var(--no-soft); }
  .verdict h3 {
    font-family: var(--display);
    font-size: 1.55rem;
    line-height: 1.15;
    letter-spacing: -0.015em;
    margin: 0 0 4px;
  }
  .verdict p { margin: 0; }
  .votes { display: flex; gap: 6px; margin: 16px 0 0; }
  .votes span { flex: 1; height: 10px; border-radius: 999px; }
  table { width: 100%; border-collapse: collapse; margin-top: 14px; font-size: 0.92rem; font-variant-numeric: tabular-nums; }
  caption { text-align: left; font-weight: 700; padding-bottom: 6px; }
  th { text-align: left; font-weight: 500; color: var(--muted); padding: 6px 4px; border-bottom: 1px solid var(--line); }
  td { padding: 7px 4px; border-bottom: 1px solid var(--line); }
  .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 7px; }
  .dot.yes { background: var(--yes); }
  .dot.no { background: var(--no); }
  .note { margin: 12px 0 0; padding: 10px 12px; border-radius: 10px; background: #FFF4D6; font-size: 0.9rem; }
  .error { margin: 0; padding: 12px 14px; border-radius: 10px; background: var(--no-soft); font-weight: 500; }

  /* ---- chart ---- */
  svg { display: block; width: 100%; height: auto; }
  svg text { font-family: var(--body); fill: var(--muted); font-size: 13px; }
  .legend { display: flex; flex-wrap: wrap; gap: 8px 22px; margin: 14px 0 0; padding: 0; list-style: none; font-size: 0.92rem; }
  .legend li { display: flex; align-items: center; gap: 8px; }
  .swatch { width: 12px; height: 12px; border-radius: 50%; display: inline-block; }
  .swatch.ring { background: var(--ink); box-shadow: 0 0 0 3px rgba(23, 38, 43, 0.18); }
  .swatch.tint-yes { border-radius: 3px; background: var(--yes-soft); border: 1px solid var(--yes); }
  .swatch.tint-no { border-radius: 3px; background: var(--no-soft); border: 1px solid var(--no); }

  footer { margin-top: 28px; color: var(--muted); font-size: 0.88rem; max-width: 80ch; }

  @media (prefers-reduced-motion: reduce) { .btn { transition: none; } }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>{{ title }}</h1>
    <p>Enter a student's CGPA and IQ. The model compares them with {{ n_train }} students it has already seen and predicts the outcome from the {{ k }} most similar ones.</p>
  </header>

  <main class="layout">
    <section class="panel" aria-labelledby="form-title">
      <h2 id="form-title">Student details</h2>
      <p class="caption">The result updates as you type or drag a slider.</p>

      <form id="form" novalidate>
        <div class="field">
          <div class="field-head">
            <label for="cgpa">CGPA</label>
            <input id="cgpa" name="cgpa" type="number" inputmode="decimal"
                   min="{{ cgpa_min }}" max="{{ cgpa_max }}" step="0.1" value="6.0" required>
          </div>
          <input id="cgpa-range" type="range" min="{{ cgpa_min }}" max="{{ cgpa_max }}" step="0.1" value="6.0" aria-label="CGPA slider">
          <p class="hint">Out of {{ cgpa_max|int }}. Students in the training data scored {{ cgpa_lo }} to {{ cgpa_hi }}.</p>
        </div>

        <div class="field">
          <div class="field-head">
            <label for="iq">IQ</label>
            <input id="iq" name="iq" type="number" inputmode="numeric"
                   min="{{ iq_min }}" max="{{ iq_max }}" step="1" value="125" required>
          </div>
          <input id="iq-range" type="range" min="{{ iq_min }}" max="{{ iq_max }}" step="1" value="125" aria-label="IQ slider">
          <p class="hint">Students in the training data had an IQ of {{ iq_lo }} to {{ iq_hi }}.</p>
        </div>

        <button class="btn" type="submit">Predict placement</button>
      </form>

      <div id="result" aria-live="polite"></div>
    </section>

    <section class="panel" aria-labelledby="chart-title">
      <h2 id="chart-title">Where your student falls</h2>
      <p class="caption">Each dot is a past student. The shaded areas show what the model would predict for any CGPA and IQ. Rings mark the {{ k }} students closest to your input.</p>

      <svg id="chart" viewBox="0 0 720 520" role="img"
           aria-label="Scatter plot of CGPA against IQ for past students, with the entered student highlighted"></svg>

      <ul class="legend">
        <li><span class="swatch" style="background: var(--yes)"></span>{{ labels[1] }}</li>
        <li><span class="swatch" style="background: var(--no)"></span>{{ labels[0] }}</li>
        <li><span class="swatch ring"></span>Your student</li>
        <li><span class="swatch tint-yes"></span>Predicted {{ labels[1]|lower }}</li>
        <li><span class="swatch tint-no"></span>Predicted {{ labels[0]|lower }}</li>
      </ul>
    </section>
  </main>

  <footer>
    This is a K-Nearest Neighbours model (k = {{ k }}) trained on {{ n_train }} students. It estimates from past data and cannot guarantee any individual outcome.
  </footer>
</div>

<script>
(function () {
  const D = {{ chart|tojson }};
  const $ = (id) => document.getElementById(id);
  const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));

  // ---------- chart geometry ----------
  const W = 720, H = 520, M = { l: 64, r: 20, t: 20, b: 56 };
  const [x0, x1] = D.domain.x, [y0, y1] = D.domain.y;
  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
  const sx = (v) => M.l + (clamp(v, x0, x1) - x0) / (x1 - x0) * (W - M.l - M.r);
  const sy = (v) => H - M.b - (clamp(v, y0, y1) - y0) / (y1 - y0) * (H - M.t - M.b);
  const isPos = (c) => c === D.positive;
  const color = (c) => (isPos(c) ? "var(--yes)" : "var(--no)");

  function buildChart() {
    const g = D.grid;
    const cw = (W - M.l - M.r) / g.nx, ch = (H - M.t - M.b) / g.ny;
    let out = "";

    // shaded decision regions
    g.cells.forEach((c, i) => {
      const col = i % g.nx, row = Math.floor(i / g.nx);
      const x = M.l + col * cw, y = H - M.b - (row + 1) * ch;
      out += `<rect x="${x.toFixed(2)}" y="${y.toFixed(2)}" width="${(cw + 0.6).toFixed(2)}" height="${(ch + 0.6).toFixed(2)}" fill="${isPos(c) ? "var(--yes-soft)" : "var(--no-soft)"}"/>`;
    });

    // gridlines + tick labels
    for (let v = Math.ceil(x0); v <= x1; v += 1) {
      out += `<line x1="${sx(v)}" x2="${sx(v)}" y1="${M.t}" y2="${H - M.b}" stroke="#fff" stroke-opacity=".7"/>`;
      out += `<text x="${sx(v)}" y="${H - M.b + 22}" text-anchor="middle">${v}</text>`;
    }
    for (let v = 50; v <= y1; v += 50) {
      out += `<line x1="${M.l}" x2="${W - M.r}" y1="${sy(v)}" y2="${sy(v)}" stroke="#fff" stroke-opacity=".7"/>`;
      out += `<text x="${M.l - 10}" y="${sy(v) + 4}" text-anchor="end">${v}</text>`;
    }
    out += `<rect x="${M.l}" y="${M.t}" width="${W - M.l - M.r}" height="${H - M.t - M.b}" fill="none" stroke="var(--line)"/>`;
    out += `<text x="${(M.l + W - M.r) / 2}" y="${H - 12}" text-anchor="middle" style="font-weight:700">CGPA</text>`;
    out += `<text transform="translate(16 ${(M.t + H - M.b) / 2}) rotate(-90)" text-anchor="middle" style="font-weight:700">IQ</text>`;

    // training students
    D.points.forEach((p) => {
      out += `<circle cx="${sx(p.x)}" cy="${sy(p.y)}" r="4.8" fill="${color(p.c)}" stroke="#fff" stroke-width="1.2"><title>CGPA ${p.x}, IQ ${p.y}: ${esc(D.labels[p.c])}</title></circle>`;
    });

    out += `<g id="overlay"></g>`;
    $("chart").innerHTML = out;
  }

  function drawOverlay(cgpa, iq, res) {
    const cx = sx(cgpa), cy = sy(iq);
    let g = "";
    if (res) {
      res.neighbours.forEach((n) => {
        g += `<line x1="${cx}" y1="${cy}" x2="${sx(n.cgpa)}" y2="${sy(n.iq)}" stroke="var(--ink)" stroke-opacity=".45" stroke-width="1.3"/>`;
      });
      res.neighbours.forEach((n) => {
        g += `<circle cx="${sx(n.cgpa)}" cy="${sy(n.iq)}" r="8.5" fill="none" stroke="var(--ink)" stroke-width="2"/>`;
      });
    }
    g += `<circle cx="${cx}" cy="${cy}" r="14" fill="var(--ink)" fill-opacity=".14"/>`;
    g += `<circle cx="${cx}" cy="${cy}" r="6.5" fill="var(--ink)" stroke="#fff" stroke-width="2.5"/>`;
    $("overlay").innerHTML = g;
  }

  // ---------- result panel ----------
  function showError(msg) {
    $("result").innerHTML = `<p class="error">${esc(msg)}</p>`;
  }

  function renderResult(d) {
    const tone = isPos(d.prediction) ? "yes" : "no";
    const rows = d.neighbours.map((n) =>
      `<tr><td>${n.cgpa}</td><td>${n.iq}</td><td><span class="dot ${isPos(n.label) ? "yes" : "no"}"></span>${esc(D.labels[n.label])}</td><td>${n.distance}</td></tr>`
    ).join("");
    const segs = d.neighbours.map((n) => `<span style="background:${color(n.label)}"></span>`).join("");
    const warn = d.warnings.map((w) => `<p class="note">${esc(w)}</p>`).join("");

    $("result").innerHTML = `
      <div class="verdict ${tone}">
        <h3>${esc(d.verdict)}</h3>
        <p>${d.votes} of the ${d.k} most similar students were ${esc(d.label.toLowerCase())}.</p>
        <div class="votes" aria-hidden="true">${segs}</div>
      </div>
      ${warn}
      <table>
        <caption>The ${d.k} closest students</caption>
        <thead><tr><th>CGPA</th><th>IQ</th><th>Outcome</th><th>Distance</th></tr></thead>
        <tbody>${rows}</tbody>
      </table>`;
  }

  // ---------- talking to the server ----------
  let timer = null, seq = 0;

  async function predict() {
    const cgpa = parseFloat($("cgpa").value);
    const iq = parseFloat($("iq").value);
    if (!isFinite(cgpa) || !isFinite(iq)) {
      showError("Enter a number for both CGPA and IQ.");
      return;
    }
    const mine = ++seq;
    try {
      const r = await fetch("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ cgpa, iq }),
      });
      const data = await r.json();
      if (mine !== seq) return;           // a newer request is already on its way
      if (!r.ok) {
        showError(data.error || "Something went wrong. Try again.");
        drawOverlay(cgpa, iq, null);
        return;
      }
      renderResult(data);
      drawOverlay(cgpa, iq, data);
    } catch (e) {
      if (mine === seq) showError("Could not reach the server. Check your connection and try again.");
    }
  }

  function schedule() {
    clearTimeout(timer);
    timer = setTimeout(predict, 180);
  }

  function link(num, rng) {
    num.addEventListener("input", () => { if (num.value !== "") rng.value = num.value; schedule(); });
    rng.addEventListener("input", () => { num.value = rng.value; schedule(); });
  }
  link($("cgpa"), $("cgpa-range"));
  link($("iq"), $("iq-range"));

  $("form").addEventListener("submit", (e) => {
    e.preventDefault();
    clearTimeout(timer);
    predict();
  });

  buildChart();
  predict();
})();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)), debug=False)
