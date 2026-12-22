from pathlib import Path

import joblib
from flask import Flask, render_template, request

from preprocess import clean_text  # noqa: F401  (needed to load the model)

BASE = Path(__file__).parent
MODEL_PATH = BASE / "model.joblib"
if not MODEL_PATH.exists():
    raise SystemExit("model.joblib not found. Run `python train.py` first.")

model = joblib.load(MODEL_PATH)
app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def index():
    text, result = "", None
    if request.method == "POST":
        text = request.form.get("text", "").strip()[:2000]
        if text:
            probs = model.predict_proba([text])[0]
            scores = sorted(zip(model.classes_, probs), key=lambda x: -x[1])
            result = {"label": scores[0][0], "scores": scores}
    return render_template("index.html", text=text, result=result)


if __name__ == "__main__":
    app.run()
