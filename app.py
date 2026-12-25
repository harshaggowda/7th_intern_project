"""Local Nutlin-3a research demo with held-out results and RNA-only inference."""

import argparse
import io
import os
import threading
import webbrowser
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from flask import Flask, jsonify, request, send_from_directory
from itsdangerous import BadSignature, URLSafeSerializer
from urllib.error import URLError

from nutlin_rag import generate_with_llm, generation_settings, retrieve
from nutlin_regression import regression_values

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=2 * 1024 * 1024, TRUSTED_HOSTS=["localhost", "127.0.0.1"])
CASES = pd.read_csv(DATA / "held_out_cases.csv").set_index("model_id", verify_integrity=True)
PREDICTION_CONTEXT = URLSafeSerializer(os.urandom(32), salt="nutlin-literature")
EVIDENCE_LIMIT = "These papers provide biological context. The RNA model does not establish a mutation or mechanism in this specific cell line."


@app.before_request
def reject_cross_origin_posts():
    origin = request.headers.get("Origin")
    if request.method == "POST" and origin and origin != request.host_url.rstrip("/"):
        return jsonify(error="Submit requests from the local app window."), 403


@lru_cache
def load_models():
    bundle = joblib.load(ROOT / "models/nutlin.joblib")
    if bundle["sklearn_version"] != sklearn.__version__ or bundle["xgboost_version"] != xgboost.__version__:
        raise RuntimeError("Install the model versions in requirements.txt to use RNA inference.")
    return bundle


def display_label(value):
    return "More resistant" if value == 1 else "More sensitive"


def evidence_for(label, question=""):
    default_query = {
        "More resistant": "Nutlin-3a resistance TP53 apoptosis",
        "More sensitive": "Nutlin-3a sensitivity MDM2 inhibition",
    }[label]
    return [
        {key: item[key] for key in ("id", "title", "reference", "summary", "url")}
        for item in retrieve(question or default_query)
    ]


def live_available():
    return generation_settings() is not None


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/api/cases")
def cases():
    return jsonify({
        "cases": CASES.reset_index()[["model_id", "cancer_type"]].to_dict("records"),
        "live_generation": live_available(),
    })


@app.get("/api/cases/<model_id>")
def case(model_id):
    if model_id not in CASES.index:
        return jsonify(error="Choose a cell-line ID from the list."), 404
    result = CASES.loc[model_id].drop(["ln_ic50", "actual", "absolute_error"]).to_dict()
    label = display_label(result["predicted"])
    return jsonify(model_id=model_id, label=label, evidence=evidence_for(label), **result)


@app.get("/api/cases/<model_id>/measurement")
def measurement(model_id):
    if model_id not in CASES.index:
        return jsonify(error="Cell line was not found."), 404
    row = CASES.loc[model_id]
    return jsonify(ln_ic50=row.ln_ic50, label=display_label(row.actual), absolute_error=row.absolute_error)


@app.post("/api/evidence")
def explanation():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify(error="Send a literature question and one prediction context."), 400
    model_id = body.get("model_id")
    token = body.get("prediction_context")
    question = body.get("question", "")
    mode = body.get("mode", "retrieve")
    if not isinstance(question, str) or len(question) > 250 or mode not in ("retrieve", "generate"):
        return jsonify(error="Use a question of up to 250 characters and a supported evidence mode."), 400
    question = question.strip()
    if isinstance(model_id, str) and not token:
        if model_id not in CASES.index:
            return jsonify(error="Cell line was not found."), 404
        row = CASES.loc[model_id]
        facts = {
            "cell_line": model_id, "cancer_type": row.cancer_type,
            "prediction": display_label(row.predicted),
            "resistance_score": row.resistance_score, "predicted_ln_ic50": row.predicted_ln_ic50,
        }
    elif isinstance(token, str) and not model_id:
        try:
            facts = PREDICTION_CONTEXT.loads(token)
        except BadSignature:
            return jsonify(error="Run the RNA prediction again to refresh its literature context."), 400
    else:
        return jsonify(error="Select a held-out case or run an RNA prediction first."), 400
    facts["drug"] = "Nutlin-3a (-)"
    evidence = evidence_for(facts["prediction"], question)
    result = {"evidence": evidence, "scope": EVIDENCE_LIMIT}
    if not evidence:
        return jsonify(**result, mode="no_match")
    if mode == "retrieve":
        return jsonify(**result, mode="retrieve")
    if not live_available():
        return jsonify(**result, mode="retrieve", notice="Connect a Gemini or OpenAI API key to generate an explanation. The matching papers are below.")
    try:
        answer = generate_with_llm(
            None, facts, evidence,
            question=question or "What published evidence helps interpret this prediction?",
        )
    except SystemExit as error:
        return jsonify(**result, mode="retrieve", notice=f"{error} The matching papers are below.")
    except (URLError, TimeoutError, ValueError, TypeError, KeyError, AttributeError, IndexError):
        return jsonify(**result, mode="retrieve", notice="The AI explanation is unavailable. The matching papers are below.")
    return jsonify(**result, mode="generate", explanation=answer)


@app.get("/api/benchmarks")
def benchmarks():
    classification = pd.read_csv(DATA / "classification_summary.csv")
    regression = pd.read_csv(DATA / "regression_summary.csv")
    confusion = pd.read_csv(DATA / "confusion_counts.csv").query('method == "Soft vote"').iloc[0].to_dict()
    return jsonify(
        classification=classification.to_dict("records"),
        regression=regression.to_dict("records"),
        confusion=confusion,
        regression_points=CASES[["ln_ic50", "predicted_ln_ic50"]].round(4).to_numpy().tolist(),
    )


@app.get("/example_expression.csv")
def example_expression():
    return send_from_directory(DATA, "example_expression.csv", as_attachment=True)


@app.get("/expression_template.csv")
def expression_template():
    return send_from_directory(DATA, "expression_template.csv", as_attachment=True)


def read_expression(upload, required):
    try:
        raw = upload.read().decode("utf-8-sig")
        rows = pd.read_csv(io.StringIO(raw), dtype=str, keep_default_na=False)
    except (UnicodeDecodeError, pd.errors.ParserError, pd.errors.EmptyDataError):
        raise ValueError("Upload a UTF-8 CSV with gene_id and expression columns.") from None
    if list(rows.columns) != ["gene_id", "expression"] or not isinstance(rows.index, pd.RangeIndex):
        raise ValueError("Use exactly two CSV columns, in this order: gene_id, expression.")
    ids = rows.gene_id.str.strip()
    if ids.eq("").any() or not ids.is_unique:
        raise ValueError("Every row must have a unique, nonempty gene ID.")
    values = pd.to_numeric(rows.expression, errors="coerce").set_axis(ids)
    missing = len(set(required).difference(values.index))
    if missing:
        raise ValueError(f"The upload is missing {missing} required gene IDs. Use the gene template.")
    selected = values.loc[required].to_numpy()
    if not np.isfinite(selected).all() or (np.abs(selected) > np.finfo(np.float32).max).any():
        raise ValueError("Every required gene needs a finite numeric expression value.")
    return values


@app.post("/api/predict")
def predict():
    profile = request.files.get("expression")
    if profile is None or not profile.filename:
        return jsonify(error="Choose an expression CSV file."), 400
    try:
        bundle = load_models()
    except (FileNotFoundError, RuntimeError):
        return jsonify(error="The saved models require the package versions listed in requirements.txt."), 503
    try:
        values = read_expression(profile, bundle["required_genes"])
    except ValueError as error:
        return jsonify(error=str(error)), 400
    classifier_scores = [
        item["estimator"].predict_proba(values.loc[item["genes"]].to_numpy(dtype=np.float32)[None, :])[0, 1]
        for item in bundle["classification"].values()
    ]
    score = float(np.mean(classifier_scores))
    component_values = {}
    for method, item in bundle["regression"].items():
        vector = values.loc[item["genes"]].to_numpy(dtype=np.float32)[None, :]
        component_values[method] = float(item["estimator"].predict(regression_values(method, vector))[0])
    numeric = sum(bundle["regression_weights"][name] * value for name, value in component_values.items())
    threshold = bundle["decision_threshold"]
    label = display_label(score >= threshold)
    context = PREDICTION_CONTEXT.dumps({
        "prediction": label, "resistance_score": score, "predicted_ln_ic50": numeric,
    })
    return jsonify(
        label=label, resistance_score=score, threshold=threshold, predicted_ln_ic50=numeric,
        median_cutoff=bundle["label_cutoff"], evidence=evidence_for(label), prediction_context=context,
    )


@app.errorhandler(413)
def upload_limit(error):
    return jsonify(error="The expression CSV must be smaller than 2 MB."), 413


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--open-browser", action="store_true")
    args = parser.parse_args()
    if args.open_browser:
        launcher = threading.Timer(1, webbrowser.open, args=("http://127.0.0.1:8050",))
        launcher.daemon = True
        launcher.start()
    app.run(host="127.0.0.1", port=8050, debug=False)
