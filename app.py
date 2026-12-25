"""Local Nutlin-3a research demo with held-out results and RNA-only inference."""

import argparse
import io
import json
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

from nutlin_rag import generate_with_llm, generation_settings, suggest_questions
from nutlin_retrieval import index as library_index, live_search, retrieve
from nutlin_regression import regression_values

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=2 * 1024 * 1024, TRUSTED_HOSTS=["localhost", "127.0.0.1"])
CASES = pd.read_csv(DATA / "held_out_cases.csv").set_index("model_id", verify_integrity=True)
CELL_LINES = json.loads((DATA / "cell_lines.json").read_text(encoding="utf-8"))
TYPE_ACCURACY = (
    pd.read_csv(DATA / "accuracy_by_cancer_type.csv")
    .query('method == "Soft vote"').set_index("cancer_type")
)
TYPE_ERROR = (
    pd.read_csv(DATA / "regression_by_cancer_type.csv")
    .query('model == "Averaging ensemble"').set_index("cancer_type")
)
PREDICTION_CONTEXT = URLSafeSerializer(os.urandom(32), salt="nutlin-literature")
EVIDENCE_LIMIT = "These papers provide biological context. The RNA model does not establish a mutation or mechanism in this specific cell line."
EMBED_STATE = {"state": "idle", "detail": "Embedding status not checked yet."}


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


EVIDENCE_FIELDS = ("id", "title", "reference", "summary", "url")
EVIDENCE_EXTRAS = ("journal", "year", "topic", "source", "score", "retrieval")
DEFAULT_QUERIES = {
    "More resistant": "Nutlin-3a resistance TP53 apoptosis",
    "More sensitive": "Nutlin-3a sensitivity MDM2 inhibition",
}


def as_reference(item):
    record = {key: item.get(key, "") for key in EVIDENCE_FIELDS}
    record.update({key: item.get(key) for key in EVIDENCE_EXTRAS})
    record["case_terms"] = item.get("case_terms") or []
    return record


def type_reliability(cancer_type):
    """How the ensembles actually performed on held-out lines of this cancer type."""
    report = {}
    if cancer_type in TYPE_ACCURACY.index:
        row = TYPE_ACCURACY.loc[cancer_type]
        report["held_out_lines"] = int(row.n)
        report["accuracy"] = round(float(row.accuracy), 3)
    if cancer_type in TYPE_ERROR.index:
        report["mae"] = round(float(TYPE_ERROR.loc[cancer_type].mae), 3)
    return report


def case_context(model_id):
    """Identity, prediction and per-cancer-type reliability for one held-out line."""
    row = CASES.loc[model_id]
    identity = CELL_LINES.get(model_id, {})
    cancer_type = str(row.cancer_type)
    context = {
        "model_id": model_id,
        "cell_line_name": identity.get("model_name"),
        "synonyms": identity.get("synonyms") or [],
        "tissue": identity.get("tissue"),
        "cancer_type": cancer_type,
        "cancer_type_detail": identity.get("cancer_type_detail") or cancer_type,
        "sample_site": identity.get("sample_site"),
        "tissue_status": identity.get("tissue_status"),
        "msi_status": identity.get("msi_status"),
        "prediction": display_label(row.predicted),
        "resistance_score": round(float(row.resistance_score), 3),
        "predicted_ln_ic50": round(float(row.predicted_ln_ic50), 3),
        "cohort_median_ln_ic50": round(float(row.median_cutoff), 3),
        "drug": "Nutlin-3a (-)",
        "model_reliability_for_this_cancer_type": type_reliability(cancer_type),
    }
    return {key: value for key, value in context.items() if value not in (None, "", [], {})}


def upload_context(facts):
    """Grounding for an uploaded RNA profile, which has no cell-line identity."""
    context = dict(facts)
    context["drug"] = "Nutlin-3a (-)"
    context["cell_line_name"] = None
    return {key: value for key, value in context.items() if value is not None}


def evidence_for(label, question="", *, limit=4, topic=None, case=None):
    if case:
        hits = retrieve(question, limit=limit, topic=topic, case=case)
    else:
        hits = retrieve(question or DEFAULT_QUERIES[label], limit=limit, topic=topic)
    return [as_reference(item) for item in hits]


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
        "library": {**library_index().stats(), "embeddings": dict(EMBED_STATE)},
    })


@app.get("/api/library")
def library():
    return jsonify(
        **library_index().stats(),
        live_generation=live_available(),
        embeddings=dict(EMBED_STATE),
    )


@app.get("/api/cases/<model_id>")
def case(model_id):
    if model_id not in CASES.index:
        return jsonify(error="Choose a cell-line ID from the list."), 404
    result = CASES.loc[model_id].drop(["ln_ic50", "actual", "absolute_error"]).to_dict()
    label = display_label(result["predicted"])
    context = case_context(model_id)
    return jsonify(
        model_id=model_id, label=label, context=context,
        evidence=evidence_for(label, case=context), **result,
    )


@app.get("/api/cases/<model_id>/measurement")
def measurement(model_id):
    if model_id not in CASES.index:
        return jsonify(error="Cell line was not found."), 404
    row = CASES.loc[model_id]
    return jsonify(ln_ic50=row.ln_ic50, label=display_label(row.actual), absolute_error=row.absolute_error)


def fallback_questions(facts):
    """Case-specific questions used when the model cannot be reached."""
    name = facts.get("cell_line_name")
    tumour = facts.get("cancer_type_detail") or facts.get("cancer_type")
    prediction = (facts.get("prediction") or "").lower()
    questions = []
    if name and tumour and prediction:
        article = "an" if tumour[:1].upper() in "AEIOU" else "a"
        questions.append(f"Why might {name}, {article} {tumour} line, be {prediction} to Nutlin-3a?")
    if tumour:
        questions.append(f"What is known about Nutlin-3a or MDM2 inhibition in {tumour}?")
    if name:
        questions.append(f"What has been published about the {name} cell line?")
    questions.append("How does Nutlin-3a act on MDM2 and p53?")
    questions.append("How reliable is gene expression for predicting drug sensitivity?")
    return questions[:5]


@lru_cache(maxsize=512)
def questions_for(model_id):
    """Generated questions for a held-out case, cached so re-selecting is instant."""
    facts = case_context(model_id)
    generated = suggest_questions(facts)
    return tuple(generated) if generated else tuple(fallback_questions(facts))


@app.post("/api/questions")
def questions():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify(error="Select a held-out case or run an RNA prediction first."), 400
    model_id = body.get("model_id")
    token = body.get("prediction_context")
    if isinstance(model_id, str) and not token:
        if model_id not in CASES.index:
            return jsonify(error="Cell line was not found."), 404
        items = list(questions_for(model_id))
        return jsonify(questions=items, generated=live_available())
    if isinstance(token, str) and not model_id:
        try:
            facts = upload_context(PREDICTION_CONTEXT.loads(token))
        except BadSignature:
            return jsonify(error="Run the RNA prediction again to refresh its context."), 400
        generated = suggest_questions(facts) if live_available() else []
        return jsonify(
            questions=generated or fallback_questions(facts), generated=bool(generated),
        )
    return jsonify(error="Select a held-out case or run an RNA prediction first."), 400


@app.post("/api/evidence")
def explanation():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return jsonify(error="Send a literature question and one prediction context."), 400
    model_id = body.get("model_id")
    token = body.get("prediction_context")
    question = body.get("question", "")
    mode = body.get("mode", "retrieve")
    topic = body.get("topic") or None
    scope = body.get("scope_source", "local")
    history = body.get("history") if isinstance(body.get("history"), list) else []
    try:
        limit = min(8, max(2, int(body.get("limit", 4))))
    except (TypeError, ValueError):
        limit = 4
    if not isinstance(question, str) or len(question) > 250 or mode not in ("retrieve", "generate"):
        return jsonify(error="Use a question of up to 250 characters and a supported evidence mode."), 400
    if scope not in ("local", "pubmed") or (topic is not None and not isinstance(topic, str)):
        return jsonify(error="Use a supported literature scope and topic filter."), 400
    question = question.strip()
    if isinstance(model_id, str) and not token:
        if model_id not in CASES.index:
            return jsonify(error="Cell line was not found."), 404
        facts = case_context(model_id)
    elif isinstance(token, str) and not model_id:
        try:
            facts = upload_context(PREDICTION_CONTEXT.loads(token))
        except BadSignature:
            return jsonify(error="Run the RNA prediction again to refresh its literature context."), 400
    else:
        return jsonify(error="Select a held-out case or run an RNA prediction first."), 400
    notices = []
    evidence = []
    if scope == "pubmed":
        evidence, notice = live_search(question, limit=limit, case=facts)
        evidence = [as_reference(item) for item in evidence]
        if notice:
            notices.append(notice)
    if not evidence:
        evidence = evidence_for(facts["prediction"], question, limit=limit, topic=topic, case=facts)
    grounding = " · ".join(filter(None, [
        facts.get("cell_line_name"), facts.get("cancer_type_detail") or facts.get("cancer_type"),
        f"predicted {facts['prediction'].lower()}",
    ]))
    result = {
        "evidence": evidence,
        "scope": EVIDENCE_LIMIT,
        "retrieval": library_index().stats()["retrieval"],
        "grounded_on": grounding,
    }
    if not evidence:
        return jsonify(**result, mode="no_match", notice=" ".join(notices))
    if mode == "retrieve":
        return jsonify(**result, mode="retrieve", notice=" ".join(notices))
    if not live_available():
        notices.append("Connect a Gemini or OpenAI API key to generate an explanation. The matching papers are below.")
        return jsonify(**result, mode="retrieve", notice=" ".join(notices))
    try:
        answer = generate_with_llm(
            None, facts, evidence,
            question=question or "What published evidence helps interpret this prediction?",
            history=history,
        )
    except SystemExit as error:
        notices.append(f"{error} The matching papers are below.")
        return jsonify(**result, mode="retrieve", notice=" ".join(notices))
    except (URLError, TimeoutError, ValueError, TypeError, KeyError, AttributeError, IndexError):
        notices.append("The AI explanation is unavailable. The matching papers are below.")
        return jsonify(**result, mode="retrieve", notice=" ".join(notices))
    return jsonify(**result, mode="generate", explanation=answer, notice=" ".join(notices))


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
    except FileNotFoundError:
        return jsonify(error="No saved models found. Run train_models.py to build models/nutlin.joblib."), 503
    except Exception:
        # A saved estimator can fail to deserialize even when the recorded package
        # versions match - for instance an XGBoost booster written by another
        # platform build. XGBoostError subclasses ValueError, so list no types here.
        app.logger.exception("Could not load models/nutlin.joblib")
        return jsonify(
            error="The saved models could not be loaded. Rebuild them with train_models.py "
                  "using the package versions pinned in requirements.txt."
        ), 503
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


def warm_dense_index():
    """Embed the corpus once in the background when an API key is configured."""
    from nutlin_retrieval import embedding_settings

    store = library_index()
    if store.dense_ready:
        EMBED_STATE.update(state="ready", detail="Embedding cache loaded from disk.")
        return
    if embedding_settings() is None:
        EMBED_STATE.update(
            state="no_key",
            detail="No API key found, so the assistant is using keyword search.",
        )
        return

    EMBED_STATE.update(state="building", detail=f"Embedding {len(store.entries)} passages…")

    def note(message):
        EMBED_STATE.update(state="building", detail=message)
        print(f"  embeddings: {message}", flush=True)

    def build():
        try:
            count = store.build_dense(progress=note)
            message = f"Embedded {count} literature passages for hybrid search."
            EMBED_STATE.update(state="ready", detail=message)
            print(message, flush=True)
        except Exception as error:  # noqa: BLE001 - never block app startup
            detail = f"{type(error).__name__}: {error}"
            EMBED_STATE.update(state="failed", detail=detail)
            print(f"Hybrid search unavailable, using keyword search. {detail}", flush=True)

    threading.Thread(target=build, daemon=True).start()


@app.post("/api/library/rebuild")
def rebuild_library():
    """Retry the embedding build without restarting the app."""
    if EMBED_STATE.get("state") == "building":
        return jsonify(**dict(EMBED_STATE), started=False)
    warm_dense_index()
    return jsonify(**dict(EMBED_STATE), started=EMBED_STATE.get("state") == "building")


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
    stats = library_index().stats()
    print(f"Literature library: {stats['papers']} papers · {stats['retrieval']} retrieval", flush=True)
    warm_dense_index()
    app.run(host="127.0.0.1", port=8050, debug=False)
