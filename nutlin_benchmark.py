"""Compare RNA-only Nutlin-3a classifiers on matched Cell Model Passports and GDSC2 data."""

import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

CONFIGS = {
    "Logistic regression": [(1000, 0.1), (2000, 0.1), (2000, 1.0), (4000, 0.1)],
    "Random Forest": [(300, 2), (800, 1)],
    "XGBoost": [(200, 2), (500, 3)],
}
SEED = 42


def load_data(rna_path, gdsc_path, *, include_gene_ids=False):
    with rna_path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        models = next(reader)[3:]
        next(reader)
        source = pd.Series(next(reader)[3:], index=models, name="rna_source")
        annotation = next(reader)[:3]
    if not source.index.is_unique:
        raise ValueError("RNA model IDs must be unique.")
    workbook = load_workbook(gdsc_path, read_only=True, data_only=True)
    try:
        rows = workbook.worksheets[0].values
        header = next(rows)
        required = ["DRUG_ID", "SANGER_MODEL_ID", "CANCER_TYPE", "LN_IC50"]
        drug, model, tissue, target = map(header.index, required)
        records = [(row[model], row[tissue], row[target]) for row in rows if row[drug] == 1047]
    finally:
        workbook.close()
    labels = pd.DataFrame(records, columns=["model_id", "cancer_type", "ln_ic50"])
    labels = labels.set_index("model_id", verify_integrity=True)
    matched = [model_id for model_id in models if model_id in labels.index]
    expression = pd.read_csv(
        rna_path, skiprows=4, header=None, names=annotation + models,
        usecols=["gene_id", *matched], dtype={model_id: "float32" for model_id in matched},
    ).set_index("gene_id", verify_integrity=True)
    labels = labels.loc[matched].join(source)
    if labels.isna().any().any():
        raise ValueError("A matched model is missing a response or metadata.")
    matrix = expression.loc[:, matched].to_numpy().T
    if include_gene_ids:
        return matrix, labels, expression.index.to_numpy()
    return matrix, labels


def rank_classification_genes(expression, target):
    complete = np.flatnonzero(np.isfinite(expression).all(axis=0))
    complete = complete[np.ptp(expression[:, complete], axis=0) > 0]
    scores, _ = f_classif(expression[:, complete], target)
    order = np.argsort(np.nan_to_num(scores, nan=-np.inf), kind="stable")[::-1]
    return complete[order]


def prepare_features(expression, labels, train, test):
    cutoff = np.median(labels.iloc[train].ln_ic50)
    y_train = (labels.iloc[train].ln_ic50.to_numpy() >= cutoff).astype(int)
    y_test = (labels.iloc[test].ln_ic50.to_numpy() >= cutoff).astype(int)
    train_rna = expression[train]
    genes = rank_classification_genes(train_rna, y_train)[:max(k for settings in CONFIGS.values() for k, _ in settings)]
    a = train_rna[:, genes]
    b = expression[np.ix_(test, genes)].copy()
    missing = ~np.isfinite(b)
    b[missing] = np.broadcast_to(np.median(a, axis=0), b.shape)[missing]
    return a, b, y_train, y_test, cutoff


def build_classifier(method, parameter, workers):
    if method == "Logistic regression":
        model = make_pipeline(StandardScaler(), LogisticRegression(C=parameter, max_iter=2000))
    elif method == "Random Forest":
        model = RandomForestClassifier(
            n_estimators=180, min_samples_leaf=parameter,
            n_jobs=workers, random_state=SEED,
        )
    else:
        model = XGBClassifier(
            n_estimators=120, max_depth=parameter, learning_rate=0.06,
            colsample_bytree=0.65, subsample=0.85, min_child_weight=3,
            n_jobs=workers, tree_method="hist", random_state=SEED,
        )
    return model


def fit_predict(method, config, train, test, labels, workers):
    count, parameter = config
    model = build_classifier(method, parameter, workers)
    model.fit(train[:, :count], labels)
    return model.predict_proba(test[:, :count])[:, 1]


def record_metrics(y, p, prediction):
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y, prediction),
        "balanced_accuracy": balanced_accuracy_score(y, prediction),
        "roc_auc": roc_auc_score(y, p),
        "average_precision": average_precision_score(y, p),
        "precision_resistant": precision_score(y, prediction, zero_division=0),
        "recall_resistant": recall_score(y, prediction, zero_division=0),
        "f1_resistant": f1_score(y, prediction, zero_division=0),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def run_benchmark(expression, labels, workers):
    metric_rows, prediction_rows, tuning_rows = [], [], []
    thresholds = (0.45, 0.50, 0.55)
    ensembles = {"Soft vote": (1/3, 1/3, 1/3), "RNA linear-weighted vote": (.60, .20, .20)}
    outer_folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (outer_train, outer_test) in enumerate(outer_folds.split(expression), 1):
        inner_folds = KFold(n_splits=3, shuffle=True, random_state=SEED + fold)
        inner_probs = {(name, config): [] for name, configs in CONFIGS.items() for config in configs}
        inner_targets = []
        for inner_train, inner_test in inner_folds.split(outer_train):
            a, b, y_train, y_test, _ = prepare_features(
                expression, labels, outer_train[inner_train], outer_train[inner_test],
            )
            inner_targets.append(y_test)
            for (name, config), predictions in inner_probs.items():
                predictions.append(fit_predict(name, config, a, b, y_train, workers))
        y_inner = np.concatenate(inner_targets)
        chosen = {}
        for name, configs in CONFIGS.items():
            options = [
                (accuracy_score(y_inner, np.concatenate(inner_probs[name, config]) >= t),
                 -abs(t - 0.50), config, t)
                for config in configs for t in thresholds
            ]
            _, _, config, threshold = max(options)
            chosen[name] = (config, threshold)
            tuning_rows.append({"fold": fold, "method": name, "config": str(config), "threshold": threshold})
        a, b, y_train, y_test, cutoff = prepare_features(expression, labels, outer_train, outer_test)
        probabilities = {}
        for name, (config, threshold) in chosen.items():
            probabilities[name] = (fit_predict(name, config, a, b, y_train, workers), threshold)
        for name, weights in ensembles.items():
            inner_p = np.average(
                [np.concatenate(inner_probs[method, config]) for method, (config, _) in chosen.items()],
                axis=0, weights=weights,
            )
            threshold = max(thresholds, key=lambda t: (accuracy_score(y_inner, inner_p >= t), -abs(t-.50)))
            outer_p = np.average([probabilities[method][0] for method in CONFIGS], axis=0, weights=weights)
            probabilities[name] = (outer_p, threshold)
            tuning_rows.append({"fold": fold, "method": name, "config": str(weights), "threshold": threshold})
        tissue = make_pipeline(OneHotEncoder(handle_unknown="ignore"), LogisticRegression(max_iter=1000))
        tissue.fit(labels.iloc[outer_train][["cancer_type"]], y_train)
        probabilities["Cancer type only"] = (tissue.predict_proba(labels.iloc[outer_test][["cancer_type"]])[:, 1], .50)
        for name, (p, threshold) in probabilities.items():
            prediction = (p >= threshold).astype(int)
            metric_rows.append({"fold": fold, "method": name, **record_metrics(y_test, p, prediction)})
            report = labels.iloc[outer_test].copy()
            report = report.assign(fold=fold, method=name, median_cutoff=cutoff, actual=y_test,
                                   predicted=prediction, resistance_score=p, threshold=threshold)
            prediction_rows.append(report)
        print(f"Completed fold {fold}/5", flush=True)
    return pd.DataFrame(metric_rows), pd.concat(prediction_rows).reset_index(), pd.DataFrame(tuning_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rna", type=Path)
    parser.add_argument("gdsc", type=Path)
    parser.add_argument("--out", type=Path, default=Path("benchmark_output"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print("Matching expression and response by cell-line ID", flush=True)
    expression, labels = load_data(args.rna, args.gdsc)
    print(f"Matched {len(labels)} lines", flush=True)
    scores, predictions, tuning = run_benchmark(expression, labels, args.workers)
    args.out.mkdir(parents=True, exist_ok=True)
    scores.to_csv(args.out / "fold_metrics.csv", index=False)
    predictions.to_csv(args.out / "held_out_predictions.csv", index=False)
    tuning.to_csv(args.out / "tuned_settings.csv", index=False)
    metric_cols = ["accuracy", "balanced_accuracy", "roc_auc", "average_precision",
                   "precision_resistant", "recall_resistant", "f1_resistant"]
    summary = scores.groupby("method")[metric_cols].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary]
    summary = summary.sort_values("accuracy_mean", ascending=False)
    summary.to_csv(args.out / "summary.csv")
    confusion = scores.groupby("method")[["tn", "fp", "fn", "tp"]].sum()
    confusion.to_csv(args.out / "confusion_counts.csv")
    predictions["correct"] = predictions.actual == predictions.predicted
    grouped = predictions.groupby(["method", "cancer_type"]).correct.agg(["size", "sum", "mean"])
    grouped.rename(columns={"size": "n", "sum": "correct", "mean": "accuracy"}).to_csv(
        args.out / "accuracy_by_cancer_type.csv"
    )
    print(summary.round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
