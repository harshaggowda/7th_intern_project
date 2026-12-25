"""Fit the two demo ensembles on all matched GDSC2 cell lines."""

import argparse
import ast
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost

from nutlin_benchmark import CONFIGS, build_classifier, load_data, rank_classification_genes
from nutlin_regression import (
    CANDIDATES, build_regressor, rank_regression_genes, regression_values, regressor_factories,
)

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rna", type=Path)
    parser.add_argument("gdsc", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    expression, labels, gene_ids = load_data(args.rna, args.gdsc, include_gene_ids=True)
    target = labels.ln_ic50.to_numpy()
    cutoff = float(np.median(target))
    classes = (target >= cutoff).astype(int)
    print(f"Fitting on {len(target)} matched cell lines", flush=True)
    classification = pd.read_csv(ROOT / "data/classification_tuning.csv")
    regression = pd.read_csv(ROOT / "data/regression_tuning.csv").query("selected")
    class_rank = rank_classification_genes(expression, classes)
    reg_rank = rank_regression_genes(expression, target)
    bundle = {
        "sklearn_version": sklearn.__version__,
        "xgboost_version": xgboost.__version__,
        "training_count": len(target),
        "label_cutoff": cutoff,
        "decision_threshold": float(classification.query("method == 'Soft vote'").threshold.mode().iat[0]),
        "classification": {},
        "regression": {},
        "regression_weights": json.loads(
            regression.query("model == 'Averaging ensemble'").parameters.mode().iat[0]
        ),
    }
    for method in CONFIGS:
        n_genes, parameter = ast.literal_eval(
            classification.loc[classification.method.eq(method), "config"].mode().iat[0]
        )
        indices = class_rank[:n_genes]
        model = build_classifier(method, parameter, args.workers)
        model.fit(expression[:, indices], classes)
        bundle["classification"][method] = {"estimator": model, "genes": gene_ids[indices].tolist()}
        print(f"Fitted classifier: {method}", flush=True)
    factories = regressor_factories(args.workers)
    for method in CANDIDATES:
        parameters = json.loads(regression.loc[regression.model.eq(method), "parameters"].mode().iat[0])
        indices = reg_rank[:parameters.pop("genes")]
        model = build_regressor(factories, method, parameters)
        model.fit(regression_values(method, expression[:, indices]), target)
        bundle["regression"][method] = {"estimator": model, "genes": gene_ids[indices].tolist()}
        print(f"Fitted regressor: {method}", flush=True)
    selected_genes = sorted({
        gene for section in ("classification", "regression")
        for item in bundle[section].values() for gene in item["genes"]
    })
    bundle["required_genes"] = selected_genes
    sample = pd.Series(expression[labels.index.get_loc("SIDM01139")], index=gene_ids)
    pd.DataFrame({"gene_id": selected_genes, "expression": sample.loc[selected_genes].to_numpy()}).to_csv(
        ROOT / "data/example_expression.csv", index=False,
    )
    path = ROOT / "models/nutlin.joblib"
    joblib.dump(bundle, path, compress=3)
    print(f"Saved {path.name} and {len(selected_genes)} required gene IDs", flush=True)


if __name__ == "__main__":
    main()
