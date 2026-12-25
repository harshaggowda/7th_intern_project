"""Evaluate RNA-based prediction of Nutlin-3a LN_IC50 with nested cross-validation."""

import argparse
import json
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import f_regression
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from nutlin_benchmark import SEED, load_data


CANDIDATES = {
    "Elastic Net": [
        {"genes": 500, "alpha": .015, "l1_ratio": .5},
        {"genes": 1500, "alpha": .015, "l1_ratio": .5},
        {"genes": 1500, "alpha": .04, "l1_ratio": .5},
        {"genes": 4000, "alpha": .02, "l1_ratio": .25},
    ],
    "Ridge": [
        {"genes": 1000, "alpha": 350},
        {"genes": 4000, "alpha": 700},
        {"genes": 4000, "alpha": 1600},
    ],
    "Random Forest": [
        {"genes": 300, "min_samples_leaf": 2, "max_features": .2},
        {"genes": 800, "min_samples_leaf": 3, "max_features": "sqrt"},
    ],
    "XGBoost": [
        {"genes": 250, "max_depth": 2},
        {"genes": 550, "max_depth": 3},
    ],
}
ENSEMBLE_WEIGHTS = [
    (.25, .25, .25, .25),
    (.35, .35, .15, .15),
    (.20, .20, .25, .35),
]
MAX_GENES = max(config["genes"] for configs in CANDIDATES.values() for config in configs)


def rank_regression_genes(expression, target):
    complete = np.flatnonzero(np.isfinite(expression).all(axis=0))
    eligible = complete[np.ptp(expression[:, complete], axis=0) > 0]
    if not eligible.size:
        raise ValueError("No complete, varying gene features in the training fold.")
    scores, _ = f_regression(expression[:, eligible], target)
    return eligible[np.argsort(-scores, kind="stable")]


def prepare_expression(expression, target, train_ids, test_ids):
    training = expression[train_ids]
    genes = rank_regression_genes(training, target[train_ids])[:MAX_GENES]
    selected_train = training[:, genes]
    selected_test = expression[np.ix_(test_ids, genes)].copy()
    missing = ~np.isfinite(selected_test)
    if missing.any():
        fill = np.broadcast_to(np.median(selected_train, axis=0), selected_test.shape)
        selected_test[missing] = fill[missing]
    return selected_train, selected_test


def regression_values(method, values):
    if method == "Elastic Net":
        return np.asarray(values, dtype=np.float64, order="F")
    return values


def build_regressor(factories, method, parameters):
    model = factories[method](**parameters)
    if method in ("Elastic Net", "Ridge"):
        return make_pipeline(StandardScaler(), model)
    return model


def estimate(factories, method, config, x_train, x_test, y_train):
    n_genes = config["genes"]
    parameters = {key: value for key, value in config.items() if key != "genes"}
    model = build_regressor(factories, method, parameters)
    train_values, test_values = x_train[:, :n_genes], x_test[:, :n_genes]
    model.fit(regression_values(method, train_values), y_train)
    return model.predict(regression_values(method, test_values))


def metrics(actual, predicted):
    return {
        "mae": mean_absolute_error(actual, predicted),
        "rmse": root_mean_squared_error(actual, predicted),
        "r2": r2_score(actual, predicted),
    }


def regressor_factories(workers):
    return {
        "Elastic Net": partial(
            ElasticNet, max_iter=30000, tol=.001, selection="random", random_state=SEED,
        ),
        "Ridge": Ridge,
        "Random Forest": partial(
            RandomForestRegressor, n_estimators=160, n_jobs=workers, random_state=SEED,
        ),
        "XGBoost": partial(
            XGBRegressor, n_estimators=150, learning_rate=.055, subsample=.85,
            colsample_bytree=.65, reg_lambda=2, min_child_weight=4,
            tree_method="hist", n_jobs=workers, random_state=SEED,
        ),
    }


def run_benchmark(expression, labels, workers):
    factories = regressor_factories(workers)
    fold_rows, prediction_frames, tuning_rows = [], [], []
    target = labels["ln_ic50"].to_numpy()
    outer_folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (train, test) in enumerate(outer_folds.split(expression), 1):
        inner_folds = KFold(n_splits=3, shuffle=True, random_state=SEED + fold)
        inner_predictions = {
            (method, i): np.empty(len(train))
            for method, configs in CANDIDATES.items() for i in range(len(configs))
        }
        for inner_train, inner_valid in inner_folds.split(train):
            x_fit, x_valid = prepare_expression(
                expression, target, train[inner_train], train[inner_valid],
            )
            for (method, i), predictions in inner_predictions.items():
                predictions[inner_valid] = estimate(
                    factories, method, CANDIDATES[method][i],
                    x_fit, x_valid, target[train[inner_train]],
                )
        inner_target = target[train]
        inner_best, outer_predictions = {}, {}
        x_fit, x_test = prepare_expression(expression, target, train, test)
        for method, configs in CANDIDATES.items():
            inner_errors = [
                mean_absolute_error(inner_target, inner_predictions[method, i])
                for i in range(len(configs))
            ]
            best = int(np.argmin(inner_errors))
            inner_best[method] = inner_predictions[method, best]
            tuning_rows.extend(
                {
                    "fold": fold, "model": method, "parameters": json.dumps(config),
                    "inner_mae": error, "selected": i == best,
                }
                for i, (config, error) in enumerate(zip(configs, inner_errors))
            )
            outer_predictions[method] = estimate(
                factories, method, configs[best], x_fit, x_test, target[train],
            )

        inner_matrix = np.stack(list(inner_best.values()))
        weight_errors = [
            mean_absolute_error(inner_target, np.average(inner_matrix, weights=weights, axis=0))
            for weights in ENSEMBLE_WEIGHTS
        ]
        chosen_weights = int(np.argmin(weight_errors))
        tuning_rows.extend(
            {
                "fold": fold, "model": "Averaging ensemble",
                "parameters": json.dumps(dict(zip(CANDIDATES, weights))),
                "inner_mae": error, "selected": i == chosen_weights,
            }
            for i, (weights, error) in enumerate(zip(ENSEMBLE_WEIGHTS, weight_errors))
        )
        outer_predictions["Averaging ensemble"] = np.average(
            np.stack(list(outer_predictions.values())), weights=ENSEMBLE_WEIGHTS[chosen_weights], axis=0,
        )
        types = labels[["cancer_type"]]
        tissue = make_pipeline(
            OneHotEncoder(handle_unknown="ignore", sparse_output=False), Ridge(alpha=10),
        )
        tissue.fit(types.iloc[train], target[train])
        outer_predictions["Cancer type only"] = tissue.predict(types.iloc[test])
        outer_predictions["Training mean"] = np.full(len(test), target[train].mean())

        for method, predictions in outer_predictions.items():
            fold_rows.append({"fold": fold, "model": method, **metrics(target[test], predictions)})
            prediction_frames.append(labels.iloc[test].assign(
                fold=fold, model=method, predicted_ln_ic50=predictions,
                absolute_error=np.abs(predictions - target[test]),
                residual=predictions - target[test],
            ))
        print(f"Completed fold {fold}/5. {len(test)} held-out cell lines.", flush=True)
    return (
        pd.DataFrame(fold_rows),
        pd.concat(prediction_frames).reset_index(),
        pd.DataFrame(tuning_rows),
    )


def write_outputs(output, scores, predictions, tuning):
    output.mkdir(parents=True, exist_ok=True)
    scores.to_csv(output / "fold_metrics.csv", index=False)
    predictions.to_csv(output / "held_out_predictions.csv", index=False)
    tuning.to_csv(output / "tuning.csv", index=False)
    summary = scores.groupby("model")[["mae", "rmse", "r2"]].agg(["mean", "std"])
    summary.columns = ["_".join(column) for column in summary]
    summary = summary.sort_values("mae_mean")
    summary.to_csv(output / "summary.csv")
    subgroups = predictions.groupby(["model", "cancer_type"]).agg(
        n=("absolute_error", "size"), mae=("absolute_error", "mean"),
        mean_residual=("residual", "mean"),
    )
    subgroups.to_csv(output / "metrics_by_cancer_type.csv")
    print(summary.round(4).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rna", type=Path)
    parser.add_argument("gdsc", type=Path)
    parser.add_argument("--out", type=Path, default=Path("regression_output"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    expression, labels = load_data(args.rna, args.gdsc)
    print(f"Matched {expression.shape[0]} cell lines and {expression.shape[1]} raw genes.", flush=True)
    scores, predictions, tuning = run_benchmark(expression, labels, args.workers)
    write_outputs(args.out, scores, predictions, tuning)


if __name__ == "__main__":
    main()
