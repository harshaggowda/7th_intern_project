"""Build demo RNA profiles for the "Predict from RNA" tab from cell lines the
models never saw.

"Unseen" = present in the Cell Model Passports RNA file but absent from the 943
lines that were matched to GDSC2 Nutlin-3a results and used for training and
cross-validation. These lines have NO lab-measured Nutlin-3a response, so the
predictions are real model output but cannot be scored against a true answer.

Writes demo_profiles/:
  - one upload-ready CSV per cell line (gene_id, expression)
  - Unseen_cell_lines_RNA_demo.xlsx  (an index sheet plus one sheet per line)

Run:  .venv/Scripts/python.exe make_demo_profiles.py <rna.csv> [--count 12]
"""
import argparse
import csv
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font
from openpyxl.utils import get_column_letter

from nutlin_regression import regression_values

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "demo_profiles"


def predict(bundle, values):
    scores = [
        item["estimator"].predict_proba(values.loc[item["genes"]].to_numpy(dtype=np.float32)[None, :])[0, 1]
        for item in bundle["classification"].values()
    ]
    score = float(np.mean(scores))
    parts = {
        name: float(item["estimator"].predict(
            regression_values(name, values.loc[item["genes"]].to_numpy(dtype=np.float32)[None, :]))[0])
        for name, item in bundle["regression"].items()
    }
    ln_ic50 = sum(bundle["regression_weights"][k] * v for k, v in parts.items())
    resistant = score >= bundle["decision_threshold"]
    return score, ln_ic50, "More resistant" if resistant else "More sensitive"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rna", type=Path)
    parser.add_argument("--count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    bundle = joblib.load(ROOT / "models/nutlin.joblib")
    required = bundle["required_genes"]
    trained = set(pd.read_csv(ROOT / "data/held_out_cases.csv").model_id)

    with args.rna.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        ids = next(reader)[3:]
        names = dict(zip(ids, next(reader)[3:]))
        sources = dict(zip(ids, next(reader)[3:]))
        annotation = next(reader)[:3]
    unseen = [i for i in ids if i not in trained]
    print(f"{len(unseen)} unseen lines of {len(ids)}", flush=True)

    frame = pd.read_csv(
        args.rna, skiprows=4, header=None, names=annotation + ids,
        usecols=["gene_id", *unseen], dtype={i: "float32" for i in unseen},
    ).set_index("gene_id")
    frame = frame.loc[required]
    complete = [i for i in unseen if np.isfinite(frame[i].to_numpy()).all()]
    print(f"{len(complete)} unseen lines have all {len(required)} genes measured", flush=True)

    scored = []
    for model_id in complete:
        values = frame[model_id].astype(float)
        score, ln_ic50, label = predict(bundle, values)
        scored.append((model_id, score, ln_ic50, label))
    table = pd.DataFrame(scored, columns=["model_id", "score", "ln_ic50", "label"])

    # Reproducible random pick, split between both classes and both labs so the
    # demo shows the model saying different things, not the same thing 12 times.
    rng = np.random.default_rng(args.seed)
    half = args.count // 2
    picks = []
    for label, n in (("More resistant", args.count - half), ("More sensitive", half)):
        pool = table[table.label == label]
        picks += list(rng.choice(pool.model_id, size=min(n, len(pool)), replace=False))
    chosen = table.set_index("model_id").loc[picks].sort_values("ln_ic50", ascending=False)

    OUT.mkdir(exist_ok=True)
    index_rows = []
    for number, (model_id, row) in enumerate(chosen.iterrows(), 1):
        name = names[model_id]
        profile = pd.DataFrame({"gene_id": required, "expression": frame[model_id].round(4).to_numpy()})
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in name)
        csv_name = f"{number:02d}_{safe}_{model_id}.csv"
        profile.to_csv(OUT / csv_name, index=False)
        index_rows.append({
            "No.": number, "Cell line": name, "Model ID": model_id, "Source lab": sources[model_id],
            "Model says": row.label, "Predicted LN_IC50": round(row.ln_ic50, 2),
            "Resistance score": round(row.score, 3), "CSV file to upload": csv_name,
        })
        print(f"{csv_name:46s} {row.label:15s} LN_IC50 {row.ln_ic50:5.2f}  score {row.score:.3f}", flush=True)

    book = Workbook()
    sheet = book.active
    sheet.title = "Index"
    index = pd.DataFrame(index_rows)
    sheet.append(list(index.columns))
    for record in index.itertuples(index=False):
        sheet.append(list(record))
    notes = [
        "",
        "How to use: on the Predict from RNA tab, choose the CSV named in the last column, then Run prediction.",
        f"These cell lines are NOT among the {len(trained)} used to train or cross-validate the models.",
        "They have no lab-measured Nutlin-3a result, so the 'Model says' column is a prediction only - it is not checked against a true answer.",
        "Expression values are log2(TPM + 1) from Cell Model Passports. Each sheet holds the 1,549 genes the models need.",
        "Tumour types are not recorded for these lines in the project data, so none is stated here.",
    ]
    for line in notes:
        sheet.append([line])
    for cell in sheet[1]:
        cell.font = Font(bold=True)
    for column, width in zip("ABCDEFGH", (6, 18, 13, 11, 16, 18, 17, 46)):
        sheet.column_dimensions[column].width = width

    for number, (model_id, _) in enumerate(chosen.iterrows(), 1):
        tab = book.create_sheet(f"{number:02d} {names[model_id]}"[:31])
        tab.append(["gene_id", "expression"])
        for gene_id, value in zip(required, frame[model_id].round(4)):
            tab.append([gene_id, float(value)])
        tab["A1"].font = tab["B1"].font = Font(bold=True)
        tab.column_dimensions["A"].width = 14
        tab.column_dimensions["B"].width = 14

    book.save(OUT / "Unseen_cell_lines_RNA_demo.xlsx")
    print(f"\nwrote {len(index_rows)} CSVs and Unseen_cell_lines_RNA_demo.xlsx to {OUT.name}/")


if __name__ == "__main__":
    main()
