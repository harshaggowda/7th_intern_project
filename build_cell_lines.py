"""Build data/cell_lines.json: identity metadata for the held-out cell lines.

The held-out tables carry only Sanger model IDs such as SIDM01139, which no
literature search can match. This script joins the public Cell Model Passports
model list to recover each line's real name (MIA PaCa-2, A549, ...), synonyms,
tissue and originating publication, so the literature assistant can search for
the actual cell line rather than a generic cancer type.

Download the model list first:

    curl -o model_list.csv.gz https://cog.sanger.ac.uk/cmp/download/model_list_latest.csv.gz
    gunzip model_list.csv

Then:

    python build_cell_lines.py path/to/model_list.csv
"""

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CASES_PATH = DATA / "held_out_cases.csv"
OUT_PATH = DATA / "cell_lines.json"

KEEP = [
    "model_name", "synonyms", "tissue", "cancer_type", "cancer_type_detail",
    "sample_site", "tissue_status", "msi_status", "growth_properties", "pmed",
]


def wanted_ids():
    with CASES_PATH.open(encoding="utf-8-sig", newline="") as handle:
        return {row["model_id"] for row in csv.DictReader(handle)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_list", type=Path, help="Cell Model Passports model_list CSV")
    parser.add_argument("--out", type=Path, default=OUT_PATH)
    args = parser.parse_args()

    ids = wanted_ids()
    found = {}
    with args.model_list.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            model_id = (row.get("model_id") or "").strip()
            if model_id not in ids:
                continue
            record = {}
            for field in KEEP:
                value = (row.get(field) or "").strip()
                if value and value.lower() not in {"unknown", "na", "none"}:
                    record[field] = value
            if record.get("synonyms"):
                names = [part.strip() for part in record["synonyms"].split(";") if part.strip()]
                record["synonyms"] = names[:6]
            found[model_id] = record

    args.out.write_text(
        json.dumps(dict(sorted(found.items())), indent=1, ensure_ascii=False), encoding="utf-8",
    )
    named = sum(1 for record in found.values() if record.get("model_name"))
    print(f"Matched {len(found)} of {len(ids)} held-out cell lines; {named} have a name.")
    print(f"Wrote {args.out}")
    missing = sorted(ids - set(found))
    if missing:
        print(f"Unmatched IDs ({len(missing)}): {', '.join(missing[:8])}")


if __name__ == "__main__":
    main()
