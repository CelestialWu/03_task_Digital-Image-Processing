"""Recompute four-category AUROC from paired predictions, without model weights."""
import csv
from pathlib import Path
from statistics import mean

from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2] / "outputs"
METHODS = ("B1", "M0", "V4_corrected", "CSAD")
SPLITS = {"good": "test_good", "logical_anomalies": "logical", "structural_anomalies": "structural"}


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    rows = read_rows(ROOT / "v4/results/predictions.csv")
    categories = sorted({row["category"] for row in rows})
    assert len(categories) == 4
    results = []
    for category in categories:
        baseline = [r for r in rows if r["category"] == category and r["split"] != "validation"]
        external = [r for r in read_rows(ROOT / "csad_full" / f"{category}_predictions.csv")
                    if r["split"] == "test"]
        scores = {(SPLITS[r["kind"]], Path(r["path"]).stem): r["CSAD"] for r in external}
        keys = [(r["split"], r["stem"]) for r in baseline]
        assert len(set(keys)) == len(keys) == len(scores) == len(external)
        assert set(keys) == scores.keys()
        for row, key in zip(baseline, keys):
            row["CSAD"] = scores[key]
        for group in ("logical", "structural"):
            sample = [r for r in baseline if r["split"] in ("test_good", group)]
            labels = [r["split"] == group for r in sample]
            values = [roc_auc_score(labels, [float(r[m]) for r in sample]) for m in METHODS]
            results.append((group, values))
    print("AUROC (%)", *METHODS)
    for group in ("logical", "structural"):
        columns = zip(*(values for name, values in results if name == group))
        print(group, *(f"{mean(col)*100:.2f}" for col in columns))


if __name__ == "__main__":
    main()
