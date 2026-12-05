"""Convert archived fixed-design noncentralities to per-configuration threshold probabilities.

This is a packaging-time table conversion. The source CSV is read without
modification; no waveform, detector response, fitted model or random draw is used.
"""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.stats import ncx2


KEY = ("case", "start_mf", "inc", "sky", "family", "mask", "model")
THRESHOLD = -2 * np.log(0.01)


def tail(value):
    return float(ncx2.sf(THRESHOLD, 2, float(value)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_csv", type=Path)
    parser.add_argument("output_csv", type=Path)
    args = parser.parse_args()
    if args.results_csv.resolve() == args.output_csv.resolve():
        raise ValueError("Choose a separate output file.")
    with args.results_csv.open(encoding="utf-8-sig", newline="") as f:
        data = list(csv.DictReader(f))
    results = []
    diagnostic = "old_injection_lambda_F" in data[0]
    for row in data:
        out = {key: row[key] for key in KEY}
        for rec, field in (("F","lambda_full_200"), ("O","lambda_gap_200")):
            out[f"p_target_{rec}"] = tail(row[field])
            if diagnostic:
                linear = float(row[f"old_linear_lambda_{rec}"])
                total = float(row[f"old_injection_lambda_{rec}"])
                out[f"p_old_linear_{rec}"] = tail(linear)
                out[f"p_old_injection_{rec}"] = tail(total)
                # Computed from the archived doubles; signs are preserved.
                out[f"cross_term_old_{rec}"] = total - linear - float(row[field])
        out["p_angular_control_O"] = row["angular_rejection_gap"]
        results.append(out)
    if len(results) != 1440 or len({tuple(r[k] for k in KEY) for r in results}) != 1440:
        raise ValueError("Incomplete or duplicated configuration keys.")
    args.output_csv.parent.mkdir(parents=True,exist_ok=True)
    with args.output_csv.open("w",encoding="utf-8",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=results[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    if diagnostic:
        selection = [r for r in results if r["inc"]=="60" and r["family"]=="extended"
                     and r["mask"]=="190s" and r["model"]=="mixed_updated_tangents"]
        if len(selection) != 60:
            raise ValueError("Expected 60 configurations in the reported diagnostic.")
        for key in ("p_target_F","p_old_injection_F","p_target_O","p_old_injection_O"):
            print(key, float(np.median([r[key] for r in selection])))


if __name__ == "__main__":
    main()

