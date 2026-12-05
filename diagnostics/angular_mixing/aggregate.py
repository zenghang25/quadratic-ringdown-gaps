"""Build the angular sensitivity table from the two supplied, matched sets of numerical records."""
import csv
import json
from itertools import product
from math import isclose
from pathlib import Path
from statistics import median
from string import Template

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
MODELS = ("spherical", "mixed_frozen_tangents", "mixed_updated_tangents")
NAMES = ("Single spherical component", "Mixed, original tangents", "Mixed, updated tangents")
KEY = ("case", "start_mf", "inc", "sky", "family", "mask", "model")
METRICS = ("retention", "refit_share", "lambda_full_200", "lambda_gap_200")
COMPARISON = ("p_target_F", "p_target_O", "p_old_injection_F", "p_old_injection_O")


def read(name):
    with (INPUT / name).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    index = {tuple(r[c] for c in KEY): r for r in rows}
    if len(index) != len(rows) or len(index) != 1440:
        raise ValueError(f"Unexpected configuration grid: {name}")
    return index


def summarize(rows):
    return {
        "count": len(rows),
        "medians": {f: median(float(r[f]) for r in rows) for f in METRICS},
        "refit_majority": sum(float(r["refit_share"]) > 0.5 for r in rows),
    }


def check_inputs():
    first = read("target_cells.csv")
    augmented = read("injection_cells.csv")
    probabilities = read("threshold_probabilities.csv")
    if not first.keys() == augmented.keys() == probabilities.keys():
        raise ValueError("The measured configurations differ between the exports")
    for k, row in augmented.items():
        if any(row[col] != v for col, v in first[k].items()):
            raise ArithmeticError(f"Different common target statistic: {k}")
        full, gap = (float(row[c]) for c in ("lambda_full_200","lambda_gap_200"))
        if not isclose(gap/full, float(row["retention"]), abs_tol=1e-12, rel_tol=1e-12):
            raise ArithmeticError(f"Inconsistent retention: {k}")
        for rec, target in (("F", full), ("O", gap)):
            cross = float(row[f"old_injection_lambda_{rec}"]) - float(row[f"old_linear_lambda_{rec}"]) - target
            assert isclose(cross, float(probabilities[k][f"cross_term_old_{rec}"]), abs_tol=1e-12, rel_tol=1e-12)
    return augmented, probabilities


def calculate():
    cells, probabilities = check_inputs()
    groups = {}
    for mode, family, mask, inc in product(MODELS, ("core","extended"), ("tau","190s"), ("all","60","90")):
        rows = [r for r in cells.values()
                if (r["family"],r["mask"],r["model"]) == (family,mask,mode)
                and (inc=="all" or r["inc"]==inc)]
        assert len(rows) == (120 if inc=="all" else 60)
        groups["/".join((family,mask,inc,mode))] = summarize(rows)

    old = {k[:-1]:r for k,r in cells.items() if k[-3:] == ("extended","190s",MODELS[0])}
    new = {k[:-1]:r for k,r in cells.items() if k[-3:] == ("extended","190s",MODELS[2])}
    changes = {f:[(float(new[k][f])-float(old[k][f]),k) for k in sorted(old)] for f in METRICS}
    paired = {}
    for k, values in changes.items():
        largest = max(values,key=lambda v:abs(v[0]))
        paired[k] = {"min":min(v[0] for v in values), "max":max(v[0] for v in values),
                     "median":median(v[0] for v in values),
                     "largest_absolute_signed_difference": largest[0],
                     "largest_case_start_inc_sky":largest[1][:4]}
    cross_up = [k for k in old if float(old[k]["refit_share"]) <= .5 < float(new[k]["refit_share"])]
    cross_down = [k for k in old if float(new[k]["refit_share"]) <= .5 < float(old[k]["refit_share"])]
    assert len(cross_up) == 7 and not cross_down and {k[2] for k in cross_up} == {"60"}
    shares = [float(new[k]["refit_share"]) for k in cross_up]
    probrows = [r for k,r in probabilities.items() if k[2]=="60" and k[-3:] == ("extended","190s",MODELS[2])]
    assert len(probrows)==60
    old_injection = {"n":len(probrows), **{c:median(float(r[c]) for r in probrows) for c in COMPARISON}}
    for rec in ("F","O"):
        cross = [float(r[f"cross_term_old_{rec}"]) for r in probrows]
        old_injection[f"positive_cross_terms_{rec}"] = sum(v > 0 for v in cross)
        old_injection[f"negative_cross_terms_{rec}"] = sum(v < 0 for v in cross)
    return {"group_key":"family/mask/inclination/model", "groups":groups, "nine_modes_190s_updated_minus_spherical":paired,
            "upward_crossings":sorted([k[:4] for k in cross_up]), "downward_crossings":len(cross_down),
            "updated_shares_of_upward_crossings":[min(shares),max(shares)],
            "updated_nine_modes_190s_60deg_thresholds":old_injection}


def render(summary):
    groups = summary["groups"]
    rows = []
    for name, key in zip(NAMES,MODELS):
        g = groups["extended/190s/all/"+key]
        m = g["medians"]
        rows.append(f"{name} & {100*m['retention']:.4f} & {100*m['refit_share']:.4f} & "
                    f"{m['lambda_full_200']:.7f} & {m['lambda_gap_200']:.8f} & "
                    f"{g['refit_majority']}/{g['count']}" + r"\\")
    lo,hi = summary["updated_shares_of_upward_crossings"]
    delta = summary["nine_modes_190s_updated_minus_spherical"]
    codes = dict(table="\n".join(rows), low=f"{100*lo:.2f}", high=f"{100*hi:.2f}",
                 retentionmin=f"{100*delta['retention']['min']:.2f}",
                 retentionmax=f"{100*delta['retention']['max']:.2f}",
                 sharemedian=f"{100*delta['refit_share']['median']:.2f}",
                 sharemax=f"{100*delta['refit_share']['max']:.2f}")
    template = (ROOT/"mixing.template.tex").read_text(encoding="utf-8")
    return Template(template).substitute(codes)


def main():
    report = calculate()
    (ROOT/"angular_aggregation.json").write_bytes((json.dumps(report,indent=2)+"\n").encode("utf-8"))
    (ROOT/"mixing.tex").write_bytes(render(report).encode("utf-8"))
    print("Compared 1,440 shared target records. Reconstructed 36 summaries and the matched injection comparison.")
    print(report["updated_nine_modes_190s_60deg_thresholds"])


if __name__ == "__main__":
    main()
