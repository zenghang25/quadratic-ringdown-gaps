"""Reconstruct the reference numerical tables and verify all manuscript tables against records."""
import argparse
import csv
import json
import re
from pathlib import Path
from statistics import median

RESULTS = Path(__file__).resolve().parent / "repro" / "results"


def read(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def select(rows, **fields):
    return [row for row in rows if all(row[key] == str(value) for key, value in fields.items())]


def unique(rows, **fields):
    row, = select(rows, **fields)
    return row


def percent_hits(hits, n):
    k = int(hits)
    pct = "100" if k == n else f"{100*k/n:.2f}"
    return f"{k} ({pct})"


def scalar_rows():
    checks = json.loads((RESULTS/"checks.json").read_text(encoding="utf-8"))["monte_carlo"]
    scan = select(read("scan.csv"), sxs_id="0305", start_mf=12, mass_z_msun=3000000,
                  noise="rcl", nuisance="tangent")
    answer = []
    for label, width in (("none","none"), ("late_internal","one_tau"), ("late_190s","190s")):
        hit = next(r for r in checks if r["mask"] == label)
        row, = [r for r in scan if r["width_label"] == width and
                float(r["gap_start_tau"]) == (0 if label == "none" else 3)]
        values = [f"{float(row[k]):.3f}" for k in ("retain_total_sq","retain_q_sq","retain_independent_sq")]
        values += [f"{100*hit['expected_power_fixed_source']:.2f}", str(hit["fixed_source_hits"]),
                   f"{100*hit['expected_power']:.2f}", str(hit["matched_hits"])]
        answer.append(values)
    return answer


def background_rows():
    records = read("model_diagnostics_backgrounds.csv")
    answer = []
    for name in ("offsets_only","440_fixed","440_441_fixed","four_fixed","four_tangent","nine_fixed","nine_tangent"):
        rows = select(records, nuisance=name)
        assert len(rows) == 120
        vals = [[float(r[key]) for r in rows] for key in ("retained_own_full","p_q_full","p_q_190s")]
        answer.append([f"{100*median(col):.2f}" for col in vals] +
                      [str(sum(x >= .8 for x in col)) for col in vals[1:]])
    return answer


def overtone_rows():
    records = select(read("overtone442_cells.csv"), dt="0.5", mask="190s", gap_start_tau="3.0")
    models = ("nine_original","ten_same_injection","ten_joint")
    answer, paired = [], {}
    for model in models:
        rows = select(records, model=model)
        cells = {(r["case"],r["start"],r["sky"],r["inc"]):r for r in rows}
        if len(cells) != len(rows) or len(rows) != 120:
            raise ValueError(f"Expected 120 distinct source/configuration cells for {model}")
        shares = [float(r["refit_share"]) for r in rows]
        answer.append([f"{100*median(float(r[k]) for r in rows):.2f}"
                       for k in ("q_retention","retention","refit_share")] +
                      [f"{sum(x>.5 for x in shares)}/120"] +
                      [f"{100*median(float(r[k]) for r in rows):.2f}" for k in ("power_full","power_gap")])
        paired[model] = cells
    nine, ten = paired["nine_original"], paired["ten_same_injection"]
    if nine.keys() != ten.keys() or any(float(ten[c][key]) >= float(nine[c][key])
                                        for c in nine for key in ("lambda_full_200","lambda_gap_200")):
        raise ValueError("The fixed-injection comparison does not reproduce the absolute information losses")
    return answer


def central_rows():
    records = read("search.csv")
    answer = []
    for case in ("0001","0010"):
        for family in ("core","extended"):
            r = unique(records,case=case,family=family,mask="tau")
            answer.append([f"{float(r['threshold']):.2f}"] +
                          [percent_hits(r[k],int(r["n_test"])) for k in
                           ("calibrated_null_count","controlled_count","angular_null_count")])
    return answer


def coverage_rows():
    records = select(read("offgrid_strata.csv"), mask="tau")
    answer = []
    for case in ("0001","0010"):
        for family in ("core","extended"):
            cells = []
            for bank,policy in (("5x5","published_central"),("5x5","envelope"),("9x9","envelope")):
                group = select(records,case=case,family=family,bank=bank,policy=policy)
                mixture = unique(group,partition="mixture")
                holdout = select(group,partition="holdout")
                assert len(holdout) == (32 if family == "core" else 64)
                if bank == "9x9":
                    cells.append(f"{float(mixture['threshold']):.3f}")
                cells.extend([f"{100*max(float(r['null_rate']) for r in holdout):.3f}",
                              f"{100*float(mixture['power']):.2f}"])
            answer.append(cells)
    return answer


def coherent_rows():
    records = select(read("coherent_search.csv"), mask="tau")
    return [[percent_hits(row["hits"],int(row["draws"])) for state in ("baseline","native","flip")
             for row in [unique(records,case=case,family=family,construction=kind,input=state)]]
            for case in ("0001","0010") for family in ("core","extended")
            for kind in ("angular_reinjection","nr_phase_replacement")]


def window_rows():
    records = read("extended_donor_windows.csv")
    setups = (("donor_window_only",12,12),("donor_window_only",16,12),
              ("donor_window_only",20,12),("target_window_shift",16,16))
    answer = []
    for design,cal,fit in setups:
        rows = select(records,design=design,donor_start=cal,target_fit_start=fit)
        windows = {(r["donor_stop"],r["target_fit_stop"],r["target_test_start"],r["target_test_stop"])
                   for r in rows}
        (cal_stop,fit_stop,test,test_stop), = windows
        cells = [rf"\([{a},{b})\)" for a,b in ((cal,cal_stop),(fit,fit_stop),(test,test_stop))]
        for fold in ("source","mass_ratio"):
            group = select(rows,holdout=fold)
            assert len(group) == len({r["case"] for r in group}) == 10
            err = [float(r["valid_fixed"]) for r in group]
            for ref in ("valid_linear","valid_free_pole"):
                cells.append(str(sum(x < float(r[ref]) for x,r in zip(err,group))))
            cells.append(f"{median(err):.5f}")
        answer.append(cells)
    return answer


def loss_and_extra_nulls():
    records = read("extended_network_cells.csv")
    for mask in ("tau","190s"):
        group = select(records,mask=mask,family="extended",gap_start_tau="3.0")
        assert len(group) == 120 and len({r["case"] for r in group}) == 10
        shares = []
        for row in group:
            total = float(row["lambda_full"]) - float(row["lambda_observed"])
            refit = float(row["observed_cost_frozen_full_fit"]) - float(row["lambda_observed"])
            share = refit / total
            if abs(share - float(row["refit_share_of_lost"])) > 1e-10:
                raise ValueError("Refit fraction uses an inconsistent denominator")
            shares.append(share)
        print(f"Shared {mask} gap at 3 tau: median share of actual loss from refitting "
              f"{100*median(shares):.2f}%; {sum(x>.5 for x in shares)}/{len(group)} above one half.")
    for bank in ("5x5","9x9"):
        group = select(read("extended_extra_nulls.csv"),bank=bank)
        assert len(group) == 180
        hits = max(int(row["null_hits"]) for row in group)
        trials, = {int(row["n_trials"]) for row in group}
        print(f"Additional 180 coordinates, {bank}: largest null count {hits}/{trials} "
              f"({100*hits/trials:.3f}%).")


def stability_rows():
    records = read("model_diagnostics_sources.csv")
    answer = []
    for case in sorted({r["case"] for r in records}):
        r = unique(records,case=case,dt_mf="0.5")
        fine = unique(records,case=case,dt_mf="0.25")
        assert int(r["within_n"]) == 12 and int(r["leave_one_source_out_n"]) == 108
        answer.append(["1" if int(case) <= 7 else "4", f"{float(r['max_min_common_excitation_abs']):.2f}",
                       f"{float(r['unwrapped_phase_span_deg']):.1f}",
                       f"{100*float(r['retained_independent_190s_median']):.2f}",
                       f"{100*float(fine['retained_independent_190s_median']):.2f}",
                       f"{100*float(r['leave_one_source_out_190s_median']):.2f}",
                       f"{100*float(r['none_median_power']):.2f}",f"{100*float(r['190s_median_power']):.2f}"])
    return answer


def typeset_cells(manuscript, label, panel=0):
    tail = manuscript.split(r"\label{tab:" + label + "}",1)[1]
    table = tail.split(r"\end{table",1)[0]
    bodies = [part.split(r"\colrule",1)[1] for part in table.split(r"\end{tabular}") if r"\colrule" in part]
    body = bodies[panel]
    return [[field.strip() for field in row.split("&")] for row in body.split(r"\\") if row.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tex",type=Path,help="Also compare all printed numeric cells with this manuscript.")
    args = p.parse_args()
    tex = args.tex.read_text(encoding="utf-8") if args.tex else None
    tables = [("I","scalar",0,scalar_rows()),("II(a)","background",0,background_rows()),
              ("II(b)","background",1,overtone_rows()),("V","coverage",0,coverage_rows()),
              ("Arch-search","search",0,central_rows()),("Arch-mix","mix",0,coherent_rows()),
              ("Arch-windows","windows",0,window_rows()),("Arch-stability","stability",0,stability_rows())]
    checked_in_tex = []
    archived_only = []
    for name,label,panel,expected in tables:
        print(f"Table {name} ({label})")
        for row in expected:
            print("  "+" | ".join(row))
        if tex is not None:
            marker = r"\label{tab:" + label + "}"
            if marker not in tex:
                archived_only.append(f"{label}[{panel}]")
                continue
            actual = typeset_cells(tex,label,panel)
            if len(actual) != len(expected):
                raise ValueError(f"Wrong number of rows in {label}")
            for j,(stored,printed) in enumerate(zip(expected,actual),1):
                if printed[-len(stored):] != stored:
                    raise ValueError(f"Table {name} row {j} differs: source {stored}; TeX {printed}")
            checked_in_tex.append(f"{name} ({label})")
    r = select(read("network.csv"),family="extended",mask="190s",gap_start_tau="3.0")
    assert len(r) == 120 and len({x["case"] for x in r}) == 10
    print("190-s median isolated / distinguishable squared-SNR retention, %:",
          *(round(100*median(float(x[k]) for x in r),3) for k in ("retained_q","retained_independent")))
    coherent = select(read("coherent_cells.csv"), family="extended",mask="tau",construction="angular_reinjection")
    print("Hybrid amplitude intervals, separate / native / every / some phase:",
          [sum(int(r["eligible_"+s]) for r in coherent) for s in ("isolated","native","all_phases","some_phase")])
    print("Hybrid cases with smaller fitted-phase mean:",
          sum(float(r["lambda_mix_native"]) < float(r["lambda_residual"]) for r in coherent))
    sector = select(read("sector_holdout_scores.csv"),resolution="high",donor_resolution="high",
                    holdout="source",split="forward",background="440_441_442")
    assert len(sector) == 10
    print("Held-out h44 wins against linear / free frequency / target-fitted amplitude:",
          [sum(float(r["valid_fixed_q"]) < float(r[col]) for r in sector) for col in
           ("valid_linear","valid_free_pole","valid_free_q")])
    loss_and_extra_nulls()
    if tex is not None:
        if not checked_in_tex:
            raise ValueError("No matching table labels found in manuscript TeX")
        print(f"Verified {len(checked_in_tex)} manuscript table panels ({', '.join(checked_in_tex)}); "
              f"{len(archived_only)} archived audit tables reconstructed from repro/results/.")


if __name__ == "__main__":
    main()
