"""Source, nuisance-design, sampling and gap-position checks for the ExtCCE grid.

Run from the repository root with: python -B repro/model_diagnostics.py
Only results/model_diagnostics_* products are written. No network access is needed.
"""

import csv
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.stats import chi2, ncx2

from geometry import basis_and_info
from tdi import right_side


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "extcce"
RESULTS = ROOT / "results"
STARTS = (12, 16, 20)
EPOCH = 16
REFERENCE_SNR = 200.0
ALPHA = 0.01
CUT = chi2.isf(ALPHA, df=2)
STEPS = (0.5, 0.25)
CELL = ("case", "start_mf", "sky", "inclination_deg")
NETWORK_CELL = (*CELL, "family", "mask", "gap_start_tau")
DESIGNS = {
    "offsets_only": (0, 1),
    "440_fixed": (0, 1, 4, 8),
    "440_441_fixed": (0, 1, 4, 5, 8, 9),
    "four_fixed": tuple(range(10)),
    "four_tangent": tuple(range(12)),
    "nine_fixed": (*range(10), *range(12, 22)),
    "nine_tangent": tuple(range(22)),
}
TANGENTS = {"four_tangent": "core", "nine_tangent": "extended"}
MASKS = (("none", 0.0), ("tau", 3.0), ("190s", 0.5), ("190s", 1.5), ("190s", 3.0))


def quantiles(values):
    bounds = np.quantile(np.asarray(values, dtype=float), [0, 0.25, 0.5, 0.75, 1])
    return dict(zip(("min", "q25", "median", "q75", "max"), map(float, bounds), strict=True))


def distribution(rows, field):
    return quantiles([row[field] for row in rows])


def count_above(rows, field):
    return sum(float(r[field]) > 0.05 for r in rows)


def count_high_power(rows, field):
    return sum(float(r[field]) >= 0.80 for r in rows)


def fields(row, names):
    return tuple(row[k] for k in names)


def csv_rows(name):
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def source_fits(data, times, case, dt):
    """Fit h44, transport the complex coefficient, and reference it to the +16 fit."""
    modes = list(map(tuple, data["modes"]))
    omega_q = 2 * data["omega"][0]
    frequencies = np.array([data["omega"][2], data["omega"][3], omega_q])
    design = np.column_stack((np.exp(-1j * times[:, None] * frequencies), np.ones(len(times))))
    fitted = []
    for start in STARTS:
        idx = np.searchsorted(data["t"], start + times)
        np.testing.assert_allclose(data["t"][idx], start + times, rtol=0, atol=1e-10)
        fitted.append(np.linalg.lstsq(design, data["h"][idx, modes.index((4, 4))], rcond=None)[0][2])
    fitted = np.asarray(fitted)
    at_epoch = fitted * np.exp(-1j * omega_q * (EPOCH - np.array(STARTS)))
    if np.any(np.abs(at_epoch) == 0):
        raise ArithmeticError("Undefined relative phase or excitation ratio")
    ref_index = STARTS.index(EPOCH)
    ratio = at_epoch / at_epoch[ref_index]
    phase = np.rad2deg(np.unwrap(np.angle(at_epoch)))
    rows = []
    for i, start in enumerate(STARTS):
        a, c, rel = fitted[i], at_epoch[i], ratio[i]
        rows.append(dict(case=case, dt_mf=dt, start_mf=start, common_epoch_mf=EPOCH,
                         omega_q_real=omega_q.real, omega_q_imag=omega_q.imag,
                         fit_real=a.real, fit_imag=a.imag, common_real=c.real, common_imag=c.imag,
                         common_abs=abs(c), common_phase_unwrapped_deg=phase[i],
                         ratio_to_fit16_real=rel.real, ratio_to_fit16_imag=rel.imag,
                         ratio_to_fit16_abs=abs(rel), phase_relative_to_fit16_deg=phase[i] - phase[ref_index]))
    return fitted, rows


def projected(w, b, design, scale):
    """Candidate-only effect, four-mode leakage/combined rejection and excised-sector control."""
    q = w[:, 22:24]
    basis, information = basis_and_info(w[:, design], q)
    lambda_q = scale**2 * (b @ information @ b)
    linear = w[:, 24] - q @ b
    means = scale * (basis.T @ np.column_stack((linear, w[:, 24], w[:, 26])))
    noncentral = np.sum(means**2, axis=0)
    p_q, p_linear, p_combined, p_no4 = ncx2.sf(CUT, 2, np.r_[lambda_q, noncentral])
    return dict(lambda_q=lambda_q, p_q=p_q, lambda_four_linear=noncentral[0], p_four_linear=p_linear,
                lambda_four_plus_q=noncentral[1], p_four_plus_q=p_combined,
                lambda_no4=noncentral[2], p_no4=p_no4), basis


def make_hybrid(w, b, projection, scale, cell):
    """Reinsert at the fitted phase, directly into the restored angular background."""
    base = w[:, 26] + w[:, 28]
    q = w[:, 22:24] @ b
    e, u, mixed = (scale * projection.T @ np.column_stack((base, q, base + q))).T
    np.testing.assert_allclose(mixed, e + u, rtol=1e-8, atol=1e-10)
    le, lq, lm = e @ e, u @ u, mixed @ mixed
    p_base, p_mix = ncx2.sf(CUT, 2, [le, lm])
    return dict(**cell, lambda_baseline=le, lambda_target=lq, signed_cross=2 * (e @ u),
                lambda_native_mix=lm, p_baseline=p_base, p_native_mix=p_mix,
                baseline_minus_mix_pp=100 * (p_base - p_mix), native_below_baseline=int(lm < le))


def model_grid(paths):
    # Import after main isolates the plotting-library cache used by the original analysis.
    from experiment import Instrument

    networks, backgrounds, excitations, hybrids = [], [], [], []
    for dt in STEPS:
        ins = Instrument(dt)
        for path in paths:
            case = path.stem.split("_")[1]
            with np.load(path) as extract:
                data = dict(extract)
            amps, fits = source_fits(data, ins.t, case, dt)
            excitations.extend(fits)
            for i, start in enumerate(STARTS):
                for sky in (0, 1):
                    for inclination in (60, 90):
                        cell = dict(case=case, start_mf=start, sky=sky, inclination_deg=inclination)
                        cols, b, tau = right_side(data, ins.t, start, np.deg2rad(inclination), sky,
                                                 include_linear44=(dt == 0.5))
                        np.testing.assert_allclose(b, [amps[i].real, amps[i].imag], rtol=5e-12, atol=2e-14)
                        complete = {}
                        for mask, position, indices in ins.masks(tau):
                            if (mask, position) not in MASKS:
                                continue
                            w = ins.whiten_channels(cols, indices)
                            q_norm2 = np.sum((w[:, 22:24] @ b)**2)
                            if mask == "none":
                                scale = REFERENCE_SNR / np.linalg.norm(w[:, 25])
                                full_q_norm2 = q_norm2
                            is_late_190 = (mask, position) == ("190s", 3.0)
                            run_all = dt == 0.5 and (mask == "none" or is_late_190)
                            for name in DESIGNS if run_all else TANGENTS:
                                values, basis = projected(w, b, DESIGNS[name], scale)
                                if mask == "none":
                                    complete[name] = values
                                full = complete[name]
                                retained = values["lambda_q"] / full["lambda_q"]
                                if not (-1e-8 < retained < 1 + 1e-8):
                                    raise ArithmeticError("Deletion increased target information")
                                if name in TANGENTS:
                                    # All four planted linear modes belong to these null models.
                                    np.testing.assert_allclose(values["lambda_q"], values["lambda_four_plus_q"],
                                                               rtol=2e-7, atol=1e-10)
                                    networks.append(dict(**cell, dt_mf=dt, family=TANGENTS[name],
                                        mask=mask, gap_start_tau=position, tau_q_mf=tau,
                                        removed_A=len(ins.t) - len(indices[0]), removed_E=len(ins.t) - len(indices[1]),
                                        full_nr_norm=REFERENCE_SNR / scale, scale_at_200=scale,
                                        retained_q=q_norm2 / full_q_norm2, retained_independent=retained,
                                        independent_fraction_no_gap=full["lambda_q"] / (full_q_norm2 * scale**2),
                                        controlled_lambda_at_200=values["lambda_q"], controlled_power_at_200=values["p_q"],
                                        no4_lambda_at_200=values["lambda_no4"], no4_false_at_200=values["p_no4"]))
                                if run_all and is_late_190:
                                    row = dict(**cell, nuisance=name, dt_mf=dt, gap_start_tau=position,
                                               full_nr_norm=REFERENCE_SNR / scale, scale_at_200=scale,
                                               isolated_lambda_full=scale**2 * full_q_norm2,
                                               isolated_lambda_190s=scale**2 * q_norm2,
                                               independent_fraction_no_gap=full["lambda_q"] / (full_q_norm2 * scale**2),
                                               retained_own_full=retained)
                                    for k in values:
                                        row[k + "_full"] = full[k]
                                        row[k + "_190s"] = values[k]
                                    backgrounds.append(row)
                                if dt == 0.5 and name == "nine_tangent" and mask == "tau":
                                    hybrids.append(make_hybrid(w, b, basis, scale, cell))
            print(f"Finished ExtCCE {case} at delta_t={dt} M_f", flush=True)
    if tuple(map(len, (networks, backgrounds, excitations, hybrids))) != (2400, 840, 60, 120):
        raise ValueError("Incomplete diagnostic grid")
    return networks, backgrounds, excitations, hybrids


def check_archived_grids(network, hybrids):
    """Ensure gross sorting, channel conventions and analytic powers agree with the archived cells."""
    def key(row):
        return (row["case"], int(row["start_mf"]), int(row["sky"]), int(row["inclination_deg"]),
                row["family"], row["mask"], float(row["gap_start_tau"]))

    archived = {key(row): row for row in csv_rows("network.csv") if row["level"] == "high"}
    diffs = defaultdict(float)
    checked = 0
    for row in network:
        if row["dt_mf"] != 0.5:
            continue
        target = archived[key(row)]
        for field in ("retained_q", "retained_independent", "controlled_power_at_200", "no4_false_at_200"):
            diffs[field] = max(diffs[field], abs(row[field] - float(target[field])))
        checked += 1
    ref_hybrids = {key(row)[:4]: row for row in csv_rows("coherent_cells.csv")
                   if (row["family"], row["mask"], row["construction"]) == ("extended", "tau", "angular_reinjection")}
    for row in hybrids:
        target = ref_hybrids[fields(row, CELL)]
        for new, old in (("p_baseline", "p_baseline"), ("p_native_mix", "p_mix_native")):
            diffs[new] = max(diffs[new], abs(row[new] - float(target[old])))
    if checked != 1200 or len(ref_hybrids) != 120 or max(diffs.values()) > 1e-7:
        raise ValueError(f"Mismatch in archive cross-check: {dict(diffs)}")
    return dict(network_rows=checked, coherent_rows=len(hybrids), maximum_absolute_errors=dict(diffs))


def summarize_backgrounds(rows):
    result = {}
    for name in DESIGNS:
        group = [r for r in rows if r["nuisance"] == name]
        d = {k: distribution(group, k) for k in ("retained_own_full", "independent_fraction_no_gap",
              "lambda_q_full", "lambda_q_190s", "p_q_full", "p_q_190s",
              "p_four_linear_full", "p_four_linear_190s", "p_four_plus_q_full", "p_four_plus_q_190s")}
        result[name] = dict(n_cells=len(group), **d, n_p_q_full_ge_80pct=count_high_power(group, "p_q_full"),
                            n_p_q_190s_ge_80pct=count_high_power(group, "p_q_190s"))
    # The designs are nested along each fixed-frequency or tangent augmentation, but four_tangent
    # and nine_fixed are different, non-nested extensions of four_fixed.
    by_cell = defaultdict(dict)
    for r in rows:
        by_cell[fields(r, CELL)][r["nuisance"]] = r
    for group in by_cell.values():
        for order in (("offsets_only", "440_fixed", "440_441_fixed", "four_fixed", "nine_fixed", "nine_tangent"),
                      ("four_fixed", "four_tangent", "nine_tangent")):
            for k in ("lambda_q_full", "lambda_q_190s"):
                vector = np.array([group[name][k] for name in order])
                if np.any(np.diff(vector) > 1e-8 * (1 + vector[:-1])):
                    raise ValueError("Adding nuisance directions increased absolute target information")
    return result


def summarize_sources(network, excitations, cases):
    rows, pooled = [], {}
    for dt in STEPS:
        selected = [r for r in network if r["dt_mf"] == dt and r["family"] == "extended"]
        late = [r for r in selected if (r["mask"], r["gap_start_tau"]) == ("190s", 3.0)]
        source_rows = []
        for case in cases:
            subset = [r for r in late if r["case"] == case]
            others = [r for r in late if r["case"] != case]
            fs = [r for r in excitations if r["case"] == case and r["dt_mf"] == dt]
            amp = [r["common_abs"] for r in fs]
            med = distribution(subset, "retained_independent")
            row = dict(case=case, dt_mf=dt, within_n=len(subset), leave_one_source_out_n=len(others),
                       max_min_common_excitation_abs=max(amp) / min(amp),
                       unwrapped_phase_span_deg=float(np.ptp([r["common_phase_unwrapped_deg"] for r in fs])),
                       median_retained_q_190s=distribution(subset, "retained_q")["median"],
                       **{"retained_independent_190s_" + k: v for k, v in med.items()},
                       leave_one_source_out_190s_median=distribution(others, "retained_independent")["median"])
            for mask in ("none", "tau", "190s"):
                block = [r for r in selected if r["case"] == case and r["mask"] == mask
                         and (mask == "none" or r["gap_start_tau"] == 3)]
                row[mask + "_median_power"] = distribution(block, "controlled_power_at_200")["median"]
                row[mask + "_power_ge_80pct_n"] = count_high_power(block, "controlled_power_at_200")
                row[mask + "_no4_median_rejection"] = distribution(block, "no4_false_at_200")["median"]
                row[mask + "_no4_rejection_gt_5pct_n"] = count_above(block, "no4_false_at_200")
            source_rows.append(row)
        rows.extend(source_rows)
        extremal_amp = max(source_rows, key=lambda r: r["max_min_common_excitation_abs"])
        extremal_phase = max(source_rows, key=lambda r: r["unwrapped_phase_span_deg"])
        pooled[str(dt)] = dict(n_sources=len(cases), n_cells=len(late), each_source_cells=12,
            pooled_190s_retention=distribution(late, "retained_independent"),
            distribution_of_source_medians=distribution(source_rows, "retained_independent_190s_median"),
            distribution_of_leave_one_source_out_medians=distribution(source_rows, "leave_one_source_out_190s_median"),
            largest_modulus_ratio=dict(case=extremal_amp["case"], value=extremal_amp["max_min_common_excitation_abs"]),
            largest_phase_span_deg=dict(case=extremal_phase["case"], value=extremal_phase["unwrapped_phase_span_deg"]))
        for start in STARTS:
            block = [r for r in late if r["start_mf"] == start]
            pooled[str(dt)][f"fit_start_{start}_retention"] = distribution(block, "retained_independent")
    return rows, pooled


def summarize_grids(network, cases):
    grids, cadences, sweeps = {}, {}, {}
    indexed = defaultdict(dict)
    for row in network:
        indexed[fields(row, NETWORK_CELL)][row["dt_mf"]] = row
    if len(indexed) != 1200 or any(len(pair) != 2 for pair in indexed.values()):
        raise ValueError("Sampling grids failed to pair")
    for family in TANGENTS.values():
        for mask, pos in MASKS:
            label = f"{family}_{mask}_{pos:g}"
            groups = {dt: [r for r in network if (r["dt_mf"], r["family"], r["mask"], r["gap_start_tau"])
                           == (dt, family, mask, pos)] for dt in STEPS}
            grids[label] = {}
            for dt, group in groups.items():
                grids[label][str(dt)] = dict(n_cells=len(group),
                    **{k: distribution(group, k) for k in ("retained_q", "retained_independent",
                       "controlled_power_at_200", "no4_false_at_200")},
                    n_power_ge_80pct=count_high_power(group, "controlled_power_at_200"),
                    n_no4_rejection_gt_5pct=count_above(group, "no4_false_at_200"),
                    n_independent_below_isolated=sum(bool(r["retained_independent"] < r["retained_q"]) for r in group))
            comparisons = []
            for r in groups[0.5]:
                s = indexed[fields(r, NETWORK_CELL)][0.25]
                coarse, fine = r["no4_false_at_200"], s["no4_false_at_200"]
                comparisons.append(dict(zip(CELL, fields(r, CELL), strict=True),
                    coarse_no4_p=coarse, fine_no4_p=fine, no4_change_pp=100 * (fine - coarse),
                    threshold_change=int(fine > .05) - int(coarse > .05),
                    change_retained_independent=s["retained_independent"] - r["retained_independent"]))
            by_source = {}
            for case in cases:
                sub = [r for r in comparisons if r["case"] == case]
                by_source[case] = dict(coarse_gt_5pct=sum(bool(r["coarse_no4_p"] > .05) for r in sub),
                    fine_gt_5pct=sum(bool(r["fine_no4_p"] > .05) for r in sub),
                    up=sum(r["threshold_change"] > 0 for r in sub), down=sum(r["threshold_change"] < 0 for r in sub))
            changes = [r for r in comparisons if r["threshold_change"]]
            cadences[label] = dict(n_cells=len(comparisons), n_threshold_changed=len(changes),
                up=sum(r["threshold_change"] > 0 for r in comparisons),
                down=sum(r["threshold_change"] < 0 for r in comparisons), by_source=by_source,
                paired_change_retained_independent=distribution(comparisons, "change_retained_independent"),
                paired_change_no4_pp=distribution(comparisons, "no4_change_pp"),
                three_largest_threshold_crossings=sorted(changes, key=lambda r: -abs(r["no4_change_pp"]))[:3])
        sweeps[family] = {}
        for dt in STEPS:
            triples = defaultdict(dict)
            for r in network:
                if (r["dt_mf"], r["family"], r["mask"]) == (dt, family, "190s"):
                    triples[fields(r, CELL)][r["gap_start_tau"]] = r["retained_independent"]
            winners, ties = Counter(), 0
            for triple in triples.values():
                low = min(triple.values())
                best = [p for p, val in triple.items() if abs(val - low) < 1e-12]
                if len(best) == 1:
                    winners[best[0]] += 1
                else:
                    ties += 1
            sweeps[family][str(dt)] = dict(n_cells=len(triples), tied_minima=ties,
                median_retention_by_gap_start_tau={str(p): quantiles([t[p] for t in triples.values()])["median"]
                                                   for p in (0.5, 1.5, 3.0)},
                lowest_retention_count_by_gap_start_tau={str(p): winners[p] for p in (0.5, 1.5, 3.0)})
    return grids, cadences, sweeps


def archived_calibration():
    """Keep the original integer counts with their trial sizes and random seed."""
    counts = []
    for row in csv_rows("search.csv"):
        item = {k: row[k] for k in ("case", "family", "mask")}
        for k in ("seed", "n_train", "n_test", "calibrated_null_count", "controlled_count", "angular_null_count"):
            item[k] = int(row[k])
        item["threshold"] = float(row["threshold"])
        counts.append(item)
    return dict(source="search.csv", rows=counts,
                fixed_design_noise_controls_source="network_checks.json",
                fixed_design_noise_controls=json.loads((RESULTS / "network_checks.json").read_text("utf-8"))["noise_mc"],
                paired_coherent_search_raw_counts_source="coherent_search.csv")


def write_outputs(tables, summary):
    # Stage the complete validated set before replacing any previous diagnostic products.
    with tempfile.TemporaryDirectory(dir=RESULTS, prefix="model_diagnostics_") as directory:
        stage = Path(directory)
        for name, rows in tables.items():
            with (stage / ("model_diagnostics_" + name + ".csv")).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
        (stage / "model_diagnostics_summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for path in sorted(stage.iterdir()):
            path.replace(RESULTS / path.name)


def main():
    paths = sorted(DATA.glob("ext_*_high.npz"))
    cases = [p.stem.split("_")[1] for p in paths]
    if len(set(cases)) != 10:
        raise ValueError("Expected ten unique high-resolution ExtCCE source extracts")
    with tempfile.TemporaryDirectory(prefix="ringdown_model_mpl_") as directory:
        os.environ["MPLCONFIGDIR"] = directory
        network, backgrounds, excitations, hybrids = model_grid(paths)
    validation = check_archived_grids(network, hybrids)
    sources, source_summary = summarize_sources(network, excitations, cases)
    grids, cadence, positions = summarize_grids(network, cases)
    weaker = [r for r in hybrids if r["native_below_baseline"]]
    summary = dict(
        settings=dict(sources=cases, fit_starts_mf=STARTS, common_epoch_after_h22_peak_mf=EPOCH,
            fit_window_mf="[start,start+96)", sample_steps_mf=STEPS, sky_indices=[0, 1], inclinations_deg=[60, 90],
            threshold_alpha=ALPHA, threshold_chi2_df2=float(CUT), full_unmodified_nr_snr=REFERENCE_SNR,
            probability="Analytic noncentral chi-squared tail, fixed design and common brightness over masks.",
            power_q="Injected quadratic in the specified nuisance span, with no out-of-family residual.",
            power_four_plus_q="Rejection for the actual four-linear-plus-quadratic mean, including leakage in reduced fits.",
            fit_reference="C_s(16)=C_s(s)*exp[-i*omega_Q*(16-s)]; complex ratios divide by C_16(16).",
            retention="Each nuisance design uses its own full-data projected quadratic noncentrality.",
            source_grouping="12 configurations per waveform; descriptive medians, no population weighting or confidence level.",
            cadence="Each cadence recomputes source fits, covariance, samples, mask indices and the full-NR SNR scale.",
            runtime_provenance="REFERENCE_ENVIRONMENT.json for the release; RUN_ENVIRONMENT.json for a full local rerun."),
        validation_against_original_cells=validation,
        background_ladder=summarize_backgrounds(backgrounds),
        source_grouping_and_fit_stability=source_summary,
        grids=grids, paired_cadence=cadence, shared_190s_position_sweep=positions,
        hybrid_extended_one_tau=dict(n_cells=len(hybrids), n_native_below_baseline=len(weaker),
            n_weaker_by_source={case: sum(r["case"] == case for r in weaker) for case in cases},
            probability_drop_percentage_points=distribution(weaker, "baseline_minus_mix_pp")),
        original_calibration_counts=archived_calibration(),
    )
    write_outputs(dict(backgrounds=backgrounds, network=network, excitations=excitations,
                       sources=sources, hybrid=hybrids), summary)
    print("Validated and wrote 840 paired nuisance comparisons, 2400 network cells, "
          "60 fits, 20 source summaries and 120 coherent comparisons.", flush=True)


if __name__ == "__main__":
    main()
