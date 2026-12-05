"""Cross-predict an untouched ExtCCE spherical h44 on a held-out time interval.

Run with Python 3.12, NumPy and SciPy. All inputs are included in data/.
The optional prepare_sector_holdout.py reproduces the extra Kerr frequencies,
mass ratios and lower-resolution extracts. All amplitudes refer to u=16 M_f
after the independent |h22| maximum. Each raw harmonic is scaled to r h/M_f.
"""
import argparse
import csv
import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.linalg import lstsq
from scipy.optimize import differential_evolution, minimize

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
EPOCH = 16.0
CALIBRATION = (16, 48)
PARENT = ("220", "221", "222", "offset")
L1 = ("440", "441", "offset")
L2 = L1 + ("442",)
MIX = L2 + ("540",)
BACKGROUNDS = {"440_441": L1, "440_441_442": L2, "440_441_442_540": MIX}
WINDOWS = {"forward": (12, 28, 28, 44), "reverse": (28, 44, 12, 28),
           "shifted_forward": (16, 32, 32, 48), "shifted_reverse": (32, 48, 16, 32),
           "buffered_forward": (12, 28, 32, 48)}
OMEGA_BOUNDS = (0.4, 2.0)
DECAY_BOUNDS = (0.025, 0.65)
PLANTED = 0.15 * np.exp(0.20j)
DETUNING = 0.060 - 0.025j


@dataclass
class Source:
    case: str
    level: str
    q: int
    spin: float
    t: np.ndarray
    h22: np.ndarray
    h44: np.ndarray
    poles: dict

    def design(self, times, modes):
        frequencies = np.array([self.poles[mode] for mode in modes])
        return np.exp(-1j * (self.t[times, None] - EPOCH) * frequencies)

    def window(self, start, stop):
        indices = np.flatnonzero((self.t >= start) & (self.t < stop))
        if len(indices) != 8 * (stop - start):
            raise ValueError("Expected uniform 1/8-M_f samples on a half-open time window")
        return indices


def read_sources():
    records = json.loads((DATA / "sector_holdout_inputs.json").read_text(encoding="utf-8"))["records"]
    sources = {}
    with np.load(DATA / "sector_holdout_lower.npz") as extra:
        for row in records:
            case, level = row["case"], row["resolution"]
            path = DATA / "extcce" / f"ext_{case}_{level}.npz"
            if path.is_file():
                with np.load(path) as f:
                    modes = [tuple(x) for x in f["modes"]]
                    t, h = f["t"], f["h"]
                    h22, h44 = h[:, modes.index((2, 2))], h[:, modes.index((4, 4))]
                    omega = f["omega"][[0, 1, 4, 2, 3]]
                    if float(f["spin"]) != row["spin"] or float(f["remnant"]) != row["remnant"]:
                        raise ValueError(f"Extract metadata mismatch: {case} {level}")
            else:
                if level != "lower":
                    raise FileNotFoundError(path)
                t = extra["t"]
                h22, h44, omega = [extra[case + "_" + key] for key in ("h22", "h44", "omega")]
            poles = dict(zip(("220", "221", "222", "440", "441"), omega, strict=True))
            poles.update({name: complex(*value) for name, value in row["omega_extra"].items()})
            poles.update(offset=0j, Q=2 * poles["220"])
            factor = row["mass_scale"] / row["remnant"]
            if abs(row["q_reference"] - row["q_family"]) > 0.001:
                raise ValueError("Unrecognized mass-ratio family")
            sources[case, level] = Source(case, level, row["q_family"], row["spin"],
                                           t, h22 * factor, h44 * factor, poles)
    cases = sorted({case for case, _ in sources})
    if len(cases) != 10 or len(sources) != 2 * len(cases):
        raise ValueError("The two resolutions of all ten sources are required")
    return cases, sources


def fit(design, signal):
    norms = np.linalg.norm(design, axis=0)
    scaled = design / norms
    values, _, rank, singular = np.linalg.lstsq(scaled, signal, rcond=None)
    if rank != len(norms):
        raise ArithmeticError("Rank-deficient complex least-squares design")
    return values / norms, float(singular[0] / singular[-1])


def calibrate(source):
    """Only the externally selected donor cases will enter a target's constant."""
    indices = source.window(*CALIBRATION)
    parent = fit(source.design(indices, PARENT), source.h22[indices])[0][0]
    coeff, condition = fit(source.design(indices, MIX + ("Q",)), source.h44[indices])
    return coeff[-1] / parent**2, parent, coeff[-1], condition


def donor_cases(case, fold, cases, sources):
    q = sources[case, "high"].q
    if fold == "source":
        return [other for other in cases if other != case]
    if fold == "mass_ratio":
        return [other for other in cases if sources[other, "high"].q != q]
    raise KeyError(fold)


def relative_error(signal, estimate):
    return float(np.linalg.norm(signal - estimate) / np.linalg.norm(signal))


def fit_fixed(source, background, train, test, amplitude):
    """Fit the linear nuisance only on training samples with a fixed addend."""
    tr = source.design(train, background)
    te = source.design(test, background)
    qtr = source.design(train, ("Q",))[:, 0]
    qte = source.design(test, ("Q",))[:, 0]
    beta, condition = fit(tr, source.h44[train] - qtr * amplitude)
    return (relative_error(source.h44[train], tr @ beta + qtr * amplitude),
            relative_error(source.h44[test], te @ beta + qte * amplitude), condition)


def free_pole(source, background, train, test):
    """Fit one further complex frequency, damping and complex amplitude on training data."""
    tr, te = source.design(train, background), source.design(test, background)
    unitary, _ = np.linalg.qr(tr / np.linalg.norm(tr, axis=0), mode="reduced")
    residual = source.h44[train] - unitary @ (unitary.conj().T @ source.h44[train])
    norm_res = np.linalg.norm(residual)
    unit_res = residual / norm_res
    times = source.t[train] - EPOCH

    def cost(parameters):
        freq, decay = parameters
        v = np.exp((-1j * freq - decay) * times)
        w = v - unitary @ (unitary.conj().T @ v)
        norm = np.linalg.norm(w)
        if norm < 1e-10 * np.linalg.norm(v):
            return 1.0
        # Explicit residual avoids cancellation when the trial fit is very good.
        direction = w / norm
        delta = unit_res - direction * np.vdot(direction, unit_res)
        return float(np.vdot(delta, delta).real)

    # Fixed 9 by 7 grid plus the candidate and the two alternative Kerr poles.
    seeds = [(f, g) for f in np.linspace(*OMEGA_BOUNDS, 9) for g in np.linspace(*DECAY_BOUNDS, 7)]
    for name in ("Q", "442", "540"):
        z = source.poles[name]
        if OMEGA_BOUNDS[0] <= z.real <= OMEGA_BOUNDS[1] and DECAY_BOUNDS[0] <= -z.imag <= DECAY_BOUNDS[1]:
            seeds.append((z.real, -z.imag))
    ranked = sorted((cost(p), tuple(p)) for p in seeds)
    best_cost, best = ranked[0]
    starts = []
    for _, p in ranked:
        if all(np.hypot(p[0]-s[0], 2*(p[1]-s[1])) >= 0.15 for s in starts):
            starts.append(p)
            if len(starts) == 4:
                break
    for p in starts:
        local = minimize(cost, p, method="Nelder-Mead", bounds=(OMEGA_BOUNDS, DECAY_BOUNDS),
                         options={"maxiter": 300, "xatol": 3e-8, "fatol": 1e-12})
        if local.fun < best_cost:
            best_cost, best = local.fun, local.x
    freq, decay = best
    freq_fit = freq - 1j * decay
    full = np.column_stack((tr, np.exp(-1j * (source.t[train] - EPOCH) * freq_fit)))
    validation = np.column_stack((te, np.exp(-1j * (source.t[test] - EPOCH) * freq_fit)))
    coeff, condition = fit(full, source.h44[train])
    return (relative_error(source.h44[train], full @ coeff),
            relative_error(source.h44[test], validation @ coeff), float(freq), float(decay), condition)


def competitors(source, background, train, test):
    linear_train, linear_test, linear_cond = fit_fixed(source, background, train, test, 0j)
    tr = source.design(train, background + ("Q",))
    te = source.design(test, background + ("Q",))
    coeff, free_cond = fit(tr, source.h44[train])
    pole_train, pole_test, freq, decay, pole_cond = free_pole(source, background, train, test)
    return {"train_linear": linear_train, "valid_linear": linear_test,
            "train_free_q": relative_error(source.h44[train], tr @ coeff),
            "valid_free_q": relative_error(source.h44[test], te @ coeff),
            "free_q_re": coeff[-1].real, "free_q_im": coeff[-1].imag,
            "train_free_pole": pole_train, "valid_free_pole": pole_test,
            "free_pole_frequency": freq, "free_pole_decay": decay,
            "condition_linear": linear_cond, "condition_free_q": free_cond, "condition_free_pole": pole_cond}


def resolution_difference(high, low, train, test):
    """Fix only a common azimuth using h22 in the target's training window."""
    if not np.array_equal(high.t, low.t):
        raise ValueError("Unmatched independently peak-centered clocks")
    phase = np.angle(np.vdot(low.h22[train], high.h22[train]))
    return relative_error(high.h44[test], np.exp(2j * phase) * low.h44[test])


def score_nr(cases, sources):
    calibration = {key: calibrate(src) for key, src in sources.items()}
    rows = []
    for case in cases:
        for level in ("high", "lower"):
            source = sources[case, level]
            for label, (a, b, c, d) in WINDOWS.items():
                train, test = source.window(a, b), source.window(c, d)
                if len(np.intersect1d(train, test)):
                    raise ValueError("Training and validation windows overlap")
                parent = fit(source.design(train, PARENT), source.h22[train])[0][0]
                between = resolution_difference(sources[case, "high"], sources[case, "lower"], train, test)
                for family, background in BACKGROUNDS.items():
                    rival = competitors(source, background, train, test)
                    for donor_level in ("high", "lower"):
                        for fold in ("source", "mass_ratio"):
                            refs = donor_cases(case, fold, cases, sources)
                            if case in refs or not refs:
                                raise ValueError("The target source entered calibration")
                            coupling = np.mean([calibration[ref, donor_level][0] for ref in refs])
                            fixed = coupling * parent**2
                            train_err, test_err, _ = fit_fixed(source, background, train, test, fixed)
                            _, flipped, _ = fit_fixed(source, background, train, test, -fixed)
                            rows.append({"case": case, "q": source.q, "spin": source.spin,
                                         "resolution": level, "donor_resolution": donor_level, "holdout": fold,
                                         "donor_cases": "|".join(refs), "n_donors": len(refs),
                                         "split": label, "train_start": a, "train_stop": b,
                                         "valid_start": c, "valid_stop": d, "n_valid": len(test),
                                         "background": family, "parent_re": parent.real, "parent_im": parent.imag,
                                         "coupling_re": coupling.real, "coupling_im": coupling.imag,
                                         "predicted_q_re": fixed.real, "predicted_q_im": fixed.imag,
                                         "train_fixed_q": train_err, "valid_fixed_q": test_err,
                                         "valid_flipped_q": flipped, "valid_h44_norm": np.linalg.norm(source.h44[test]),
                                         "valid_high_lower_difference": between, **rival,
                                         "gain_vs_linear": 1 - (test_err / rival["valid_linear"])**2,
                                         "gain_vs_free_pole": 1 - (test_err / rival["valid_free_pole"])**2,
                                         "gain_vs_free_q": 1 - (test_err / rival["valid_free_q"])**2})
    return rows, calibration


def synthetic_source(source, parent, kind):
    """Only the true h22 fundamental amplitude and the Kerr metadata come from NR."""
    # Independent phase draws give source-specific linear backgrounds. The
    # three counterfactuals for a given case share exactly the same background.
    rng = np.random.default_rng(86201 + int(source.case))
    phases = np.exp(2j * np.pi * rng.random(6))
    scale = abs(parent)
    parent_coeff = np.r_[parent, scale * np.array([0.12, 0.035, 0.006]) * phases[:3]]
    linear_coeff = scale * np.r_[0.060 * phases[3], 0.035 * phases[4], 0.0010, 0.025 * phases[5]]
    indices = np.arange(len(source.t))
    h22 = source.design(indices, PARENT) @ parent_coeff
    h44 = source.design(indices, L2) @ linear_coeff
    if kind != "linear_only":
        pole = source.poles["Q"] + (DETUNING if kind == "detuned" else 0j)
        h44 += PLANTED * parent**2 * np.exp(-1j * (source.t - EPOCH) * pole)
    return replace(source, h22=h22, h44=h44)


def controls(cases, sources, nr_cal):
    rows = []
    for kind in ("linear_only", "planted", "detuned"):
        synth = {case: synthetic_source(sources[case, "high"], nr_cal[case, "high"][1], kind) for case in cases}
        cal = {case: calibrate(src)[0] for case, src in synth.items()}
        for case, src in synth.items():
            for split in ("forward", "reverse"):
                a, b, c, d = WINDOWS[split]
                train, test = src.window(a, b), src.window(c, d)
                parent = fit(src.design(train, PARENT), src.h22[train])[0][0]
                # The free-pole comparator has no identified frequency on an exact linear-only null.
                linear = fit_fixed(src, L2, train, test, 0j)[1]
                any_error = free_pole(src, L2, train, test)[1] if kind != "linear_only" else None
                for fold in ("source", "mass_ratio"):
                    others = donor_cases(case, fold, cases, sources)
                    kappa = np.mean([cal[i] for i in others])
                    actual_kappa = 0j if kind == "linear_only" else PLANTED
                    fixed = fit_fixed(src, L2, train, test, kappa * parent**2)[1]
                    frozen = np.mean([nr_cal[i, "high"][0] for i in others])
                    fixed_nr = fit_fixed(src, L2, train, test, frozen * parent**2)[1]
                    if kind in ("linear_only", "planted") and (abs(kappa-actual_kappa) > 1e-10 or fixed > 1e-9):
                        raise ArithmeticError(f"Known-truth recovery failed on {case} {kind}")
                    rows.append({"kind": kind, "case": case, "q": src.q, "split": split, "holdout": fold,
                                 "donor_cases": "|".join(others), "coupling_re": kappa.real, "coupling_im": kappa.imag,
                                 "valid_linear": linear, "valid_fixed_q": fixed, "valid_free_pole": any_error,
                                 "valid_frozen_nr_coupling": fixed_nr,
                                 "gain_vs_linear": 1-(fixed/linear)**2 if kind != "linear_only" else None})
    return rows


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def describe(rows):
    def values(key):
        return np.array([r[key] for r in rows])
    gain = values("gain_vs_linear")
    err = values("valid_fixed_q")
    return {"sources": len(rows), "better_than_linear": int(np.sum(gain > 0)),
            "better_than_free_pole": int(np.sum(values("gain_vs_free_pole") > 0)),
            "better_than_free_q": int(np.sum(values("gain_vs_free_q") > 0)),
            "better_than_flipped": int(np.sum(err < values("valid_flipped_q"))),
            "rms_improvement_above_resolution_difference":
                int(np.sum(values("valid_linear") - err > values("valid_high_lower_difference"))),
            "gain_vs_linear_min_median_max": [float(np.min(gain)), float(np.median(gain)), float(np.max(gain))],
            "median_gain_vs_free_pole": float(np.median(values("gain_vs_free_pole"))),
            "median_errors_linear_fixed_free_q_free_pole": [float(np.median(values(k))) for k in
                ("valid_linear", "valid_fixed_q", "valid_free_q", "valid_free_pole")],
            "worse_than_linear": [r["case"] for r in rows if r["gain_vs_linear"] < 0]}


def primary_table(rows, cases):
    selected = {(r["case"], r["holdout"]): r for r in rows
                if r["resolution"] == r["donor_resolution"] == "high"
                and r["background"] == "440_441_442" and r["split"] == "forward"}
    out = []
    for case in cases:
        one, group = selected[case, "source"], selected[case, "mass_ratio"]
        out.append({"case": case, "q": one["q"], "spin": one["spin"], "valid_linear": one["valid_linear"],
                    "valid_source_fixed": one["valid_fixed_q"], "valid_group_fixed": group["valid_fixed_q"],
                    "valid_free_q": one["valid_free_q"], "valid_free_pole": one["valid_free_pole"],
                    "source_gain_vs_linear": one["gain_vs_linear"], "group_gain_vs_linear": group["gain_vs_linear"],
                    "source_gain_vs_free_pole": one["gain_vs_free_pole"], "group_gain_vs_free_pole": group["gain_vs_free_pole"],
                    "valid_high_lower_difference": one["valid_high_lower_difference"]})
    return out


def audit_primary(cases, data, primary):
    """Rebuild forward predictions with real pivoted QR and a second free-pole optimizer."""
    def real_qr(matrix, values):
        real = np.block([[matrix.real, -matrix.imag], [matrix.imag, matrix.real]])
        answer = lstsq(real, np.r_[values.real, values.imag], lapack_driver="gelsy")[0]
        return answer[:matrix.shape[1]] + 1j * answer[matrix.shape[1]:]

    ratios = {}
    for case in cases:
        source = data[case, "high"]
        ii = source.window(*CALIBRATION)
        a = real_qr(source.design(ii, PARENT), source.h22[ii])[0]
        b = real_qr(source.design(ii, MIX + ("Q",)), source.h44[ii])[-1]
        ratios[case] = b / a**2
    fixed_errors, pole_errors = [], []
    alternate_wins = [0, 0]
    for ref in primary:
        source = data[ref["case"], "high"]
        tr, te = source.window(12, 28), source.window(28, 44)
        parent = real_qr(source.design(tr, PARENT), source.h22[tr])[0]
        background, valid = source.design(tr, L2), source.design(te, L2)
        qtr, qte = source.design(tr, ("Q",))[:, 0], source.design(te, ("Q",))[:, 0]
        for fold in ("source", "mass_ratio"):
            donors = donor_cases(source.case, fold, cases, data)
            child = np.mean([ratios[i] for i in donors]) * parent**2
            beta = real_qr(background, source.h44[tr] - qtr*child)
            e = relative_error(source.h44[te], valid @ beta + qte*child)
            expected = ref["valid_source_fixed" if fold == "source" else "valid_group_fixed"]
            fixed_errors.append(abs(e - expected))
        # Direct least squares at every trial, no projection, grid starts or fit
        # from the primary optimizer. Only training samples enter the objective.
        def pole_column(index, p):
            return np.exp((-1j*p[0] - p[1]) * (source.t[index] - 12))
        def training_loss(p):
            matrix = np.column_stack((background, pole_column(tr, p)))
            beta = np.linalg.lstsq(matrix, source.h44[tr], rcond=None)[0]
            return relative_error(source.h44[tr], matrix @ beta)
        fit_de = differential_evolution(training_loss, (OMEGA_BOUNDS, DECAY_BOUNDS),
                                        seed=33700 + int(source.case), popsize=10, maxiter=150,
                                        tol=1e-11, atol=1e-13, polish=True)
        pole = fit_de.x
        beta = real_qr(np.column_stack((background, pole_column(tr, pole))), source.h44[tr])
        e_pole = relative_error(source.h44[te], np.column_stack((valid, pole_column(te, pole))) @ beta)
        pole_errors.append(abs(e_pole - ref["valid_free_pole"]))
        alternate_wins[0] += int(ref["valid_source_fixed"] < e_pole)
        alternate_wins[1] += int(ref["valid_group_fixed"] < e_pole)
    if max(fixed_errors) > 1e-10 or max(pole_errors) > 1e-4:
        raise ArithmeticError(f"Primary solver audit disagrees: {max(fixed_errors)}, {max(pole_errors)}")
    return {"max_absolute_fixed_error_difference": max(fixed_errors),
            "max_absolute_free_pole_error_difference": max(pole_errors),
            "independent_free_pole_optimizer": "Direct complex least squares; seeded differential evolution; real QR evaluation.",
            "fixed_better_than_alternate_free_pole_source_group": alternate_wins}


def main(output):
    cases, data = read_sources()
    rows, cal = score_nr(cases, data)
    checks = controls(cases, data, cal)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "sector_holdout_scores.csv", rows)
    write_csv(output / "sector_holdout_controls.csv", checks)
    primary = primary_table(rows, cases)
    write_csv(output / "sector_holdout_primary.csv", primary)
    calibration_rows = []
    for (case, level), (ratio, parent, child, cond) in cal.items():
        calibration_rows.append(dict(case=case, resolution=level, q=data[case, level].q,
                                     spin=data[case, level].spin, parent_re=parent.real, parent_im=parent.imag,
                                     child_re=child.real, child_im=child.imag, ratio_re=ratio.real, ratio_im=ratio.imag,
                                     condition_unit_columns=cond))
    write_csv(output / "sector_holdout_calibration.csv", calibration_rows)
    groups = {}
    for row in rows:
        key = "|".join(row[k] for k in ("resolution", "donor_resolution", "holdout", "split", "background"))
        groups.setdefault(key, []).append(row)
    synthetic = {}
    for kind in ("linear_only", "planted", "detuned"):
        for fold in ("source", "mass_ratio"):
            for split in ("forward", "reverse"):
                selected = [r for r in checks if (r["kind"], r["holdout"], r["split"]) == (kind, fold, split)]
                null = kind == "linear_only"
                synthetic["|".join((kind, fold, split))] = {
                    "sources": len(selected),
                    "max_abs_recovered_assumed_q_coupling": max(abs(complex(r["coupling_re"], r["coupling_im"]))
                                                                for r in selected),
                    "max_abs_coupling_error": None if kind == "detuned" else max(
                        abs(complex(r["coupling_re"], r["coupling_im"]) - (0j if null else PLANTED)) for r in selected),
                    "max_fixed_q_error": max(r["valid_fixed_q"] for r in selected),
                    "frozen_nr_better_than_linear": sum(r["valid_frozen_nr_coupling"] < r["valid_linear"] for r in selected),
                    "better_than_linear": None if null else sum(r["gain_vs_linear"] > 0 for r in selected),
                    "median_gain_vs_linear": None if null else float(np.median([r["gain_vs_linear"] for r in selected])),
                    "free_pole_better_than_fixed": (sum(r["valid_free_pole"] < r["valid_fixed_q"] for r in selected)
                                                   if kind == "detuned" else None)}
    qc = invariance_check(data[cases[0], "high"])
    summary = {"source_count": len(cases), "q1_cases": [i for i in cases if data[i, "high"].q == 1],
               "q4_cases": [i for i in cases if data[i, "high"].q == 4],
               "real_rows": len(rows), "synthetic_rows": len(checks), "calibration_rows": len(calibration_rows),
               "unit": "r h_lm/M_f; u=(t-t_peak22)/M_f; common amplitude epoch u=16",
               "validation_error": "L2 norm of complex residual / L2 norm of raw held-out complex h44",
               "gain": "1 - (validation_error_fixed / validation_error_comparator)^2; positive favors fixed",
               "calibration_window": CALIBRATION, "windows": WINDOWS,
               "parent_modes_with_offset": PARENT, "donor_h44_modes_with_offset": MIX + ("Q",),
               "coupling": "Unweighted complex arithmetic mean of donor A_Q/A_220^2, each donor counted once.",
               "free_pole_bounds_frequency_decay": [OMEGA_BOUNDS, DECAY_BOUNDS],
               "free_pole_initialization": "9x7 rectangular grid plus Q,442,540; four separated starts; bounded Nelder-Mead.",
               "synthetic_plant_coupling_re_im": [PLANTED.real, PLANTED.imag],
               "synthetic_detuning_re_im": [DETUNING.real, DETUNING.imag],
               "ordered_group_keys": ["target_resolution", "donor_resolution", "holdout", "split", "background"],
               "groups": {key: describe(group) for key, group in groups.items()},
               "synthetic": synthetic, "invariance_checks": qc, "independent_primary_solvers": audit_primary(cases, data, primary)}
    (output / "sector_holdout_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Completed {len(rows)} paired NR comparisons and {len(checks)} synthetic checks for ten distinct numerical cases.")


def invariance_check(source):
    """Azimuth covariance of the coupling and direct-vs-constrained least squares."""
    phase = 0.348
    base = calibrate(source)[0]
    rotated = replace(source, h22=source.h22 * np.exp(2j*phase), h44=source.h44 * np.exp(4j*phase))
    phase_error = abs(calibrate(rotated)[0] - base)
    train, test = source.window(12, 28), source.window(28, 44)
    parent = fit(source.design(train, PARENT), source.h22[train])[0][0]
    b = (0.139-0.031j) * parent**2
    direct = fit_fixed(source, L2, train, test, b)[1]
    tr, te = source.design(train, L2), source.design(test, L2)
    qtr, qte = source.design(train, ("Q",))[:, 0], source.design(test, ("Q",))[:, 0]
    beta_raw = np.linalg.lstsq(tr, source.h44[train], rcond=None)[0]
    beta_q = np.linalg.lstsq(tr, qtr, rcond=None)[0]
    via_linearity = relative_error(source.h44[test], te @ beta_raw + b*(qte-te @ beta_q))
    # Translating the common reference epoch multiplies A_Q and A_220^2 by
    # identical factors. Refit both directly at a second epoch.
    idx = source.window(*CALIBRATION)
    def refit(modes, signal):
        omega = np.array([source.poles[m] for m in modes])
        return fit(np.exp(-1j * (source.t[idx,None] - 22.5) * omega), signal[idx])[0]
    ratio_other_epoch = refit(MIX + ("Q",), source.h44)[-1] / refit(PARENT, source.h22)[0]**2
    checks = {"azimuth_ratio_abs_error": float(phase_error), "amplitude_epoch_ratio_abs_error": float(abs(ratio_other_epoch-base)),
              "fixed_model_alternative_solve_abs_error": float(abs(direct-via_linearity))}
    if max(checks.values()) > 1e-10:
        raise ArithmeticError(f"Invariance check failed: {checks}")
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    main(parser.parse_args().output)
