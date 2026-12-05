"""Matched A/E network controls for a free linear (4,4,2) nuisance mode.

Run python -B repro/overtone442.py from the supplement root. The ordinary run
uses the bundled frequencies and needs only the standard offline dependencies.
"""
import argparse
import csv
import json
import os
import sys
from itertools import product
from pathlib import Path

sys.dont_write_bytecode = True
for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.stats import ncx2

from experiment import Instrument
from geometry import fit_design
from pilot import ALPHA, CRITICAL
from extended_checks import directional_fit
from tdi import modal_columns, right_side


HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
STEPS = (0.5, 0.25)
MASKS = ("tau", "190s")
MODELS = ("nine_original", "ten_same_injection", "ten_updated_injection", "ten_joint")
SNR = 200.0

# right_side supplies the original 28 columns. Append the two 442 amplitude
# columns (28,29) and the newly evaluated mass and spin tangents (30,31).
NINE = tuple(range(22))
TEN = (*NINE, 28, 29)
TEN_RECENTERED = (*range(10), 30, 31, *range(12, 22), 28, 29)
Q = slice(22, 24)
NR = 25
NO_M4 = 26


def frequency_inputs():
    with (DATA / "overtone442_frequencies.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    frequencies = {r["case"]: (float(r["spin"]), complex(float(r["omega_real"]), float(r["omega_imag"])),
                               complex(float(r["domega_real"]), float(r["domega_imag"]))) for r in rows}
    manifest = json.loads((DATA / "sector_holdout_inputs.json").read_text(encoding="utf-8"))
    sector = {r["case"]: r for r in manifest["records"] if r["resolution"] == "high"}
    if len(rows) != 10 or len(frequencies) != 10 or set(sector) != set(frequencies):
        raise ValueError("The 442 table must match all ten high-resolution sector records")
    for case, (spin, omega, derivative) in frequencies.items():
        if not np.isfinite(derivative) or omega.imag >= 0:
            raise ValueError(f"Invalid complex frequency or spin derivative for {case}")
        np.testing.assert_allclose(spin, sector[case]["spin"], rtol=0, atol=1e-12)
        np.testing.assert_allclose(omega, complex(*sector[case]["omega_extra"]["442"]), rtol=0, atol=1e-10)
    return frequencies


def source_fit(t, frequencies, strain):
    """Complex exponential regression with a constant strain offset."""
    exponentials = np.exp(-1j * t[:, None] * frequencies)
    design = np.column_stack((exponentials, np.ones(len(t))))
    norms = np.linalg.norm(design, axis=0)
    fit, _, rank, singular = np.linalg.lstsq(design / norms, strain, rcond=1e-10)
    if rank != design.shape[1]:
        raise ArithmeticError("Source regression lost rank")
    return (fit / norms)[:-1], float(singular[0] / singular[-1])


def calibrate(data, t, start, omega442, derivative442):
    modes = list(map(tuple, data["modes"]))
    index = np.searchsorted(data["t"], start + t)
    np.testing.assert_allclose(data["t"][index], start + t, rtol=0, atol=1e-10)
    omega = data["omega"][:4]
    h22 = data["h"][index, modes.index((2, 2))]
    h44 = data["h"][index, modes.index((4, 4))]
    a22, _ = source_fit(t, omega[:2], h22)
    target = 2 * omega[0]
    old, cond_old = source_fit(t, np.r_[omega[2:], target], h44)
    new, cond_new = source_fit(t, np.r_[omega[2:], omega442, target], h44)
    return dict(old_b=np.array([old[-1].real, old[-1].imag]),
                new_b=np.array([new[-1].real, new[-1].imag]),
                active=np.r_[a22, new[:-1]], omega=np.r_[omega, omega442],
                derivative=np.r_[data["domega"][:4], derivative442],
                condition_old=cond_old, condition_new=cond_new)


def network_columns(data, t, start, theta, sky, source):
    original, b, tau = right_side(data, t, start, theta, sky)
    np.testing.assert_allclose(b, source["old_b"], rtol=1e-11, atol=1e-13)
    if original.shape[2] != 28:
        raise ValueError("Unexpected network column order from right_side")
    omega = source["omega"]
    lm = ((2, 2), (2, 2), (4, 4), (4, 4), (4, 4))
    pole = modal_columns(t, omega[-1:], lm[-1:], theta, sky)
    tangents = []
    step = 1e-4
    # Hold the five fitted active linear amplitudes fixed while differentiating
    # both the finite-arm transfer and time dependence. Q is the tested pair.
    for direction in (-omega, source["derivative"]):
        plus = modal_columns(t, omega + step * direction, lm, theta, sky)
        minus = modal_columns(t, omega - step * direction, lm, theta, sky)
        tangents.append(((plus - minus) @ source["active"]).real / (2 * step))
    columns = np.concatenate((original, pole.real, -pole.imag, np.stack(tangents, axis=2)), axis=2)
    return columns, b, tau


def rank_and_condition(matrix):
    unit = matrix / np.linalg.norm(matrix, axis=0)
    singular = np.linalg.svd(unit, compute_uv=False)
    rank = int(np.count_nonzero(singular > 1e-10 * singular[0]))
    if rank != matrix.shape[1]:
        raise ArithmeticError("Column-normalized network design lost rank")
    return rank, float(singular[0] / singular[-1])


def directional_results(w, old_b, new_b):
    """SVD residuals for both target quadratures, checked by directional pivoted QR."""
    q = w[:, Q]
    result = {}
    for indices, variants in ((NINE, ((MODELS[0], old_b),)),
                              (TEN, ((MODELS[1], old_b), (MODELS[2], new_b))),
                              (TEN_RECENTERED, ((MODELS[3], new_b),))):
        x = w[:, indices]
        residual, coefficients, _ = fit_design(x, q)
        rank_x, cond_x = rank_and_condition(x)
        rank_xq, cond_xq = rank_and_condition(np.column_stack((x, q)))
        basis, singular, _ = np.linalg.svd(residual, full_matrices=False)
        rank_q = int(np.count_nonzero(singular > 1e-10 * singular[0]))
        if rank_q != 2:
            raise ArithmeticError("Residual quadratic target lost rank")
        no4 = basis.T @ w[:, NO_M4]
        for name, b in variants:
            signal = q @ b
            projected = residual @ b
            lam = float(projected @ projected)
            _, cost_qr = directional_fit(x, signal)
            qr_error = abs(cost_qr / lam - 1)
            if not np.isfinite(qr_error) or qr_error > 3e-8:
                raise ArithmeticError("QR and SVD directional information disagree")
            result[name] = dict(design=x, signal=signal, beta=coefficients @ b,
                                lam=lam, isolated=float(signal @ signal), no4=float(no4 @ no4),
                                b=b, rank_x=rank_x, rank_q=rank_q, rank_xq=rank_xq,
                                cond_x=cond_x, cond_xq=cond_xq, qr_error=float(qr_error))
    return result


def cell_result(cell, full, obs, scale, source):
    frozen_residual = obs["signal"] - obs["design"] @ full["beta"]
    frozen = float(frozen_residual @ frozen_residual)
    shift = obs["design"] @ (obs["beta"] - full["beta"])
    refit = float(shift @ shift)
    direct = full["lam"] - frozen
    lost = full["lam"] - obs["lam"]
    if not (lost > 0 and direct > 0 and refit > 0 and obs["lam"] > 0):
        raise ArithmeticError("The measured gap or its loss components are nonpositive")
    # Orthogonality in the observed fit gives the Pythagorean decomposition.
    np.testing.assert_allclose(direct + refit, lost, rtol=1e-8, atol=0)
    power_full, power_gap, angular_full, angular_gap = ncx2.sf(
        CRITICAL, 2, scale * np.array([full["lam"], obs["lam"], full["no4"], obs["no4"]]))
    b = full["b"]
    return dict(**cell, retention=obs["lam"] / full["lam"], q_retention=obs["isolated"] / full["isolated"],
                refit_share=refit / lost, direct_share=direct / lost,
                power_full=power_full, power_gap=power_gap, b_abs=float(np.linalg.norm(b)),
                lambda_full_200=scale * full["lam"], lambda_gap_200=scale * obs["lam"],
                angular_p_full_200=angular_full, angular_p_gap_200=angular_gap,
                condition_x_full=full["cond_x"], condition_x_gap=obs["cond_x"],
                condition_xq_full=full["cond_xq"], condition_xq_gap=obs["cond_xq"],
                condition_source_old=source["condition_old"], condition_source_new=source["condition_new"],
                b_real=float(b[0]), b_imag=float(b[1]), full_nr_norm=float(SNR / np.sqrt(scale)),
                isolated_lambda_full_200=scale * full["isolated"], isolated_lambda_gap_200=scale * obs["isolated"],
                lambda_frozen_200=scale * frozen, loss_200=scale * lost,
                direct_loss_200=scale * direct, refit_loss_200=scale * refit,
                rank_x_full=full["rank_x"], rank_x_gap=obs["rank_x"],
                rank_q_full=full["rank_q"], rank_q_gap=obs["rank_q"],
                rank_xq_full=full["rank_xq"], rank_xq_gap=obs["rank_xq"],
                max_relative_qr_error=max(full["qr_error"], obs["qr_error"]))


def run_grid(frequencies):
    rows = []
    for dt in STEPS:
        instrument = Instrument(dt)
        t = instrument.t
        for case, (spin, omega, derivative) in frequencies.items():
            with np.load(DATA / "extcce" / f"ext_{case}_high.npz") as archive:
                data = dict(archive)
            np.testing.assert_allclose(spin, data["spin"], rtol=0, atol=1e-12)
            for start in (12, 16, 20):
                source = calibrate(data, t, start, omega, derivative)
                for sky, inc in product((0, 1), (60, 90)):
                    cols, old_b, tau = network_columns(data, t, start, np.deg2rad(inc), sky, source)
                    complete = instrument.whiten_channels(cols, (instrument.full_indices, instrument.full_indices))
                    scale = SNR**2 / float(complete[:, NR] @ complete[:, NR])
                    full = directional_results(complete, old_b, source["new_b"])
                    for mask, position, kept in instrument.masks(tau, special=True):
                        if mask not in MASKS:
                            continue
                        if position != 3.0 or kept[0] != kept[1]:
                            raise ValueError("Expected a common A/E gap beginning at three damping times")
                        w = instrument.whiten_channels(cols, kept)
                        obs = directional_results(w, old_b, source["new_b"])
                        for name in MODELS:
                            cell = dict(case=case, start=start, sky=sky, inc=inc, dt=dt, mask=mask, model=name,
                                        gap_start_tau=position, tau_q_mf=tau, removed_per_channel=len(t) - len(kept[0]))
                            rows.append(cell_result(cell, full[name], obs[name], scale, source))
    return rows


def group_statistics(rows):
    measures = ("q_retention", "retention", "refit_share", "direct_share", "lambda_full_200",
                "lambda_gap_200", "power_full", "power_gap", "angular_p_full_200", "angular_p_gap_200")
    return dict(n=len(rows), medians={k: float(np.median([r[k] for r in rows])) for k in measures},
                refit_majority=sum(r["refit_share"] > .5 for r in rows),
                power80_full=sum(bool(r["power_full"] >= .8) for r in rows),
                power80_gap=sum(bool(r["power_gap"] >= .8) for r in rows),
                angular_above_5pct=sum(bool(r["angular_p_gap_200"] > .05) for r in rows),
                rank_x_full=sorted({r["rank_x_full"] for r in rows}),
                rank_x_gap=sorted({r["rank_x_gap"] for r in rows}),
                rank_xq_full=sorted({r["rank_xq_full"] for r in rows}),
                rank_xq_gap=sorted({r["rank_xq_gap"] for r in rows}),
                max_condition_x=max(max(r["condition_x_full"], r["condition_x_gap"]) for r in rows),
                max_condition_xq=max(max(r["condition_xq_full"], r["condition_xq_gap"]) for r in rows),
                source_fit_condition_old=max(r["condition_source_old"] for r in rows),
                source_fit_condition_new=max(r["condition_source_new"] for r in rows),
                retention_by_start={str(s): float(np.median([r["retention"] for r in rows if r["start"] == s]))
                                    for s in (12, 16, 20)})


def summarize(rows):
    groups, nested = {}, {}
    for dt, mask in product(STEPS, MASKS):
        paired = {}
        for name in MODELS:
            sample = [r for r in rows if (r["dt"], r["mask"], r["model"]) == (dt, mask, name)]
            keyed = {(r["case"], r["start"], r["sky"], r["inc"]): r for r in sample}
            if len(sample) != 120 or len(keyed) != 120:
                raise ValueError("Incomplete or duplicated source/start/sky/inclination grid")
            paired[name] = keyed
            groups[f"{dt}/{mask}/{name}"] = group_statistics(sample)
        old, fixed = paired[MODELS[0]], paired[MODELS[1]]
        if old.keys() != fixed.keys():
            raise ValueError("Unmatched fixed-injection comparison")
        counts = {}
        for window in ("full", "gap"):
            field = f"lambda_{window}_200"
            ratios = np.array([fixed[k][field] / old[k][field] for k in old])
            if not np.all(ratios <= 1 + 1e-10):
                raise ArithmeticError("Adding two nuisance columns increased fixed-injection information")
            counts[f"strictly_lower_{window}"] = int(np.count_nonzero(ratios < 1))
            counts[f"max_ten_to_nine_{window}"] = float(max(ratios))
        nested[f"{dt}/{mask}"] = dict(n=len(old), **counts)
    return dict(reference_snr=SNR, nominal_false_alarm=ALPHA, degrees_of_freedom=2,
                critical_statistic=float(CRITICAL), loss_denominator="lambda_full_200 - lambda_gap_200",
                row_count=len(rows), groups=groups, nested_fixed_injection=nested,
                max_relative_qr_error=max(r["max_relative_qr_error"] for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=HERE / "results")
    args = parser.parse_args()
    rows = run_grid(frequency_inputs())
    summary = summarize(rows)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    with (args.output_dir / "overtone442_cells.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "overtone442_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified {len(rows)} A/E fits across four matched 442 designs, two gap widths and two cadences.")


if __name__ == "__main__":
    main()
