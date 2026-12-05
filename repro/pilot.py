"""Reproduce the masked ringdown pilot from the bundled, attributed NR extracts.

Run: python pilot.py     (requires numpy, scipy, matplotlib)
Outputs are relative to this file. All random draws use the seed printed in checks.json.
"""

import csv
import json
import math
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import cholesky, solve_triangular, toeplitz
from scipy.optimize import brentq
from scipy.stats import chi2, ncx2


HERE = Path(__file__).resolve().parent
MSUN_SECONDS = 4.92549095e-6
DT = 0.5                      # in units of detector-frame final mass
TIME = np.arange(0, 96, DT)   # relative to the start of the analysis
ALPHA = 0.01                  # one fixed, prespecified nested comparison
CRITICAL = chi2.isf(ALPHA, df=2)
LAMBDA_80 = brentq(lambda x: ncx2.sf(CRITICAL, 2, x) - 0.8, 0, 100)
SEED, DRAWS = 20261203, 12000


def edge_on_weight(ell):
    # Positive- and negative-m partners for an aligned source seen edge-on.
    y = math.sqrt((2 * ell + 1) * math.comb(2 * ell, ell + 2) / (4 * math.pi))
    return 2 * y / 2**ell


def waveform(case, start):
    with np.load(HERE / "data" / f"sxs_{case}.npz") as data:
        omega, domega = data["omega"], data["domega"]
        idx = np.searchsorted(data["t"], start + TIME)
        assert np.allclose(data["t"][idx], start + TIME)
        raw = [data["h22"][idx], data["h44"][idx]]
    waves = np.exp(-1j * TIME[:, None] * omega)
    coeff = np.zeros(5, complex)
    nr = np.zeros(TIME.size)
    # Amplitudes are calibrated independently in the two source multipoles.
    # A constant absorbs a residual offset, excluded from the synthetic injection.
    for ell, indices, h in [(2, [0, 1], raw[0]), (4, [2, 3, 4], raw[1])]:
        design = np.column_stack((waves[:, indices], np.ones(TIME.size)))
        fitted = np.linalg.lstsq(design, h, rcond=None)[0]
        coeff[indices] = edge_on_weight(ell) * fitted[:-1]
        nr += edge_on_weight(ell) * h.real
    harmonics = waves * coeff
    base = np.column_stack((np.ones(TIME.size), waves[:, :4].real, waves[:, :4].imag))
    quadratic = np.column_stack((waves[:, -1].real, waves[:, -1].imag))
    mass_direction = (1j * TIME[:, None] * omega[:4] * harmonics[:, :4]).sum(axis=1).real
    spin_direction = (-1j * TIME[:, None] * domega[:4] * harmonics[:, :4]).sum(axis=1).real
    tangent = np.column_stack((base, mass_direction, spin_direction))
    signal = harmonics.sum(axis=1).real
    return {"base": base, "tangent": tangent, "quad": quadratic, "signal": signal,
            "q": harmonics[:, -1].real, "nr": nr, "tau": -1.0 / omega[-1].imag,
            "nr22": edge_on_weight(2) * raw[0].real,
            "amplitudes": np.abs(coeff).tolist(), "phase": np.angle(coeff).tolist()}


def noise_covariance(mass, noise):
    if noise == "white":
        return np.eye(TIME.size)
    # Shape of the instrument-only equivalent strain PSD (Robson et al., Eq. 1).
    # Below 0.5 mHz the PSD is held constant for a finite stationary covariance.
    nfft = 16384
    f = np.maximum(np.fft.rfftfreq(nfft, d=DT * mass * MSUN_SECONDS), 0.0005)
    p_oms = (1.5e-11)**2 * (1 + (0.002 / f)**4)
    p_acc = (3e-15)**2 * (1 + (0.0004 / f)**2) * (1 + (f / 0.008)**4)
    f_star = 299792458 / (2 * np.pi * 2.5e9)
    spectral_shape = (p_oms + 4 * p_acc / (2 * np.pi * f)**4) * (1 + 0.6 * (f / f_star)**2)
    correlation = np.fft.irfft(spectral_shape, n=nfft)[:TIME.size]
    return toeplitz(correlation / correlation[0])


def project(wave, covariance, observed, nuisance):
    # C[O,O] is the marginal covariance of the actually available samples.
    factor = cholesky(covariance[np.ix_(observed, observed)], lower=True)
    array = np.column_stack((wave[nuisance], wave["quad"], wave["signal"], wave["q"], wave["nr"]))
    white = solve_triangular(factor, array[observed], lower=True)
    null, candidate = white[:, :-5], white[:, -5:-3]
    signal, q, nr = white[:, -3:].T
    # Normalize columns before QR to keep the spin and mass derivatives well-scaled.
    null = null / np.linalg.norm(null, axis=0)
    u, s, _ = np.linalg.svd(null, full_matrices=False)
    if s[-1] <= 1e-10 * s[0]:
        raise ValueError("Rank-deficient null model")
    residual = candidate - u @ (u.T @ candidate)
    v, s_extra, _ = np.linalg.svd(residual, full_matrices=False)
    if s_extra[-1] <= 1e-10 * s_extra[0]:
        raise ValueError("Rank-deficient quadratic model")
    return {"all": signal @ signal, "q": q @ q, "dist": np.linalg.norm(v.T @ q)**2,
            "nr_dist": np.linalg.norm(v.T @ nr)**2, "nr_all": nr @ nr,
            "v": v, "factor": factor, "signal_w": signal, "null_w": signal - q}


def observed_samples(start_tau, width, tau):
    if width == 0:
        return np.arange(TIME.size)
    keep = (TIME < start_tau * tau) | (TIME >= start_tau * tau + width)
    return np.flatnonzero(keep)


def evaluate(full, part):
    keep = {key: part[key] / full[key] for key in ("all", "q", "dist", "nr_dist", "nr_all")}
    for key in ("all", "q", "dist"):
        if not (0 <= keep[key] <= 1.0000001):
            raise ValueError(f"Violation of information monotonicity: {key}={keep[key]}")
    # Match the *observed* ringdown SNR or the isolated quadratic component SNR.
    def power(ratio):
        return ncx2.sf(CRITICAL, 2, LAMBDA_80 * ratio)
    return {"retain_total_sq": keep["all"], "retain_q_sq": keep["q"],
            "retain_independent_sq": keep["dist"], "fraction_q_independent": part["dist"] / part["q"],
            "geometry_ratio": keep["dist"] / keep["q"],
            "required_total_snr_ratio": np.sqrt(keep["all"] / keep["dist"]),
            "power_same_source": power(keep["dist"]),
            "power_same_observed_total_snr": power(keep["dist"] / keep["all"]),
            "power_same_observed_q_snr": power(keep["dist"] / keep["q"]),
            "nr_nested_excess_ratio": keep["nr_dist"], "nr_total_sq_ratio": keep["nr_all"]}


def profiles():
    for case in ("0305", "2420", "2423"):
        for start in (12, 16, 20):
            wave = waveform(case, start)
            for mass in (1e6, 3e6, 1e7):
                for noise in ("white", "rcl"):
                    covariance = noise_covariance(mass, noise)
                    for nuisance in ("base", "tangent"):
                        all_idx = np.arange(TIME.size)
                        full = project(wave, covariance, all_idx, nuisance)
                        labels = [("none", 0, 0)]
                        for name, width in [("one_tau", wave["tau"]), ("190s", 190 / (mass * MSUN_SECONDS))]:
                            labels.extend((name, g, width) for g in np.arange(0, 5.01, 0.25))
                        for name, pos, width in labels:
                            obs = observed_samples(pos, width, wave["tau"])
                            part = full if name == "none" else project(wave, covariance, obs, nuisance)
                            yield {"sxs_id": case, "start_mf": start, "mass_z_msun": int(mass),
                                   "noise": noise, "nuisance": nuisance, "width_label": name,
                                   "gap_start_tau": pos, "nominal_width_mf": width,
                                   "removed_points": int(TIME.size - obs.size),
                                   **evaluate(full, part)}


def monte_carlo():
    rng = np.random.default_rng(SEED)
    wave = waveform("0305", 12)
    covariance = noise_covariance(3e6, "rcl")
    original = cholesky(covariance, lower=True)
    full = project(wave, covariance, np.arange(TIME.size), "tangent")
    results = []
    for label, pos, width in [("none", 0, 0), ("early_internal", 0.5, wave["tau"]),
                              ("late_internal", 3, wave["tau"]),
                              ("late_190s", 3, 190 / (3e6 * MSUN_SECONDS))]:
        obs = observed_samples(pos, width, wave["tau"])
        part = project(wave, covariance, obs, "tangent")
        amp_fixed = np.sqrt(LAMBDA_80 / full["dist"])
        amp = amp_fixed * np.sqrt(full["all"] / part["all"])
        shifts = (amp * (part["v"].T @ part["null_w"]),
                  amp * (part["v"].T @ part["signal_w"]),
                  amp_fixed * (part["v"].T @ part["signal_w"]))
        counts = np.zeros(3, dtype=int)
        for offset in range(0, DRAWS, 500):
            # Draw a full correlated time series, discard the gap, then whiten.
            draw = original @ rng.standard_normal((TIME.size, min(500, DRAWS - offset)))
            whitened = solve_triangular(part["factor"], draw[obs], lower=True)
            coordinates = part["v"].T @ whitened
            for k, shift in enumerate(shifts):
                test = coordinates + shift[:, None]
                counts[k] += np.count_nonzero(np.sum(test**2, axis=0) > CRITICAL)
        rates = evaluate(full, part)
        expected = rates["power_same_observed_total_snr"]
        expected_fixed = rates["power_same_source"]
        empirical = counts / DRAWS
        for obs_rate, expected_rate in zip(empirical, (ALPHA, expected, expected_fixed)):
            se = np.sqrt(expected_rate * (1 - expected_rate) / DRAWS)
            assert abs(obs_rate - expected_rate) < 5 * se
        results.append({"mask": label, "draws_each_hypothesis": DRAWS,
                        "matched_observed_total_snr": float(amp * np.sqrt(part["all"])),
                        "no_gap_reference_q_snr": float(np.sqrt(LAMBDA_80 * full["q"] / full["dist"])),
                        "false_alarm": empirical[0], "power": empirical[1], "expected_power": expected,
                        "power_fixed_source": empirical[2], "expected_power_fixed_source": expected_fixed,
                        "matched_hits": int(counts[1]), "fixed_source_hits": int(counts[2])})
    return results


def analytic_control():
    # Infinite complex white-noise experiment with only a free 440 amplitude/phase.
    with np.load(HERE / "data" / "sxs_0305.npz") as data:
        w4, wq = data["omega"][[2, 4]]
    tau = -1 / wq.imag
    def gram(a, b, left, right):
        z = 1j * (b - a.conjugate())
        if right == np.inf:
            return np.exp(-z * left) / z
        missing = (np.exp(-z * left) - np.exp(-z * right)) / z
        return 1 / z - missing
    def fraction(left, right):
        cross = gram(w4, wq, left, right)
        norms = gram(wq, wq, left, right).real * gram(w4, w4, left, right).real
        return 1 - abs(cross)**2 / norms
    baseline = fraction(0, np.inf)
    delayed = fraction(1.5 * tau, np.inf)
    assert np.isclose(baseline, delayed)
    return {"full": baseline, "delayed_start": delayed,
            "gap_0.5_to_1.5_tau": fraction(0.5 * tau, 1.5 * tau),
            "gap_2_to_3_tau": fraction(2 * tau, 3 * tau)}


def make_figure(rows, out):
    ref = [r for r in rows if r["sxs_id"] == "0305" and r["start_mf"] == 12
           and r["noise"] == "rcl" and r["mass_z_msun"] == 3000000 and r["nuisance"] == "tangent"
           and r["width_label"] == "one_tau"]
    x = [r["gap_start_tau"] for r in ref]
    fig, ax = plt.subplots(1, 2, figsize=(8.3, 3.25), layout="constrained")
    palette = ["#526675", "#007A78", "#AA3C25"]
    groups = [
        [("retain_total_sq", "Total squared SNR"), ("retain_q_sq", "Quadratic squared SNR"),
         ("retain_independent_sq", "Independent quadratic information")],
        [("power_same_source", "Fixed source"), ("power_same_observed_total_snr", "Matched total SNR"),
         ("power_same_observed_q_snr", "Matched quadratic SNR")],
    ]
    for i, panel in enumerate(ax):
        for (key, label), color, style in zip(groups[i], palette, ["--", "-.", "-"]):
            panel.plot(x, [r[key] for r in ref], label=label, color=color, linestyle=style, lw=2)
        panel.set(xlabel=r"Gap start after analysis onset  ($\tau_Q$)", xlim=(0, 5), ylim=(0, 1.06))
        panel.set_ylabel(["Fraction of gap-free value", "Detection probability"][i])
        panel.spines[["right", "top"]].set_visible(False)
        panel.grid(axis="y", color="#e4e8e7")
        panel.tick_params(labelsize=8)
        panel.legend(fontsize=7.3, frameon=False, loc="lower right")
    ax[1].axhline(0.8, ls=":", color="0.55", lw=1, zorder=0)
    fig.savefig(out / "gap_scan.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    rows = list(profiles())
    with (out / "scan.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    checks = {"seed": SEED, "false_alarm_target": ALPHA, "critical_delta_chi2": CRITICAL,
              "no_gap_reference_power": 0.8, "no_gap_noncentrality": LAMBDA_80,
              "scan_rows": len(rows), "two_mode_control": analytic_control(),
              "monte_carlo": monte_carlo()}
    (out / "checks.json").write_text(json.dumps(checks, indent=2) + "\n", encoding="utf-8")
    make_figure(rows, out)
    print(json.dumps(checks, indent=2))
