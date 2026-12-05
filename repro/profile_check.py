"""Zero-noise cross-check: refit Kerr mass and spin in both models.

Compare controlled injections, the two retained NR multipoles and an angular
negative control containing h22 alone. The likelihood gains here are also
sensitive to waveform mismatch. They are not calibrated p-values.
"""

import csv
from pilot import HERE, TIME, MSUN_SECONDS, LAMBDA_80, noise_covariance, observed_samples, project, waveform

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import cholesky, solve_triangular
from scipy.optimize import least_squares

def optimised_residual(y, obs, factor, interpolate, source_spin, include_q, include_222):
    whitened_y = solve_triangular(factor, y[obs], lower=True)
    # A fixed data scaling improves stopping criteria on very weak, late-time waveforms.
    norm = np.linalg.norm(whitened_y)
    time = TIME[obs]

    def residual(parameters):
        relative_mass, spin = parameters
        spectrum = interpolate(spin) / relative_mass
        frequencies = list(spectrum[:4])
        if include_222:
            frequencies.append(spectrum[4])
        if include_q:
            frequencies.append(2 * spectrum[0])
        waves = np.exp(-1j * time[:, None] * np.asarray(frequencies))
        design = np.column_stack((np.ones(time.size), waves.real, waves.imag))
        basis = solve_triangular(factor, design, lower=True)
        coeff = np.linalg.lstsq(basis, whitened_y, rcond=None)[0]
        return (whitened_y - basis @ coeff) / norm

    solutions = []
    for guess in ((1.0, source_spin), (0.88, 0.51), (1.13, 0.94)):
        fit = least_squares(residual, guess, bounds=([0.8, 0.30], [1.25, 0.98]),
                            ftol=1e-12, xtol=1e-12, gtol=1e-12, max_nfev=120)
        if fit.success:
            solutions.append((2 * fit.cost * norm**2, *fit.x))
    if not solutions:
        raise RuntimeError("No variable-projection fit converged.")
    return min(solutions)


def run():
    with np.load(HERE / "data" / "kerr_grid.npz") as grid:
        interpolate = CubicSpline(grid["spin"], grid["omega"], axis=0)
    mass = 3e6
    cov = noise_covariance(mass, "rcl")
    rows = []
    for case, start in [("0305", 12), ("0305", 20), ("2420", 16), ("2423", 16)]:
        wave = waveform(case, start)
        with np.load(HERE / "data" / f"sxs_{case}.npz") as d:
            spin = float(d["spin"])
            assert np.allclose(interpolate(spin)[:4], d["omega"][:4], rtol=2e-8)
        baseline = project(wave, cov, np.arange(TIME.size), "tangent")
        scale_sq = LAMBDA_80 / baseline["dist"]
        masks = [("none", 0, 0), ("late_one_tau", 3, wave["tau"]),
                 ("late_190s", 3, 190 / (mass * MSUN_SECONDS))]
        for label, pos, width in masks:
            obs = observed_samples(pos, width, wave["tau"])
            factor = cholesky(cov[np.ix_(obs, obs)], lower=True)
            for signal in ("signal", "nr", "nr22"):
                for extra in (False, True):
                    shared = (wave[signal], obs, factor, interpolate, spin)
                    h0 = optimised_residual(*shared, include_q=False, include_222=extra)
                    h1 = optimised_residual(*shared, include_q=True, include_222=extra)
                    gain = (h0[0] - h1[0]) * scale_sq
                    if gain < -1e-6 or (signal == "signal" and h1[0] * scale_sq > 1e-5):
                        raise RuntimeError("Nested fit or exact-injection recovery check failed")
                    rows.append({"sxs_id": case, "start_mf": start, "mask": label,
                                 "source": signal, "add_222_to_both": int(extra),
                                 "delta_chi2_zero_noise": gain, "h0_mass_ratio": h0[1], "h0_spin": h0[2],
                                 "h1_mass_ratio": h1[1], "h1_spin": h1[2]})
    for row in rows:
        full = next(other for other in rows if other["mask"] == "none" and
                    all(other[key] == row[key] for key in ("sxs_id", "start_mf", "source", "add_222_to_both")))
        row["gain_relative_to_no_gap"] = row["delta_chi2_zero_noise"] / full["delta_chi2_zero_noise"]
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    with (out / "profile.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} nonlinear profile comparisons.")


if __name__ == "__main__":
    run()
