"""Viewing-geometry, isotropic-orientation, and remnant-mass diagnostics for LISA A/E ringdown gaps.

Evaluates three paired robustness suites built on the same ten high-resolution SXS ExtCCE
waveforms, nine spherical linear Kerr modes, and two local remnant mass--spin tangents:
  1. Inclination ladder: inc in {15, 30, 45, 60, 75, 90} deg at the two reference skies
     and M_{f,z} = 3e6 Msun (60 configs per angle, 360 paired configs total; nests the
     120-configuration reference ensemble at 60 and 90 deg).
  2. Isotropic orientation ensemble: 20 independent random draws of
     (cos(iota), phi_0, lon, sin(lat), psi) per (source, start) at M_{f,z} = 3e6 Msun
     (600 paired configurations across the 10 sources and 3 fit starts).
  3. Two-channel remnant-mass scaling: M_{f,z} in {1e6, 2e6, 3e6, 5e6, 1e7} Msun on the
     120 reference configurations (600 paired configurations total; nests M_{f,z} = 3e6 Msun).

Every configuration is evaluated on both the shared tau_Q-wide and 190-s gaps starting at
3 tau_Q and checked against the exact GLS block-deletion identity and phase bounds.
"""
import argparse
import csv
import json
import os
import sys
from pathlib import Path

sys.dont_write_bytecode = True
for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import block_diag, cholesky, lstsq, toeplitz
from scipy.stats import ncx2

CRITICAL = -2.0 * np.log(0.01)
DT = 0.5
DURATION = 96.0
STARTS = (12, 16, 20)
INCLINATIONS = (15, 30, 45, 60, 75, 90)
MASSES_MSUN = (1.0e6, 2.0e6, 3.0e6, 5.0e6, 1.0e7)
MASKS = ("tau", "190s")
ISOTROPIC_PER_CELL = 20
ISOTROPIC_SEED = 20261204


def five_number(values):
    names = ("min", "q1", "median", "q3", "max")
    return dict(zip(names, np.quantile(values, [0.0, 0.25, 0.5, 0.75, 1.0]).tolist(), strict=True))


def taps_general(lon, lat, psi, mass_sec, tdi):
    """Equal-arm second-generation TDI A,E delay taps for arbitrary sky and polarization."""
    k = np.array([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)])
    p0 = np.array([-np.sin(lon), np.cos(lon), 0.0])
    v0 = np.cross(k, p0)
    p = np.cos(psi) * p0 + np.sin(psi) * v0
    cross = -np.sin(psi) * p0 + np.cos(psi) * v0
    angles = 2.0 * np.pi * np.arange(3) / 3.0
    pos = tdi.ARM / np.sqrt(3.0) * np.column_stack((np.cos(angles), np.sin(angles), np.zeros(3)))
    xyz = {}
    for centre in range(3):
        for outer, arm_sign in [((centre - 1) % 3, 1), ((centre + 1) % 3, -1)]:
            for receiver, emitter, one_way_delay in [(centre, outer, 0), (outer, centre, 1)]:
                n = (pos[receiver] - pos[emitter]) / tdi.ARM
                denom = 1.0 - float(n @ k)
                if abs(denom) < 1e-12:
                    pair = np.zeros(2)
                else:
                    fp = (n @ p) ** 2 - (n @ cross) ** 2
                    fc = 2.0 * (n @ p) * (n @ cross)
                    pair = np.array([fp, fc]) / (2.0 * denom)
                for order, poly_sign in [(0, 1), (2, -1), (4, -1), (6, 1)]:
                    delay = (one_way_delay + order) * tdi.ARM
                    for vertex, offset, link_sign in [(emitter, tdi.ARM, 1), (receiver, 0, -1)]:
                        seconds = round(delay + offset + float(k @ pos[vertex]), 11)
                        xyz.setdefault(seconds, np.zeros((3, 2)))[centre] += (
                            arm_sign * poly_sign * link_sign * pair
                        )
    rotation = np.array(
        [[-1.0 / np.sqrt(2.0), 0.0, 1.0 / np.sqrt(2.0)],
         [1.0 / np.sqrt(6.0), -2.0 / np.sqrt(6.0), 1.0 / np.sqrt(6.0)]]
    )
    delays = np.array(sorted(xyz))
    coeff = np.array([rotation @ xyz[x] for x in delays])
    if np.abs(coeff.sum(axis=0)).max() >= 5e-12:
        raise AssertionError("TDI zero-frequency cancellation check failed")
    return delays / mass_sec, coeff


def covariance_mass(t, mass_sec, tdi):
    """Unit-variance Toeplitz covariance of TDI-2 A/E noise at redshifted remnant mass."""
    dt = (t[1] - t[0]) * mass_sec
    fft_length = 32768
    f = np.fft.rfftfreq(fft_length, dt)
    f[0] = f[1]
    x = 2.0 * np.pi * f * tdi.ARM
    poms = (1.5e-11) ** 2 * (1.0 + (0.002 / f) ** 4) * (2.0 * np.pi * f / tdi.C_LIGHT) ** 2
    pacc = (
        (3.0e-15) ** 2
        * (1.0 + (0.0004 / f) ** 2)
        * (1.0 + (f / 0.008) ** 4)
        / (2.0 * np.pi * f * tdi.C_LIGHT) ** 2
    )
    cs, sn = np.cos(x), np.sin(x)
    psd1 = 8.0 * sn ** 2 * (4.0 * (1.0 + cs + cs ** 2) * pacc + (2.0 + cs) * poms)
    corr = np.fft.irfft(4.0 * np.sin(2.0 * x) ** 2 * psd1, n=fft_length)[: len(t)]
    return toeplitz(corr / corr[0])


def modal_columns_gen(t, omega, lm, theta, phi0, delays, weights, tdi):
    transfer = np.einsum("dcp,dk->cpk", weights, np.exp(1j * delays[:, None] * omega))
    yp = np.array([tdi.harmonic(l, m, theta) for l, m in lm])
    yn = np.array([(-1) ** l * tdi.harmonic(l, -m, theta) for l, m in lm])
    phase = np.array([np.exp(1j * m * phi0) for l, m in lm])
    response = (transfer[:, 0, :] * (yp + yn) + 1j * transfer[:, 1, :] * (yp - yn)) * phase[None, :]
    return response[:, None, :] * np.exp(-1j * t[:, None] * omega)[None, :, :]


def strain_response_gen(spline, start, t, delays, weights):
    tau = start + t[None, :] - delays[:, None]
    if tau.min() < spline.x[0] or tau.max() > spline.x[-1]:
        raise ValueError(f"Retarded time out of archive bounds: [{tau.min():.3f}, {tau.max():.3f}]")
    h = spline(tau)
    return (
        np.einsum("dc,dtk->ctk", weights[:, :, 0], h.real)
        - np.einsum("dc,dtk->ctk", weights[:, :, 1], h.imag)
    )


def source_amplitudes(data, t, start):
    modes = list(map(tuple, data["modes"]))
    frequencies = np.r_[data["omega"], 2.0 * data["omega"][0]]
    z = np.exp(-1j * t[:, None] * frequencies)
    amps = np.zeros(len(frequencies), complex)
    idx = np.searchsorted(data["t"], start + t)
    assert np.allclose(data["t"][idx], start + t)
    for lm, subset in [((2, 2), [0, 1]), ((4, 4), [2, 3, 9])]:
        design = np.column_stack((z[:, subset], np.ones(len(t))))
        amps[subset] = np.linalg.lstsq(design, data["h"][idx, modes.index(lm)], rcond=None)[0][:-1]
    return amps, frequencies


def build_columns(data, t, start, theta, phi0, delays, weights, amps, frequencies, tdi):
    modes = list(map(tuple, data["modes"]))
    harm_w = np.array([tdi.harmonic(l, m, theta) * np.exp(1j * m * phi0) for l, m in modes])
    real_data = data["h"] * harm_w
    no4 = np.array([abs(m) != 4 for l, m in modes])
    nr = np.column_stack([real_data.sum(axis=1), real_data[:, no4].sum(axis=1)])
    raw = strain_response_gen(CubicSpline(data["t"], nr, axis=0), start, t, delays, weights)
    ld = [pair[:2] for pair in tdi.KERR] + [(4, 4)]
    ae = modal_columns_gen(t, frequencies, ld, theta, phi0, delays, weights, tdi)
    offsets = np.broadcast_to(np.eye(2)[:, None, :], (2, len(t), 2))
    cols = [offsets, ae[:, :, :4].real, -ae[:, :, :4].imag]
    step = 1e-4
    directions = (-frequencies[:4], data["domega"][:4])
    for direction in directions:
        a = modal_columns_gen(t, frequencies[:4] + step * direction, ld[:4], theta, phi0, delays, weights, tdi)
        b_ = modal_columns_gen(t, frequencies[:4] - step * direction, ld[:4], theta, phi0, delays, weights, tdi)
        cols.append((((a - b_) @ amps[:4]).real / (2.0 * step))[:, :, None])
    cols.extend([ae[:, :, 4:9].real, -ae[:, :, 4:9].imag, ae[:, :, 9:10].real, -ae[:, :, 9:10].imag, raw])
    return np.concatenate(cols, axis=2)


def directional_fit(design, signal):
    norms = np.linalg.norm(design, axis=0)
    if np.any(norms == 0):
        raise ArithmeticError("Zero nuisance column norm")
    coef, _, rank, _ = lstsq(design / norms, signal, lapack_driver="gelsy")
    if rank != design.shape[1]:
        raise ArithmeticError(f"Nuisance design lost rank ({rank}/{design.shape[1]})")
    coef /= norms
    residual = signal - design @ coef
    return coef, float(residual @ residual)


def evaluate_config(cov_1ch, cov_2ch, l_full, cols, b, t, tau, mass_sec, geometry_mod, meta):
    """Evaluate both shared tau_Q and 190-s gaps at 3 tau_Q with full block-loss verification."""
    n = len(t)
    wf = np.vstack([geometry_mod.whiten(l_full, cols[j]) for j in range(2)])
    q_full_w = wf[:, 22:24] @ b
    q2_full = float(q_full_w @ q_full_w)
    full_fit, lambda_f = directional_fit(wf[:, :22], q_full_w)
    nr2 = float(wf[:, 24] @ wf[:, 24])
    snr200_factor = 200.0 ** 2 / nr2
    x_full = cols[:, :, :22].reshape(2 * n, 22)
    q_full = cols[:, :, 22:24].reshape(2 * n, 2)

    rows = []
    for mask_name in MASKS:
        width = tau if mask_name == "tau" else 190.0 / mass_sec
        kept = np.flatnonzero((t < 3.0 * tau) | (t >= 3.0 * tau + width))
        l_obs = cholesky(cov_1ch[np.ix_(kept, kept)], lower=True)
        wo = np.vstack([geometry_mod.whiten(l_obs, cols[j, kept]) for j in range(2)])
        xo, qo = wo[:, :22], wo[:, 22:24] @ b
        q2_obs = float(qo @ qo)
        _, lambda_o = directional_fit(xo, qo)
        frozen_res = qo - xo @ full_fit
        frozen = float(frozen_res @ frozen_res)
        direct = lambda_f - frozen
        refit = frozen - lambda_o
        lost = lambda_f - lambda_o
        if not (direct > 0.0 and refit > 0.0 and lambda_o > 0.0):
            raise ArithmeticError(f"Nonpositive term: direct={direct}, refit={refit}, lambda_o={lambda_o}")

        kept_2ch = np.r_[kept, n + kept]
        jf, jo, innovation, release, id_err = geometry_mod.block_loss(cov_2ch, x_full, q_full, kept_2ch)
        lo, hi = geometry_mod.phase_bounds(jo, jf)
        checks = np.array([float(b @ mat @ b) for mat in (jf, jo, innovation, release)])
        discrepancy = float(np.max(np.abs(np.array([lambda_f, lambda_o, direct, refit]) - checks)) / lambda_f)
        retention = lambda_o / lambda_f
        if not (lo - 1e-7 <= retention <= hi + 1e-7):
            raise AssertionError(f"Retention {retention} outside phase bounds [{lo}, {hi}]")
        if max(discrepancy, id_err) > 1e-7:
            raise AssertionError(f"Identity mismatch: discrepancy={discrepancy:g}, id_err={id_err:g}")

        lam_f_200 = snr200_factor * lambda_f
        lam_o_200 = snr200_factor * lambda_o
        row = dict(meta)
        row.update(
            mask=mask_name,
            gap_width_mf=float(width),
            removed_per_channel=int(n - len(kept)),
            q_retention=float(q2_obs / q2_full),
            retained_fraction=float(retention),
            phase_min=float(lo),
            phase_max=float(hi),
            direct_share_of_lost=float(direct / lost),
            refit_share_of_lost=float(refit / lost),
            lambda_full_200=float(lam_f_200),
            lambda_observed_200=float(lam_o_200),
            power_full=float(ncx2.sf(CRITICAL, 2, lam_f_200)),
            power_observed=float(ncx2.sf(CRITICAL, 2, lam_o_200)),
            amp_factor=float(retention ** -0.5),
            max_abs_diff_over_lambda_full=discrepancy,
            matrix_identity_error=float(id_err),
        )
        rows.append(row)
    return rows


def summarize_group(rows):
    return {
        "cells": len(rows),
        "q_retention": five_number([r["q_retention"] for r in rows]),
        "retained_fraction": five_number([r["retained_fraction"] for r in rows]),
        "refit_share_of_lost": five_number([r["refit_share_of_lost"] for r in rows]),
        "refit_share_above_half": sum(r["refit_share_of_lost"] > 0.5 for r in rows),
        "lambda_full_200": five_number([r["lambda_full_200"] for r in rows]),
        "lambda_observed_200": five_number([r["lambda_observed_200"] for r in rows]),
        "power_full": five_number([r["power_full"] for r in rows]),
        "power_observed": five_number([r["power_observed"] for r in rows]),
        "amp_factor": five_number([r["amp_factor"] for r in rows]),
        "max_abs_diff_over_lambda_full": max(r["max_abs_diff_over_lambda_full"] for r in rows),
        "max_matrix_identity_error": max(r["matrix_identity_error"] for r in rows),
    }


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def run_verification(tdi, baseline):
    """Independent time-domain checks for generalized (lon, lat, psi, phi0, mass)."""
    t = np.arange(0.0, DURATION, DT)
    # 1. Exact agreement with baseline taps at reference mass and psi = 0
    max_taps_diff = 0.0
    for sky_idx, (lon, lat) in enumerate(tdi.SKIES):
        d0, w0 = tdi.taps(sky_idx)
        dg, wg = taps_general(lon, lat, 0.0, tdi.MASS_SEC, tdi)
        max_taps_diff = max(max_taps_diff, float(np.max(np.abs(d0 - dg))), float(np.max(np.abs(w0 - wg))))

    # 2. Direct time-domain retarded evaluation vs analytic modal_columns_gen
    omega = np.array([0.7 - 0.08j])
    fine = np.arange(-5.0, 124.001, 0.025)
    a = 0.45 - 0.13j
    rel_errors = {}
    for label, (theta, phi0, lon, lat, psi, mass_msun, start) in [
        ("general_3e6", (0.81, 1.23, 0.9, -0.4, 0.77, 3.0e6, 12.0)),
        ("general_1e6", (1.15, 2.51, 2.4, 0.62, 1.92, 1.0e6, 16.0)),
        ("general_1e7", (0.42, 4.10, 5.1, -0.85, 2.65, 1.0e7, 12.0)),
    ]:
        delays, weights = taps_general(lon, lat, psi, mass_msun * tdi.MSUN, tdi)
        z = a * np.exp(-1j * omega[0] * (fine - start))
        h = (
            tdi.harmonic(2, 2, theta) * np.exp(2j * phi0) * z
            + tdi.harmonic(2, -2, theta) * np.exp(-2j * phi0) * z.conjugate()
        )
        direct = strain_response_gen(CubicSpline(fine, h[:, None], axis=0), start, t, delays, weights)[:, :, 0]
        analytic = (a * modal_columns_gen(t, omega, [(2, 2)], theta, phi0, delays, weights, tdi)[:, :, 0]).real
        err = float(np.linalg.norm(analytic - direct) / np.linalg.norm(analytic))
        if err >= 2e-7:
            raise AssertionError(f"Direct retarded verification failed for {label}: {err:g}")
        rel_errors[label] = err

    return {"max_taps_diff_vs_baseline": max_taps_diff, "direct_vs_analytic_rel_errors": rel_errors}


def run_all(baseline, output):
    sys.path.insert(0, str(baseline / "repro"))
    import geometry as geometry_mod
    import tdi

    t = np.arange(0.0, DURATION, DT)
    files = sorted((baseline / "repro" / "data" / "extcce").glob("ext_*_high.npz"))
    if len(files) != 10:
        raise ValueError(f"Expected 10 ExtCCE waveforms, found {len(files)}")

    sources = []
    amp_cache = {}
    for p in files:
        case = p.stem.split("_")[1]
        with np.load(p) as rec:
            data = dict(rec)
        sources.append((case, data))
        for start in STARTS:
            amp_cache[(case, start)] = source_amplitudes(data, t, start)

    verif = run_verification(tdi, baseline)

    # Precompute reference covariance at 3e6 Msun
    cov3 = covariance_mass(t, tdi.MASS_SEC, tdi)
    cov3_2ch = block_diag(cov3, cov3)
    l3 = cholesky(cov3, lower=True)

    # Suite 1: Structured inclination ladder (15..90 deg, 2 reference skies, 3e6 Msun)
    ladder_rows = []
    taps_ref = [taps_general(lon, lat, 0.0, tdi.MASS_SEC, tdi) for lon, lat in tdi.SKIES]
    for inc_deg in INCLINATIONS:
        theta = np.deg2rad(inc_deg)
        for case, data in sources:
            for start in STARTS:
                amps, freqs = amp_cache[(case, start)]
                tau = float(-1.0 / freqs[-1].imag)
                for sky_idx, (delays, weights) in enumerate(taps_ref):
                    cols = build_columns(data, t, start, theta, 0.0, delays, weights, amps, freqs, tdi)
                    meta = dict(
                        case=case, start_mf=start, sky=sky_idx, inclination_deg=inc_deg,
                        mass_z_msun=3000000,
                    )
                    ladder_rows.extend(
                        evaluate_config(cov3, cov3_2ch, l3, cols, np.r_[amps[-1].real, amps[-1].imag],
                                        t, tau, tdi.MASS_SEC, geometry_mod, meta)
                    )

    # Suite 2: Isotropic orientation ensemble (600 paired draws at 3e6 Msun)
    rng = np.random.default_rng(ISOTROPIC_SEED)
    iso_rows = []
    draw_id = 0
    for case, data in sources:
        for start in STARTS:
            amps, freqs = amp_cache[(case, start)]
            tau = float(-1.0 / freqs[-1].imag)
            for rep in range(ISOTROPIC_PER_CELL):
                cos_i = float(rng.uniform(-1.0, 1.0))
                theta = float(np.arccos(cos_i))
                phi0 = float(rng.uniform(0.0, 2.0 * np.pi))
                lon = float(rng.uniform(0.0, 2.0 * np.pi))
                sin_lat = float(rng.uniform(-1.0, 1.0))
                lat = float(np.arcsin(sin_lat))
                psi = float(rng.uniform(0.0, np.pi))
                delays, weights = taps_general(lon, lat, psi, tdi.MASS_SEC, tdi)
                cols = build_columns(data, t, start, theta, phi0, delays, weights, amps, freqs, tdi)
                meta = dict(
                    draw_id=draw_id, case=case, start_mf=start, rep=rep,
                    cos_iota=cos_i, inclination_deg=float(np.rad2deg(theta)),
                    phi0_rad=phi0, lon_rad=lon, lat_rad=lat, psi_rad=psi,
                    mass_z_msun=3000000,
                )
                iso_rows.extend(
                    evaluate_config(cov3, cov3_2ch, l3, cols, np.r_[amps[-1].real, amps[-1].imag],
                                    t, tau, tdi.MASS_SEC, geometry_mod, meta)
                )
                draw_id += 1

    # Suite 3: Two-channel A,E mass scaling across {1, 2, 3, 5, 10} x 10^6 Msun
    mass_rows = []
    mass_meta = {}
    for mass_msun in MASSES_MSUN:
        mass_sec = mass_msun * tdi.MSUN
        cov_m = covariance_mass(t, mass_sec, tdi)
        eigs = np.linalg.eigvalsh(cov_m)
        cov_m_2ch = block_diag(cov_m, cov_m)
        l_m = cholesky(cov_m, lower=True)
        taps_m = [taps_general(lon, lat, 0.0, mass_sec, tdi) for lon, lat in tdi.SKIES]
        max_delay_m = max(float(d.max()) for d, _ in taps_m)
        mass_meta[str(int(mass_msun))] = {
            "cov_condition": float(eigs[-1] / eigs[0]),
            "cov_min_eig": float(eigs[0]),
            "max_delay_mf": max_delay_m,
            "width_190s_mf": float(190.0 / mass_sec),
            "nyquist_hz": float(1.0 / (2.0 * DT * mass_sec)),
        }
        for case, data in sources:
            for start in STARTS:
                amps, freqs = amp_cache[(case, start)]
                tau = float(-1.0 / freqs[-1].imag)
                for sky_idx, (delays, weights) in enumerate(taps_m):
                    for inc_deg in (60, 90):
                        cols = build_columns(data, t, start, np.deg2rad(inc_deg), 0.0,
                                             delays, weights, amps, freqs, tdi)
                        meta = dict(
                            case=case, start_mf=start, sky=sky_idx, inclination_deg=inc_deg,
                            mass_z_msun=int(mass_msun),
                        )
                        mass_rows.extend(
                            evaluate_config(cov_m, cov_m_2ch, l_m, cols, np.r_[amps[-1].real, amps[-1].imag],
                                            t, tau, mass_sec, geometry_mod, meta)
                        )

    # Cross-check exact nesting against shipped extended_network_cells.csv
    baseline_path = baseline / "repro" / "results" / "extended_network_cells.csv"
    if baseline_path.exists():
        max_baseline_ret_diff = 0.0
        max_baseline_refit_diff = 0.0
        with baseline_path.open(encoding="utf-8", newline="") as stream:
            ref_map = {
                (r["case"], int(r["start_mf"]), int(r["sky"]), int(r["inclination_deg"]), r["mask"]): r
                for r in csv.DictReader(stream)
            }
        checked = 0
        for row in mass_rows:
            if row["mass_z_msun"] != 3000000:
                continue
            key = (row["case"], row["start_mf"], row["sky"], row["inclination_deg"], row["mask"])
            ref = ref_map[key]
            max_baseline_ret_diff = max(max_baseline_ret_diff, abs(row["retained_fraction"] - float(ref["retained_fraction"])))
            max_baseline_refit_diff = max(max_baseline_refit_diff, abs(row["refit_share_of_lost"] - float(ref["refit_share_of_lost"])))
            checked += 1
        if checked != 240:
            raise AssertionError(f"Expected 240 baseline rows checked, got {checked}")
        if max(max_baseline_ret_diff, max_baseline_refit_diff) > 1e-11:
            raise AssertionError(
                f"Baseline mismatch: ret={max_baseline_ret_diff:g}, refit={max_baseline_refit_diff:g}"
            )
        verif["baseline_overlap_status"] = "checked"
        verif["baseline_overlap_checked_rows"] = checked
        verif["baseline_overlap_max_ret_diff"] = max_baseline_ret_diff
        verif["baseline_overlap_max_refit_diff"] = max_baseline_refit_diff
    else:
        verif["baseline_overlap_status"] = "skipped_missing_reference"
        verif["baseline_overlap_checked_rows"] = 0
        verif["baseline_overlap_max_ret_diff"] = None
        verif["baseline_overlap_max_refit_diff"] = None

    verif["max_decomp_rel_err"] = float(
        max(r["max_abs_diff_over_lambda_full"] for r in (ladder_rows + iso_rows + mass_rows))
    )

    # Also verify inclination ladder 60/90 rows match mass_rows at 3e6 identically
    ladder_3e6 = {
        (r["case"], r["start_mf"], r["sky"], r["inclination_deg"], r["mask"]): r
        for r in ladder_rows if r["inclination_deg"] in (60, 90)
    }
    max_ladder_diff = max(
        abs(r["retained_fraction"] - ladder_3e6[(r["case"], r["start_mf"], r["sky"], r["inclination_deg"], r["mask"])]["retained_fraction"])
        for r in mass_rows if r["mass_z_msun"] == 3000000
    )
    verif["ladder_vs_mass_3e6_max_diff"] = max_ladder_diff

    write_csv(output / "inclination_ladder_cells.csv", ladder_rows)
    write_csv(output / "isotropic_geometry_cells.csv", iso_rows)
    write_csv(output / "mass_scaling_cells.csv", mass_rows)

    summary = {
        "seed": ISOTROPIC_SEED,
        "isotropic_per_source_start": ISOTROPIC_PER_CELL,
        "verification": verif,
        "inclination_ladder": {
            mask: {
                str(inc): summarize_group([r for r in ladder_rows if r["mask"] == mask and r["inclination_deg"] == inc])
                for inc in INCLINATIONS
            }
            for mask in MASKS
        },
        "isotropic_ensemble": {
            mask: {
                "all": summarize_group([r for r in iso_rows if r["mask"] == mask]),
                "moderate_to_edge_sin_ge_05": summarize_group(
                    [r for r in iso_rows if r["mask"] == mask and abs(r["cos_iota"]) <= np.sqrt(0.75)]
                ),
            }
            for mask in MASKS
        },
        "mass_scaling": {
            "diagnostics": mass_meta,
            "by_mask": {
                mask: {
                    str(int(m)): summarize_group(
                        [r for r in mass_rows if r["mask"] == mask and r["mass_z_msun"] == int(m)]
                    )
                    for m in MASSES_MSUN
                }
                for mask in MASKS
            },
        },
    }
    (output / "geometry_mass_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Completed geometry_mass diagnostics successfully.")
    print("Verification:", json.dumps(verif, indent=2))


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=here.parent.parent)
    parser.add_argument("--output", type=Path, default=here / "results")
    args = parser.parse_args()
    run_all(args.baseline.resolve(), args.output.resolve())
