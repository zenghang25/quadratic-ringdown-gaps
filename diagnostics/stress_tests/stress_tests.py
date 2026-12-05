"""Four-part robustness and stress-test suite for quadratic ringdown distinguishability in LISA A,E.

Suite 1 (nonlinear_profile_2ch.csv):
    Continuous variable-projection nonlinear (M_{f,z}, chi_f) profile-likelihood refitting
    for the two-channel LISA A,E model (both nine-mode and four-mode backgrounds) across
    all 24 configurations of ExtCCE:0001 (q=1) and ExtCCE:0010 (q=4) on tau_Q and 190-s gaps.

Suite 2 (prior_sweep.csv & high_snr_power.csv):
    Exact Gaussian-prior (ridge/MAP) generalization of the GLS block-deletion identity
    sweeping both spectator-mode amplitude priors sigma_spec = gamma * |a_220| and
    inspiral-informed remnant Kerr parameter priors sigma_Kerr at SNR 200 and 1000,
    plus high-SNR LISA detection-power drops (SNR 200, 500, 1000, 2000, and matched 80% full power).

Suite 3 (link_and_staggered.csv, gap_position_scan.csv, gap_width_scan.csv):
    Upstream single-link TDI-2 outages preserving the intact Michelson variable (Z_2, X_2, or Y_2)
    under exact joint covariance, staggered A/E masks, full two-channel 9-mode gap-position scan
    (0..5 tau_Q), and gap-duration scan (30..300 s).

Suite 4 (galactic_foreground.csv):
    Comparison of instrument-only TDI-2 A,E noise against instrument + 4-yr Galactic white-dwarf
    confusion foreground (Robson et al. 2019 Eq. 14) across M_{f,z} in {1, 2, 3, 5, 10} x 10^6 Msun.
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
from scipy.linalg import block_diag, cholesky, lstsq, solve_triangular, toeplitz
from scipy.optimize import brentq, least_squares
from scipy.stats import ncx2

CRITICAL = -2.0 * np.log(0.01)
LAMBDA_80 = float(brentq(lambda x: ncx2.sf(CRITICAL, 2, x) - 0.8, 0.0, 100.0))
DT = 0.5
DURATION = 96.0
STARTS = (12, 16, 20)
MASKS = ("tau", "190s")
MASSES_MSUN = (1.0e6, 2.0e6, 3.0e6, 5.0e6, 1.0e7)


def five_number(values):
    names = ("min", "q1", "median", "q3", "max")
    return dict(zip(names, np.quantile(values, [0.0, 0.25, 0.5, 0.75, 1.0]).tolist(), strict=True))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def taps_xyz_raw(lon, lat, psi, mass_sec, tdi):
    """Equal-arm TDI-2 Michelson (X_2, Y_2, Z_2) delay taps."""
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
    delays = np.array(sorted(xyz))
    coeff_xyz = np.array([xyz[x] for x in delays])  # (ndelay, 3, 2)
    return delays / mass_sec, coeff_xyz


def covariance_tdi2_components(t, mass_sec, tdi, include_galactic=False):
    """Return unit-variance (normalized to S_A variance) C_A and C_XX Toeplitz matrices."""
    dt = (t[1] - t[0]) * mass_sec
    nfft = 32768
    f = np.fft.rfftfreq(nfft, dt)
    f[0] = f[1]
    x = 2.0 * np.pi * f * tdi.ARM
    poms_strain = (1.5e-11) ** 2 * (1.0 + (0.002 / f) ** 4)
    pacc_strain = (3.0e-15) ** 2 * (1.0 + (0.0004 / f) ** 2) * (1.0 + (f / 0.008) ** 4)
    s_o = poms_strain * (2.0 * np.pi * f / tdi.C_LIGHT) ** 2
    s_a = pacc_strain / (2.0 * np.pi * f * tdi.C_LIGHT) ** 2
    cs, sn = np.cos(x), np.sin(x)
    sxx = 4.0 * np.sin(2.0 * x) ** 2 * 16.0 * sn ** 2 * (2.0 * (1.0 + cs ** 2) * s_a + s_o)
    sxy = 4.0 * np.sin(2.0 * x) ** 2 * (-8.0 * sn ** 2 * cs) * (4.0 * s_a + s_o)
    sa = sxx - sxy

    if include_galactic:
        # Robson, Cornish & Liu (2019), Eq. (14), 4-year observation time
        sc_strain = (
            9.0e-45
            * f ** (-7.0 / 3.0)
            * np.exp(-(f ** 0.138) - 221.0 * f * np.sin(521.0 * f))
            * (1.0 + np.tanh(1680.0 * (0.00113 - f)))
        )
        f_star = tdi.C_LIGHT / (2.0 * np.pi * 2.5e9)
        r_a2 = (
            4.0
            * np.sin(2.0 * x) ** 2
            * (3.0 / 2.0)
            * (3.0 / 10.0)
            * (16.0 * x ** 2 * sn ** 2)
            / (1.0 + 0.6 * (f / f_star) ** 2)
        )
        # In the equal-arm low-frequency regime, S_XX^gal = (2/3) S_A^gal, S_XY^gal = -(1/3) S_A^gal
        sa_gal = sc_strain * r_a2
        sa = sa + sa_gal
        sxx = sxx + (2.0 / 3.0) * sa_gal

    corr_a = np.fft.irfft(sa, n=nfft)[: len(t)]
    corr_xx = np.fft.irfft(sxx, n=nfft)[: len(t)]
    norm = corr_a[0]
    return toeplitz(corr_a / norm), toeplitz(corr_xx / norm)


def block_loss_prior(cov_2ch, x, q, kept_idx, lam0):
    """Exact two-term block-deletion decomposition with Gaussian nuisance prior precision lam0 >= 0."""
    n_all = cov_2ch.shape[0]
    lost_idx = np.setdiff1d(np.arange(n_all), kept_idx)
    lf = cholesky(cov_2ch, lower=True)
    lo = cholesky(cov_2ch[np.ix_(kept_idx, kept_idx)], lower=True)
    xf = solve_triangular(lf, x, lower=True, check_finite=False)
    qf = solve_triangular(lf, q, lower=True, check_finite=False)
    xo = solve_triangular(lo, x[kept_idx], lower=True, check_finite=False)
    qo = solve_triangular(lo, q[kept_idx], lower=True, check_finite=False)

    # Scale nuisance columns for numerical conditioning of normal equations
    scale = np.maximum(np.linalg.norm(xf, axis=0), 1e-30)
    xfs = xf / scale
    xos = xo / scale
    lam_s = lam0 / np.outer(scale, scale)

    hf_s = xfs.T @ xfs + lam_s
    ho_s = xos.T @ xos + lam_s
    bf_s = np.linalg.solve(hf_s, xfs.T @ qf)
    bo_s = np.linalg.solve(ho_s, xos.T @ qo)
    bf = bf_s / scale[:, None]
    bo = bo_s / scale[:, None]

    jf = qf.T @ qf - qf.T @ xfs @ bf_s
    jo = qo.T @ qo - qo.T @ xos @ bo_s
    jf = 0.5 * (jf + jf.T)
    jo = 0.5 * (jo + jo.T)

    # Conditional gap covariance and conditional features
    corr = cov_2ch[np.ix_(lost_idx, kept_idx)]
    tmp = solve_triangular(lo, corr.T, lower=True, check_finite=False)
    cond = cov_2ch[np.ix_(lost_idx, lost_idx)] - tmp.T @ tmp
    cond = 0.5 * (cond + cond.T)
    l_cond = cholesky(cond, lower=True)
    w_all = np.column_stack((x, q))
    w_k_white = solve_triangular(lo, w_all[kept_idx], lower=True, check_finite=False)
    w_c = w_all[lost_idx] - tmp.T @ w_k_white
    xc, qc = np.split(w_c, [x.shape[1]], axis=1)

    df = qc - xc @ bf
    direct_w = solve_triangular(l_cond, df, lower=True, check_finite=False)
    innovation = direct_w.T @ direct_w
    diff_s = bf_s - bo_s
    release = diff_s.T @ ho_s @ diff_s

    err = float(np.linalg.norm((jf - jo) - (innovation + release)) / np.linalg.norm(jf))
    if err > 1e-7:
        raise AssertionError(f"Prior block-deletion identity error {err:g}")
    return jf, jo, innovation, release, err


def run_suite1_nonlinear_profile(baseline, t, sources, amp_cache, cov3, l3, tdi, gm):
    """Suite 1: Continuous nonlinear (M_{f,z}, chi_f) variable projection in 2-ch LISA A,E."""
    og = np.load(baseline / "repro" / "data" / "extcce" / "offgrid_frequencies.npz")
    ld = [pair[:2] for pair in tdi.KERR] + [(4, 4)]
    src_map = dict(sources)
    rows = []

    for case in ("0001", "0010"):
        data = src_map[case]
        ref_spin = float(og[f"reference_spin_{case}"])
        spins = ref_spin + og["spin_offsets"]
        w_grid = og[f"w_{case}"]
        sp_re = CubicSpline(spins, w_grid.real, axis=0)
        sp_im = CubicSpline(spins, w_grid.imag, axis=0)
        w0 = sp_re(ref_spin) + 1j * sp_im(ref_spin)
        assert np.allclose(w0[:9], data["omega"], rtol=1e-10)

        for start in STARTS:
            amps, freqs = amp_cache[(case, start)]
            tau = float(-1.0 / freqs[-1].imag)
            b = np.r_[amps[-1].real, amps[-1].imag]
            for sky_idx, (lon, lat) in enumerate(tdi.SKIES):
                delays, weights = gm.taps_general(lon, lat, 0.0, tdi.MASS_SEC, tdi)
                for inc_deg in (60, 90):
                    theta = np.deg2rad(inc_deg)
                    cols = gm.build_columns(data, t, start, theta, 0.0, delays, weights, amps, freqs, tdi)
                    ae_ref = gm.modal_columns_gen(t, freqs, ld, theta, 0.0, delays, weights, tdi)
                    y_sig = (ae_ref @ amps).real  # exact controlled 4-linear + quadratic signal
                    wf = np.vstack([solve_triangular(l3, cols[j], lower=True) for j in range(2)])

                    for family, n_modes, n_tan_cols in [("extended", 9, 22), ("core", 4, 12)]:
                        _, lam_f_tan = gm.directional_fit(wf[:, :n_tan_cols], wf[:, 22:24] @ b)

                        def nl_min(idx, factor):
                            t_sub = t[idx]
                            y_w = np.concatenate(
                                [solve_triangular(factor, y_sig[j, idx], lower=True) for j in range(2)]
                            )
                            norm = float(np.linalg.norm(y_w))
                            offsets = np.broadcast_to(np.eye(2)[:, None, :], (2, len(t_sub), 2))
                            off_w = np.vstack(
                                [solve_triangular(factor, offsets[j], lower=True) for j in range(2)]
                            )

                            def res(params):
                                mu, chi = params
                                w_lin = (sp_re(chi)[:n_modes] + 1j * sp_im(chi)[:n_modes]) / mu
                                ae_t = gm.modal_columns_gen(
                                    t_sub, w_lin, ld[:n_modes], theta, 0.0, delays, weights, tdi
                                )
                                des = np.concatenate([ae_t.real, -ae_t.imag], axis=2)
                                des_w = np.vstack(
                                    [solve_triangular(factor, des[j], lower=True) for j in range(2)]
                                )
                                full_des = np.column_stack([off_w, des_w])
                                sc = np.linalg.norm(full_des, axis=0)
                                coef = np.linalg.lstsq(full_des / sc, y_w, rcond=None)[0]
                                return (y_w - (full_des / sc) @ coef) / norm

                            best = None
                            for g in [
                                (1.0, ref_spin),
                                (0.99, ref_spin - 0.01),
                                (1.01, ref_spin + 0.01),
                            ]:
                                fit = least_squares(
                                    res, g,
                                    bounds=([0.94, ref_spin - 0.055], [1.06, ref_spin + 0.055]),
                                    ftol=1e-13, xtol=1e-13, gtol=1e-13, max_nfev=150,
                                )
                                val = float(2.0 * fit.cost * norm ** 2)
                                if best is None or val < best[0]:
                                    best = (val, float(fit.x[0]), float(fit.x[1]))
                            return best

                        nl_f, mu_f, chi_f = nl_min(np.arange(len(t)), l3)

                        for mask_name in MASKS:
                            width = tau if mask_name == "tau" else 190.0 / tdi.MASS_SEC
                            kept = np.flatnonzero((t < 3.0 * tau) | (t >= 3.0 * tau + width))
                            l_obs = cholesky(cov3[np.ix_(kept, kept)], lower=True)
                            wo = np.vstack([solve_triangular(l_obs, cols[j, kept], lower=True) for j in range(2)])
                            _, lam_o_tan = gm.directional_fit(wo[:, :n_tan_cols], wo[:, 22:24] @ b)
                            nl_o, mu_o, chi_o = nl_min(kept, l_obs)
                            eta_tan = lam_o_tan / lam_f_tan
                            eta_nl = nl_o / nl_f
                            rows.append(
                                dict(
                                    case=case, family=family, start_mf=start, sky=sky_idx,
                                    inclination_deg=inc_deg, mask=mask_name,
                                    eta_tangent=float(eta_tan), eta_nonlinear=float(eta_nl),
                                    eta_diff_pct=float(100.0 * (eta_nl - eta_tan)),
                                    nl_over_tan_full=float(nl_f / lam_f_tan),
                                    nl_over_tan_obs=float(nl_o / lam_o_tan),
                                    dmu_full=float(mu_f - 1.0), dchi_full=float(chi_f - ref_spin),
                                    dmu_obs=float(mu_o - 1.0), dchi_obs=float(chi_o - ref_spin),
                                )
                            )
    return rows


def run_suite2_priors_and_high_snr(baseline, t, sources, amp_cache, cov3, cov3_2ch, l3, tdi, gm):
    """Suite 2: Gaussian nuisance priors (spectators & Kerr parameters) and high-SNR power drops."""
    n = len(t)
    taps_ref = [gm.taps_general(lon, lat, 0.0, tdi.MASS_SEC, tdi) for lon, lat in tdi.SKIES]
    prior_rows = []
    high_snr_rows = []

    spec_gammas = [np.inf, 1.0, 0.3, 0.1, 0.03, 0.01, 0.0]
    kerr_sigmas = [np.inf, 1.0e-2, 1.0e-3, 1.0e-4, 0.0]

    for case, data in sources:
        for start in STARTS:
            amps, freqs = amp_cache[(case, start)]
            a220_abs = float(abs(amps[0]))
            tau = float(-1.0 / freqs[-1].imag)
            b_native = np.r_[amps[-1].real, amps[-1].imag]
            kept_tau = np.flatnonzero((t < 3.0 * tau) | (t >= 3.0 * tau + tau))
            kept_190 = np.flatnonzero((t < 3.0 * tau) | (t >= 3.0 * tau + 190.0 / tdi.MASS_SEC))
            kept_190_2ch = np.r_[kept_190, n + kept_190]

            for sky_idx, (delays, weights) in enumerate(taps_ref):
                for inc_deg in (60, 90):
                    cols = gm.build_columns(data, t, start, np.deg2rad(inc_deg), 0.0,
                                            delays, weights, amps, freqs, tdi)
                    wf = np.vstack([solve_triangular(l3, cols[j], lower=True) for j in range(2)])
                    nr_norm = float(np.linalg.norm(wf[:, 24]))
                    x_full = cols[:, :, :22].reshape(2 * n, 22)
                    q_full = cols[:, :, 22:24].reshape(2 * n, 2)

                    # High-SNR power table rows (shared tau & 190s at 3 tau_Q)
                    for mask_name, kept in [("tau", kept_tau), ("190s", kept_190)]:
                        kept_2ch = np.r_[kept, n + kept]
                        jf, jo, inn, rel, id_err = block_loss_prior(cov3_2ch, x_full, q_full, kept_2ch, np.zeros((22, 22)))
                        lf_nat = float(b_native @ jf @ b_native)
                        lo_nat = float(b_native @ jo @ b_native)
                        eta = lo_nat / lf_nat
                        row_p = dict(
                            case=case, start_mf=start, sky=sky_idx, inclination_deg=inc_deg,
                            mask=mask_name, retained_fraction=float(eta),
                            power_matched80_gap=float(ncx2.sf(CRITICAL, 2, LAMBDA_80 * eta)),
                        )
                        for rho in (200, 500, 1000, 2000):
                            s2 = (rho / nr_norm) ** 2
                            row_p[f"pow_full_{rho}"] = float(ncx2.sf(CRITICAL, 2, s2 * lf_nat))
                            row_p[f"pow_gap_{rho}"] = float(ncx2.sf(CRITICAL, 2, s2 * lo_nat))
                        high_snr_rows.append(row_p)

                    # Gaussian prior sweeps on shared 190-s gap at rho_NR = 200 and 1000
                    for rho in (200, 1000):
                        amp_scale = rho / nr_norm  # scales native strain columns to network SNR = rho
                        x_scaled = amp_scale * x_full
                        q_scaled = amp_scale * q_full

                        # 2A: Spectator-mode amplitude prior sigma_spec = gamma * |a_220|
                        # Note: native columns 12..21 have unit source-amplitude scale, so in x_scaled
                        # a coefficient a_j in native amplitude units has prior N(0, (gamma*|a_220|)^2).
                        # power_full and power_obs evaluate the prior-marginalized Gaussian-predictive
                        # power Pr[chi^2_2(lambda_{D,Lambda}) > c] under a_p ~ N(0, Sigma_p) on the constrained block.
                        for gamma in spec_gammas:
                            if gamma == 0.0:
                                # Exact 4-mode + local tangents limit (12 nuisance columns)
                                jf, jo, inn, rel, id_err = block_loss_prior(
                                    cov3_2ch, x_scaled[:, :12], q_scaled, kept_190_2ch, np.zeros((12, 12))
                                )
                            else:
                                lam0 = np.zeros((22, 22))
                                if np.isfinite(gamma):
                                    sig = gamma * a220_abs
                                    lam0[12:22, 12:22] = np.eye(10) / (sig ** 2)
                                jf, jo, inn, rel, id_err = block_loss_prior(
                                    cov3_2ch, x_scaled, q_scaled, kept_190_2ch, lam0
                                )
                            lf_v = float(b_native @ jf @ b_native)
                            lo_v = float(b_native @ jo @ b_native)
                            ref_v = float(b_native @ rel @ b_native)
                            lost_v = lf_v - lo_v
                            prior_rows.append(
                                dict(
                                    prior_family="spectator_amp", rho_nr=rho,
                                    param_label="inf" if np.isinf(gamma) else f"{gamma:g}",
                                    case=case, start_mf=start, sky=sky_idx, inclination_deg=inc_deg,
                                    lambda_full=lf_v, lambda_obs=lo_v,
                                    retained_fraction=float(lo_v / lf_v),
                                    refit_share=float(ref_v / lost_v),
                                    power_full=float(ncx2.sf(CRITICAL, 2, lf_v)),
                                    power_obs=float(ncx2.sf(CRITICAL, 2, lo_v)),
                                    identity_error=id_err,
                                )
                            )

                        # 2B: Inspiral-informed Kerr parameter prior on (d ln M, d chi)
                        # Tangent columns 10, 11 in x_scaled are directly derivatives wrt dimensionless (ln M, chi)!
                        for sig_k in kerr_sigmas:
                            if sig_k == 0.0:
                                # Exact fixed Kerr parameters (omit cols 10, 11 -> 20 nuisance columns)
                                keep_cols = [c for c in range(22) if c not in (10, 11)]
                                jf, jo, inn, rel, id_err = block_loss_prior(
                                    cov3_2ch, x_scaled[:, keep_cols], q_scaled, kept_190_2ch, np.zeros((20, 20))
                                )
                            else:
                                lam0 = np.zeros((22, 22))
                                if np.isfinite(sig_k):
                                    lam0[10, 10] = 1.0 / (sig_k ** 2)
                                    lam0[11, 11] = 1.0 / (sig_k ** 2)
                                jf, jo, inn, rel, id_err = block_loss_prior(
                                    cov3_2ch, x_scaled, q_scaled, kept_190_2ch, lam0
                                )
                            lf_v = float(b_native @ jf @ b_native)
                            lo_v = float(b_native @ jo @ b_native)
                            ref_v = float(b_native @ rel @ b_native)
                            lost_v = lf_v - lo_v
                            prior_rows.append(
                                dict(
                                    prior_family="kerr_remnant", rho_nr=rho,
                                    param_label="inf" if np.isinf(sig_k) else f"{sig_k:g}",
                                    case=case, start_mf=start, sky=sky_idx, inclination_deg=inc_deg,
                                    lambda_full=lf_v, lambda_obs=lo_v,
                                    retained_fraction=float(lo_v / lf_v),
                                    refit_share=float(ref_v / lost_v),
                                    power_full=float(ncx2.sf(CRITICAL, 2, lf_v)),
                                    power_obs=float(ncx2.sf(CRITICAL, 2, lo_v)),
                                    identity_error=id_err,
                                )
                            )

    # Also summarize matched-80% & high-SNR power on the 600 isotropic draws from geometry_mass
    iso_path = baseline / "diagnostics" / "geometry_mass" / "results" / "isotropic_geometry_cells.csv"
    iso_high_snr = {}
    if iso_path.exists():
        with iso_path.open(encoding="utf-8", newline="") as stream:
            iso_recs = list(csv.DictReader(stream))
        for mask_name in MASKS:
            sub = [r for r in iso_recs if r["mask"] == mask_name]
            lam_f200 = np.array([float(r["lambda_full_200"]) for r in sub])
            lam_o200 = np.array([float(r["lambda_observed_200"]) for r in sub])
            etas = np.array([float(r["retained_fraction"]) for r in sub])
            entry = {
                "cells": len(sub),
                "matched80_gap_power": five_number(ncx2.sf(CRITICAL, 2, LAMBDA_80 * etas)),
            }
            for rho in (200, 500, 1000, 2000):
                sc = (rho / 200.0) ** 2
                pf = ncx2.sf(CRITICAL, 2, sc * lam_f200)
                po = ncx2.sf(CRITICAL, 2, sc * lam_o200)
                entry[f"rho_{rho}"] = {
                    "power_full_median": float(np.median(pf)),
                    "power_gap_median": float(np.median(po)),
                    "above_80_full": int(np.sum(pf >= 0.8)),
                    "above_80_gap": int(np.sum(po >= 0.8)),
                }
            iso_high_snr[mask_name] = entry

    return prior_rows, high_snr_rows, iso_high_snr


def build_3ch_columns(data, t, start, theta, delays, coeff_xyz, amps, freqs, tdi):
    """Build (3, n, 22) linear + (3, n, 2) target columns for Michelson (X_2, Y_2, Z_2)."""
    ld = [pair[:2] for pair in tdi.KERR] + [(4, 4)]

    def modal_xyz(omega_vec, lm_list):
        transfer = np.einsum("dcp,dk->cpk", coeff_xyz, np.exp(1j * delays[:, None] * omega_vec))
        yp = np.array([tdi.harmonic(l, m, theta) for l, m in lm_list])
        yn = np.array([(-1) ** l * tdi.harmonic(l, -m, theta) for l, m in lm_list])
        response = transfer[:, 0, :] * (yp + yn) + 1j * transfer[:, 1, :] * (yp - yn)
        return response[:, None, :] * np.exp(-1j * t[:, None] * omega_vec)[None, :, :]

    xyz_mod = modal_xyz(freqs, ld)  # (3, n, 10)
    cols = [xyz_mod[:, :, :4].real, -xyz_mod[:, :, :4].imag]
    step = 1e-4
    for direction in (-freqs[:4], data["domega"][:4]):
        a = modal_xyz(freqs[:4] + step * direction, ld[:4])
        b_ = modal_xyz(freqs[:4] - step * direction, ld[:4])
        cols.append((((a - b_) @ amps[:4]).real / (2.0 * step))[:, :, None])
    cols.extend([xyz_mod[:, :, 4:9].real, -xyz_mod[:, :, 4:9].imag, xyz_mod[:, :, 9:10].real, -xyz_mod[:, :, 9:10].imag])
    return np.concatenate(cols, axis=2)  # (3, n, 22): 20 linear+tangents, 2 target (no DC offsets yet)


def run_suite3_links_positions_widths(t, sources, amp_cache, cov_a, cov_xx, tdi, gm, geometry_mod):
    """Suite 3: Upstream single-link Z2/X2/Y2 preservation, staggered A/E, gap-position & gap-width scans."""
    n = len(t)
    cov_2ch = block_diag(cov_a, cov_a)
    l_a = cholesky(cov_a, lower=True)
    taps_ref = [gm.taps_general(lon, lat, 0.0, tdi.MASS_SEC, tdi) for lon, lat in tdi.SKIES]
    taps_xyz = [taps_xyz_raw(lon, lat, 0.0, tdi.MASS_SEC, tdi) for lon, lat in tdi.SKIES]

    # Cyclic rotations mapping (X2, Y2, Z2) -> (A_v, E_v) orthogonal to surviving vertex v in {2(Z2), 0(X2), 1(Y2)}
    rotations = {
        "link12_keepZ2": (2, np.array([[1 / np.sqrt(2), -1 / np.sqrt(2), 0.0],
                                       [1 / np.sqrt(6), 1 / np.sqrt(6), -2 / np.sqrt(6)]])),
        "link23_keepX2": (0, np.array([[0.0, 1 / np.sqrt(2), -1 / np.sqrt(2)],
                                       [-2 / np.sqrt(6), 1 / np.sqrt(6), 1 / np.sqrt(6)]])),
        "link31_keepY2": (1, np.array([[-1 / np.sqrt(2), 0.0, 1 / np.sqrt(2)],
                                       [1 / np.sqrt(6), -2 / np.sqrt(6), 1 / np.sqrt(6)]])),
    }

    link_rows = []
    pos_rows = []
    width_rows = []

    positions = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0]
    widths_sec = [30, 60, 90, 120, 150, 190, 240, 300]
    stagger_shifts_sec = [0, 45, 95, 190]

    max_rot_diff = 0.0
    joint_cond_by_source = {}

    for case, data in sources:
        for start in STARTS:
            amps, freqs = amp_cache[(case, start)]
            tau = float(-1.0 / freqs[-1].imag)
            b = np.r_[amps[-1].real, amps[-1].imag]

            for sky_idx, ((delays, weights), (d_xyz, w_xyz)) in enumerate(zip(taps_ref, taps_xyz)):
                for inc_deg in (60, 90):
                    theta = np.deg2rad(inc_deg)
                    cols = gm.build_columns(data, t, start, theta, 0.0, delays, weights, amps, freqs, tdi)
                    x_full = cols[:, :, :22].reshape(2 * n, 22)
                    q_full = cols[:, :, 22:24].reshape(2 * n, 2)
                    wf = np.vstack([solve_triangular(l_a, cols[j], lower=True) for j in range(2)])
                    q2_full = float(np.sum((wf[:, 22:24] @ b) ** 2))
                    _, lam_f_ref = gm.directional_fit(wf[:, :22], wf[:, 22:24] @ b)

                    # 3A-i: Staggered 190-s A/E masks + A_only 190-s mask
                    w190 = 190.0 / tdi.MASS_SEC
                    kept_a = np.flatnonzero((t < 3.0 * tau) | (t >= 3.0 * tau + w190))
                    scenarios_2ch = []
                    for shift_s in stagger_shifts_sec:
                        sh = shift_s / tdi.MASS_SEC
                        kept_e = np.flatnonzero((t < 3.0 * tau + sh) | (t >= 3.0 * tau + sh + w190))
                        label = "shared_190s" if shift_s == 0 else f"stagger_{shift_s}s"
                        scenarios_2ch.append((label, kept_a, kept_e))
                    scenarios_2ch.append(("A_only_190s", kept_a, np.arange(n)))

                    for scen_name, ka, ke in scenarios_2ch:
                        kept_2ch = np.r_[ka, n + ke]
                        jf, jo, inn, rel, id_err = geometry_mod.block_loss(cov_2ch, x_full, q_full, kept_2ch)
                        lf_v = float(b @ jf @ b)
                        lo_v = float(b @ jo @ b)
                        ref_v = float(b @ rel @ b)
                        lost_v = lf_v - lo_v
                        link_rows.append(
                            dict(
                                scenario=scen_name, case=case, start_mf=start, sky=sky_idx,
                                inclination_deg=inc_deg, retained_fraction=float(lo_v / lf_v),
                                refit_share=float(ref_v / lost_v), amp_factor=float((lo_v / lf_v) ** -0.5),
                                identity_error=float(id_err),
                            )
                        )

                    # 3A-ii: Upstream single-link outages preserving intact Michelson variable M_v in G
                    xyz_cols = build_3ch_columns(data, t, start, theta, d_xyz, w_xyz, amps, freqs, tdi)
                    gap = np.setdiff1d(np.arange(n), kept_a)
                    c_eo_mg = -np.sqrt(2.0 / 3.0) * cov_a[np.ix_(kept_a, gap)]
                    c_em = np.block([[cov_a[np.ix_(kept_a, kept_a)], c_eo_mg],
                                     [c_eo_mg.T, cov_xx[np.ix_(gap, gap)]]])
                    c_joint = block_diag(cov_a[np.ix_(kept_a, kept_a)], c_em)
                    if case not in joint_cond_by_source:
                        eigs_j = np.linalg.eigvalsh(c_joint)
                        joint_cond_by_source[case] = float(eigs_j[-1] / eigs_j[0])
                    l_joint = cholesky(c_joint, lower=True)

                    for link_name, (surv_idx, rot_mat) in rotations.items():
                        ae_rot = np.einsum("ij,jtk->itk", rot_mat, xyz_cols)  # (2, n, 22)
                        # Verify exact invariance of full-record (A_v, E_v) vs baseline (A, E)
                        off_2 = np.broadcast_to(np.eye(2)[:, None, :], (2, n, 2))
                        full_rot = np.concatenate([off_2, ae_rot], axis=2)
                        wf_r = np.vstack([solve_triangular(l_a, full_rot[j], lower=True) for j in range(2)])
                        _, lam_f_r = gm.directional_fit(wf_r[:, :22], wf_r[:, 22:24] @ b)
                        max_rot_diff = max(max_rot_diff, abs(lam_f_r - lam_f_ref) / lam_f_ref)

                        # Observed vector: [A_v(O), E_v(O), M_v(G)] with 3 independent DC offsets
                        # (c_{A_v}, c_{E_v}, c_{M_v}) — conservative per-channel Michelson offsets
                        m_obs = len(kept_a)
                        m_gap = len(gap)
                        off_obs = np.zeros((2 * m_obs + m_gap, 3))
                        off_obs[:m_obs, 0] = 1.0
                        off_obs[m_obs : 2 * m_obs, 1] = 1.0
                        off_obs[2 * m_obs :, 2] = 1.0
                        sig_obs = np.vstack([ae_rot[0, kept_a], ae_rot[1, kept_a], xyz_cols[surv_idx, gap]])
                        des_obs = np.hstack([off_obs, sig_obs[:, :20]])
                        q_obs = sig_obs[:, 20:22]
                        xo_w = solve_triangular(l_joint, des_obs, lower=True)
                        qo_w = solve_triangular(l_joint, q_obs @ b, lower=True)
                        _, lam_o_link = gm.directional_fit(xo_w, qo_w)
                        eta_link = lam_o_link / lam_f_r
                        link_rows.append(
                            dict(
                                scenario=link_name, case=case, start_mf=start, sky=sky_idx,
                                inclination_deg=inc_deg, retained_fraction=float(eta_link),
                                refit_share=np.nan, amp_factor=float(eta_link ** -0.5),
                                identity_error=0.0,
                            )
                        )

                    # 3B: Full two-channel 9-mode gap-position scan (0..5 tau_Q) for tau_Q & 190-s gaps
                    for mask_name in MASKS:
                        w_val = tau if mask_name == "tau" else w190
                        for pos in positions:
                            kept = np.flatnonzero((t < pos * tau) | (t >= pos * tau + w_val))
                            kept_2ch = np.r_[kept, n + kept]
                            jf, jo, inn, rel, id_err = geometry_mod.block_loss(cov_2ch, x_full, q_full, kept_2ch)
                            lf_v = float(b @ jf @ b)
                            lo_v = float(b @ jo @ b)
                            dir_v = float(b @ inn @ b)
                            ref_v = float(b @ rel @ b)
                            lost_v = lf_v - lo_v
                            l_obs = cholesky(cov_a[np.ix_(kept, kept)], lower=True)
                            q2_obs = float(
                                sum(np.sum((solve_triangular(l_obs, cols[j, kept, 22:24] @ b, lower=True)) ** 2) for j in range(2))
                            )
                            pos_rows.append(
                                dict(
                                    mask=mask_name, gap_start_tau=pos, case=case, start_mf=start,
                                    sky=sky_idx, inclination_deg=inc_deg,
                                    q_retention=float(q2_obs / q2_full),
                                    retained_fraction=float(lo_v / lf_v),
                                    direct_frac_of_full=float(dir_v / lf_v),
                                    refit_frac_of_full=float(ref_v / lf_v),
                                    refit_share=float(ref_v / lost_v),
                                    identity_error=float(id_err),
                                )
                            )

                    # 3C: Full two-channel 9-mode gap-duration scan (30..300 s at 3 tau_Q)
                    for w_s in widths_sec:
                        w_m = w_s / tdi.MASS_SEC
                        kept = np.flatnonzero((t < 3.0 * tau) | (t >= 3.0 * tau + w_m))
                        kept_2ch = np.r_[kept, n + kept]
                        jf, jo, inn, rel, id_err = geometry_mod.block_loss(cov_2ch, x_full, q_full, kept_2ch)
                        lf_v = float(b @ jf @ b)
                        lo_v = float(b @ jo @ b)
                        ref_v = float(b @ rel @ b)
                        lost_v = lf_v - lo_v
                        l_obs = cholesky(cov_a[np.ix_(kept, kept)], lower=True)
                        q2_obs = float(
                            sum(np.sum((solve_triangular(l_obs, cols[j, kept, 22:24] @ b, lower=True)) ** 2) for j in range(2))
                        )
                        width_rows.append(
                            dict(
                                width_sec=w_s, width_mf=float(w_m), case=case, start_mf=start,
                                sky=sky_idx, inclination_deg=inc_deg,
                                q_retention=float(q2_obs / q2_full),
                                retained_fraction=float(lo_v / lf_v),
                                refit_share=float(ref_v / lost_v),
                                amp_factor=float((lo_v / lf_v) ** -0.5),
                                identity_error=float(id_err),
                            )
                        )

    if max_rot_diff > 1e-9:
        raise AssertionError(f"Rotational invariance failed: {max_rot_diff:g}")
    joint_cond_range = [float(min(joint_cond_by_source.values())), float(max(joint_cond_by_source.values()))]
    return link_rows, pos_rows, width_rows, max_rot_diff, joint_cond_range


def run_suite4_galactic_foreground(t, sources, amp_cache, tdi, gm, geometry_mod):
    """Suite 4: Instrument + 4-yr Galactic confusion foreground across M_{f,z} in [1e6, 1e7] Msun."""
    gal_rows = []
    gal_diag = {}
    for mass_msun in MASSES_MSUN:
        mass_sec = mass_msun * tdi.MSUN
        cov_g, _ = covariance_tdi2_components(t, mass_sec, tdi, include_galactic=True)
        eigs = np.linalg.eigvalsh(cov_g)
        gal_diag[str(int(mass_msun))] = {
            "cov_condition": float(eigs[-1] / eigs[0]),
            "cov_min_eig": float(eigs[0]),
        }
        cov_g_2ch = block_diag(cov_g, cov_g)
        l_g = cholesky(cov_g, lower=True)
        taps_m = [gm.taps_general(lon, lat, 0.0, mass_sec, tdi) for lon, lat in tdi.SKIES]
        for case, data in sources:
            for start in STARTS:
                amps, freqs = amp_cache[(case, start)]
                tau = float(-1.0 / freqs[-1].imag)
                for sky_idx, (delays, weights) in enumerate(taps_m):
                    for inc_deg in (60, 90):
                        cols = gm.build_columns(data, t, start, np.deg2rad(inc_deg), 0.0,
                                                delays, weights, amps, freqs, tdi)
                        meta = dict(
                            case=case, start_mf=start, sky=sky_idx, inclination_deg=inc_deg,
                            mass_z_msun=int(mass_msun), noise_model="inst_plus_gal4yr",
                        )
                        gal_rows.extend(
                            gm.evaluate_config(
                                cov_g, cov_g_2ch, l_g, cols, np.r_[amps[-1].real, amps[-1].imag],
                                t, tau, mass_sec, geometry_mod, meta,
                            )
                        )
    return gal_rows, gal_diag


def run_all(baseline, output):
    sys.path.insert(0, str(baseline / "repro"))
    sys.path.insert(0, str(baseline / "diagnostics" / "geometry_mass"))
    import geometry as geometry_mod
    import geometry_mass as gm
    import tdi

    t = np.arange(0.0, DURATION, DT)
    files = sorted((baseline / "repro" / "data" / "extcce").glob("ext_*_high.npz"))
    sources = []
    amp_cache = {}
    for p in files:
        case = p.stem.split("_")[1]
        with np.load(p) as rec:
            data = dict(rec)
        sources.append((case, data))
        for start in STARTS:
            amp_cache[(case, start)] = gm.source_amplitudes(data, t, start)

    cov_a, cov_xx = covariance_tdi2_components(t, tdi.MASS_SEC, tdi, include_galactic=False)
    cov_2ch = block_diag(cov_a, cov_a)
    l_a = cholesky(cov_a, lower=True)
    # Check exact match against baseline tdi.covariance
    assert np.allclose(cov_a, tdi.covariance(t), rtol=0.0, atol=1e-14)

    print("Running Suite 1: Two-channel continuous nonlinear (M, chi) profile checks...", flush=True)
    nl_rows = run_suite1_nonlinear_profile(baseline, t, sources, amp_cache, cov_a, l_a, tdi, gm)
    write_csv(output / "nonlinear_profile_2ch.csv", nl_rows)

    print("Running Suite 2: Gaussian nuisance priors and high-SNR power drops...", flush=True)
    prior_rows, high_snr_rows, iso_high_snr = run_suite2_priors_and_high_snr(
        baseline, t, sources, amp_cache, cov_a, cov_2ch, l_a, tdi, gm
    )
    write_csv(output / "prior_sweep.csv", prior_rows)
    write_csv(output / "high_snr_power.csv", high_snr_rows)

    print("Running Suite 3: Upstream single-link outages, staggered masks, and 2-ch scans...", flush=True)
    link_rows, pos_rows, width_rows, max_rot_diff, joint_cond_range = run_suite3_links_positions_widths(
        t, sources, amp_cache, cov_a, cov_xx, tdi, gm, geometry_mod
    )
    write_csv(output / "link_and_staggered.csv", link_rows)
    write_csv(output / "gap_position_scan.csv", pos_rows)
    write_csv(output / "gap_width_scan.csv", width_rows)

    print("Running Suite 4: 4-yr Galactic confusion foreground across remnant masses...", flush=True)
    gal_rows, gal_diag = run_suite4_galactic_foreground(t, sources, amp_cache, tdi, gm, geometry_mod)
    write_csv(output / "galactic_foreground.csv", gal_rows)

    # Build comprehensive JSON summary
    summary = {
        "max_rotational_invariance_error": max_rot_diff,
        "joint_cov_condition_range": joint_cond_range,
        "max_prior_identity_error": float(max(r["identity_error"] for r in prior_rows)),
    }

    # Suite 1 summary
    s1 = {}
    for family in ("extended", "core"):
        for mask in MASKS:
            sub = [r for r in nl_rows if r["family"] == family and r["mask"] == mask]
            s1[f"{family}/{mask}"] = {
                "cells": len(sub),
                "eta_tangent_median": float(np.median([r["eta_tangent"] for r in sub])),
                "eta_nonlinear_median": float(np.median([r["eta_nonlinear"] for r in sub])),
                "abs_diff_pct": five_number([abs(r["eta_diff_pct"]) for r in sub]),
                "signed_diff_pct": five_number([r["eta_diff_pct"] for r in sub]),
                "nl_over_tan_full": five_number([r["nl_over_tan_full"] for r in sub]),
                "nl_over_tan_obs": five_number([r["nl_over_tan_obs"] for r in sub]),
                "max_abs_dmu": float(max(max(abs(r["dmu_full"]), abs(r["dmu_obs"])) for r in sub)),
                "max_abs_dchi": float(max(max(abs(r["dchi_full"]), abs(r["dchi_obs"])) for r in sub)),
                "dchi_boundary_hits": int(sum(max(abs(r["dchi_full"]), abs(r["dchi_obs"])) >= 0.05499 for r in sub)),
            }
    summary["suite1_nonlinear_profile"] = s1

    # Suite 2 summary
    s2_prior = {}
    for pfam in ("spectator_amp", "kerr_remnant"):
        for rho in (200, 1000):
            labels = []
            for r in prior_rows:
                if r["prior_family"] == pfam and r["rho_nr"] == rho and r["param_label"] not in labels:
                    labels.append(r["param_label"])
            grp = {}
            for lbl in labels:
                sub = [r for r in prior_rows if r["prior_family"] == pfam and r["rho_nr"] == rho and r["param_label"] == lbl]
                grp[lbl] = {
                    "cells": len(sub),
                    "eta_median": float(np.median([r["retained_fraction"] for r in sub])),
                    "refit_median": float(np.median([r["refit_share"] for r in sub])),
                    "refit_above_half": int(sum(r["refit_share"] > 0.5 for r in sub)),
                    "lambda_full_median": float(np.median([r["lambda_full"] for r in sub])),
                    "lambda_obs_median": float(np.median([r["lambda_obs"] for r in sub])),
                    "power_full_median": float(np.median([r["power_full"] for r in sub])),
                    "power_obs_median": float(np.median([r["power_obs"] for r in sub])),
                    "max_identity_error": float(max(r["identity_error"] for r in sub)),
                }
            s2_prior[f"{pfam}/rho_{rho}"] = grp

    s2_snr = {"isotropic_600": iso_high_snr, "reference_120": {}}
    for mask in MASKS:
        sub = [r for r in high_snr_rows if r["mask"] == mask]
        entry = {
            "cells": len(sub),
            "matched80_gap_power": five_number([r["power_matched80_gap"] for r in sub]),
        }
        for rho in (200, 500, 1000, 2000):
            pf = [r[f"pow_full_{rho}"] for r in sub]
            po = [r[f"pow_gap_{rho}"] for r in sub]
            entry[f"rho_{rho}"] = {
                "power_full_median": float(np.median(pf)),
                "power_gap_median": float(np.median(po)),
                "above_80_full": int(sum(x >= 0.8 for x in pf)),
                "above_80_gap": int(sum(x >= 0.8 for x in po)),
            }
        s2_snr["reference_120"][mask] = entry
    summary["suite2_priors"] = s2_prior
    summary["suite2_high_snr"] = s2_snr

    # Suite 3 summary
    s3_links = {}
    for scen in sorted({r["scenario"] for r in link_rows}):
        sub = [r for r in link_rows if r["scenario"] == scen]
        refs = [r["refit_share"] for r in sub if not np.isnan(r["refit_share"])]
        s3_links[scen] = {
            "cells": len(sub),
            "retained_fraction": five_number([r["retained_fraction"] for r in sub]),
            "amp_factor_median": float(np.median([r["amp_factor"] for r in sub])),
            "refit_share_median": float(np.median(refs)) if refs else None,
            "refit_above_half": int(sum(x > 0.5 for x in refs)) if refs else None,
            "max_identity_error": float(max(r["identity_error"] for r in sub)),
        }
    s3_pos = {}
    for mask in MASKS:
        s3_pos[mask] = {}
        for pos in sorted({r["gap_start_tau"] for r in pos_rows if r["mask"] == mask}):
            sub = [r for r in pos_rows if r["mask"] == mask and r["gap_start_tau"] == pos]
            s3_pos[mask][f"{pos:.1f}"] = {
                "q_retention_median": float(np.median([r["q_retention"] for r in sub])),
                "eta_q1": float(np.quantile([r["retained_fraction"] for r in sub], 0.25)),
                "eta_median": float(np.median([r["retained_fraction"] for r in sub])),
                "eta_q3": float(np.quantile([r["retained_fraction"] for r in sub], 0.75)),
                "refit_q1": float(np.quantile([r["refit_share"] for r in sub], 0.25)),
                "refit_median": float(np.median([r["refit_share"] for r in sub])),
                "refit_q3": float(np.quantile([r["refit_share"] for r in sub], 0.75)),
                "refit_above_half": int(sum(r["refit_share"] > 0.5 for r in sub)),
                "max_identity_error": float(max(r["identity_error"] for r in sub)),
            }
    s3_width = {}
    for w_s in sorted({r["width_sec"] for r in width_rows}):
        sub = [r for r in width_rows if r["width_sec"] == w_s]
        s3_width[str(w_s)] = {
            "width_mf": float(sub[0]["width_mf"]),
            "q_retention_median": float(np.median([r["q_retention"] for r in sub])),
            "eta_q1": float(np.quantile([r["retained_fraction"] for r in sub], 0.25)),
            "eta_median": float(np.median([r["retained_fraction"] for r in sub])),
            "eta_q3": float(np.quantile([r["retained_fraction"] for r in sub], 0.75)),
            "refit_median": float(np.median([r["refit_share"] for r in sub])),
            "refit_above_half": int(sum(r["refit_share"] > 0.5 for r in sub)),
            "amp_factor_median": float(np.median([r["amp_factor"] for r in sub])),
            "max_identity_error": float(max(r["identity_error"] for r in sub)),
        }
    summary["suite3_links_staggered"] = s3_links
    summary["suite3_gap_position"] = s3_pos
    summary["suite3_gap_width"] = s3_width

    # Suite 4 summary (paired against instrument-only mass_scaling_cells.csv)
    s4 = {"diagnostics": gal_diag, "by_mask": {}}
    inst_path = baseline / "diagnostics" / "geometry_mass" / "results" / "mass_scaling_cells.csv"
    inst_map = {}
    if inst_path.exists():
        with inst_path.open(encoding="utf-8", newline="") as stream:
            for r in csv.DictReader(stream):
                inst_map[(r["case"], int(r["start_mf"]), int(r["sky"]), int(r["inclination_deg"]), int(r["mass_z_msun"]), r["mask"])] = r
    for mask in MASKS:
        s4["by_mask"][mask] = {}
        for m_int in [int(m) for m in MASSES_MSUN]:
            sub = [r for r in gal_rows if r["mask"] == mask and r["mass_z_msun"] == m_int]
            entry = gm.summarize_group(sub)
            if inst_map:
                d_eta = [100.0 * (r["retained_fraction"] - float(inst_map[(r["case"], r["start_mf"], r["sky"], r["inclination_deg"], m_int, mask)]["retained_fraction"])) for r in sub]
                d_ref = [100.0 * (r["refit_share_of_lost"] - float(inst_map[(r["case"], r["start_mf"], r["sky"], r["inclination_deg"], m_int, mask)]["refit_share_of_lost"])) for r in sub]
                entry["paired_shift_eta_pct_points"] = five_number(d_eta)
                entry["paired_shift_refit_pct_points"] = five_number(d_ref)
            s4["by_mask"][mask][str(m_int)] = entry
    summary["suite4_galactic_foreground"] = s4

    (output / "stress_tests_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("Completed all four stress-test suites successfully!", flush=True)


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=here.parent.parent)
    parser.add_argument("--output", type=Path, default=here / "results")
    args = parser.parse_args()
    run_all(args.baseline.resolve(), args.output.resolve())
