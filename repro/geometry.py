"""Observed-sample regression and exact loss upon removal of a correlated block."""

import numpy as np
from scipy.linalg import cholesky, cho_solve, eigh, solve_triangular


def whiten(factor, x):
    return solve_triangular(factor, x, lower=True, check_finite=False)


def fit_design(x, y):
    scale = np.linalg.norm(x, axis=0)
    if np.any(scale == 0):
        raise ArithmeticError("Zero nuisance direction")
    unit = x / scale
    u, sv, vt = np.linalg.svd(unit, full_matrices=False)
    if sv[-1] < sv[0] * 1e-10:
        raise ArithmeticError(f"Unresolved nuisance rank, relative singular value {sv[-1]/sv[0]:.3g}")
    beta = ((vt.T / sv) @ (u.T @ y)) / scale[:, None]
    # A square root of the inverse nuisance information, used for prediction variance.
    inv_root = (vt.T / sv) / scale[:, None]
    return y - u @ (u.T @ y), beta, inv_root


def basis_and_info(x, q):
    q_scale = np.linalg.norm(q, axis=0)
    if np.any(q_scale == 0):
        raise ArithmeticError("Zero target quadrature")
    residual, _, _ = fit_design(x, q)
    u, sv, _ = np.linalg.svd(residual, full_matrices=False)
    if sv[0] <= np.max(q_scale) * 1e-12 or sv[-1] <= sv[0] * 1e-10:
        raise ArithmeticError("Target quadratures have lost rank")
    return u, residual.T @ residual


def phase_bounds(part, full):
    lo, hi = eigh(part, full, eigvals_only=True, check_finite=False)
    if lo < -1e-7 or hi > 1.0000001:
        raise AssertionError("Information monotonicity failed")
    return max(0.0, lo), min(1.0, hi)


def block_loss(c, x, q, kept):
    """Independent full fits, predictive update, and direct/refitting decomposition."""
    lost = np.setdiff1d(np.arange(len(c)), kept)
    if not len(lost):
        raise ValueError("A removed block is required")
    l_full = cholesky(c, lower=True)
    l_obs = cholesky(c[np.ix_(kept, kept)], lower=True)
    corr = c[np.ix_(lost, kept)]
    conditional = c[np.ix_(lost, lost)] - corr @ cho_solve((l_obs, True), corr.T)
    conditional = (conditional + conditional.T) / 2
    w = np.column_stack((x, q))
    features = w[lost] - corr @ cho_solve((l_obs, True), w[kept])
    xc, qc = np.split(features, [x.shape[1]], axis=1)
    xw, qw = whiten(l_full, x), whiten(l_full, q)
    xo, qo = whiten(l_obs, x[kept]), whiten(l_obs, q[kept])
    rf, bf, _ = fit_design(xw, qw)
    ro, bo, inv_root = fit_design(xo, qo)
    full, part = rf.T @ rf, ro.T @ ro
    e = qc - xc @ bo
    extra_noise = xc @ inv_root
    prediction = conditional + extra_noise @ extra_noise.T
    p = whiten(cholesky(prediction, lower=True), e)
    direct = whiten(cholesky(conditional, lower=True), qc - xc @ bf)
    refit = xo @ (bf - bo)
    predicted, innovation, release = p.T @ p, direct.T @ direct, refit.T @ refit
    err = max(np.linalg.norm(full - part - predicted),
              np.linalg.norm(full - part - innovation - release)) / np.linalg.norm(full)
    if err > 1e-7:
        raise AssertionError(f"Block identity error {err:g}")
    return full, part, innovation, release, err
