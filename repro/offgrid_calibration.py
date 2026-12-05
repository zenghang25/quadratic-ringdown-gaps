"""Independent finite-grid Kerr coverage and power at a fixed reference brightness.

Run from any directory with the project environment: python offgrid_calibration.py
Use --workers 1 for serial execution. All workers use a single BLAS thread. The
bundled qnm table permits offline replay. See prepare_offgrid_frequencies.py for
its optional regeneration. The 9x9 bank includes the original 5x5 bank.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
from scipy.stats import beta, binom

from experiment import Instrument
from pilot import ALPHA, HERE
from search_check import bank as original_bank, search_scores
from tdi import KERR, MASS_SEC, modal_columns, right_side


DATA = HERE / "data" / "extcce"
RESULTS = HERE / "results"
CASES = ("0001", "0010")
MASKS = ("none", "tau")
FAMILIES = ("core", "extended")
BANKS = ("5x5", "9x9")
MASSES = 1 + (np.arange(17) - 8) * 0.005
SPINS = (np.arange(17) - 8) * 0.0075
LM = [mode[:2] for mode in KERR] + [(4, 4)]
THETA = np.deg2rad(60)
N_TRAIN = 16384
N_TEST = 32768
SEED = 2026120307
AUDIT_SEED = 38271241
CHUNK = 128


@dataclass(frozen=True)
class Point:
    m: int
    s: int
    location: str
    partition: str = "calibration"


def truth_design():
    """All locations chosen geometrically, independently of any simulations."""
    points = [Point(8, 8, "center")]
    for k in (2, 6, 10, 14):
        points.extend([Point(k, 8, "mass_axis_half"), Point(8, k, "spin_axis_half")])
    for i in (0, 16):
        for j in (0, 16):
            points.append(Point(i, j, "corner"))
    for i in range(4):
        mid = 4 * i + 2
        quarter = 4 * i + (1 if i % 2 == 0 else 3)
        opposite = 2 * mid - quarter
        for border in (0, 16):
            for val, name, split in ((mid, "edge_half", "calibration"),
                                     (quarter, "edge_quarter", "calibration"),
                                     (opposite, "edge_quarter", "holdout")):
                points.extend([Point(val, border, name, split), Point(border, val, name, split)])
        for j in range(4):
            smid = 4 * j + 2
            mq = mid + (-1 if (i + j) % 2 == 0 else 1)
            sq = smid + (-1 if j % 2 == 0 else 1)
            points.extend([Point(mid, smid, "cell_half"),
                           Point(mq, sq, "cell_quarter"),
                           Point(2 * mid - mq, 2 * smid - sq, "cell_quarter", "holdout")])
    points.sort(key=lambda p: p.partition)
    assert len(points) == len(set((p.m, p.s) for p in points)) == 109
    assert sum(p.partition == "calibration" for p in points) == 77
    return points


def excitation(data, times, count):
    """Fit complex mode amplitudes in the NR multipoles at the reference Kerr parameters."""
    freqs = np.r_[data["omega"], 2 * data["omega"][0]]
    modes = list(map(tuple, data["modes"]))
    idx = np.searchsorted(data["t"], 16 + times)
    np.testing.assert_allclose(data["t"][idx], 16 + times)
    amplitudes = np.zeros(10, complex)
    groups = {}
    for j in [*range(count), 9]:
        groups.setdefault(LM[j], []).append(j)
    for lm, chosen in groups.items():
        design = np.column_stack((np.exp(-1j * times[:, None] * freqs[chosen]), np.ones(len(times))))
        a, _, rank, _ = np.linalg.lstsq(design, data["h"][idx, modes.index(lm)], rcond=None)
        if rank != design.shape[1]:
            raise ArithmeticError(f"Rank-deficient excitation fit for {lm}")
        amplitudes[chosen] = a[:-1]
    return amplitudes


def build_bank(ins, indices, frequencies, count):
    """Nuisance and orthogonal candidate bases on the full 9x9 template bank."""
    bases = []
    offsets = np.broadcast_to(np.eye(2)[:, None, :], (2, len(ins.t), 2))
    for s in range(0, 17, 2):
        for m in range(0, 17, 2):
            h = modal_columns(ins.t, frequencies[s] / MASSES[m], LM, THETA, 0)
            cols = np.concatenate((offsets, h[:, :, :count].real, -h[:, :, :count].imag,
                                   h[:, :, 9:].real, -h[:, :, 9:].imag), axis=2)
            w = ins.whiten_channels(cols, indices)
            x, q = w[:, :-2], w[:, -2:]
            u, sv, _ = np.linalg.svd(x / np.linalg.norm(x, axis=0), full_matrices=False)
            v, sq, _ = np.linalg.svd(q - u @ (u.T @ q), full_matrices=False)
            if min(sv[-1] / sv[0], sq[-1] / sq[0]) < 1e-10:
                raise ArithmeticError("A searched template lost rank")
            bases.append(np.column_stack((u, v)).T)
    return np.stack(bases)


def make_means(data, ins, indices, frequencies, counts, cols, b, points):
    """Share one distance scaling between the null and its native coherent positive."""
    full = (ins.full_indices, ins.full_indices)
    nominal = ins.whiten_channels(cols, full)
    reference_scale = 200 / np.linalg.norm(nominal[:, 25])
    nominal_w = ins.whiten_channels(cols, indices)
    records, nulls, positives, excitations = [], [], [], {}
    response = {p: modal_columns(ins.t, frequencies[p.s] / MASSES[p.m], LM, THETA, 0)
                for p in points}
    for count in counts:
        amps = excitation(data, ins.t, count)
        center = response[points[0]]
        ref_linear = (center[:, :, :count] @ amps[:count]).real
        parent_snr = reference_scale * np.linalg.norm(ins.whiten_channels(ref_linear[:, :, None], full))
        excitations[count] = {"complex_fit_real_imag": np.column_stack((amps.real, amps.imag)).tolist(),
                              "full_parent_snr": parent_snr}
        for p in points:
            h = response[p]
            linear = (h[:, :, :count] @ amps[:count]).real
            target = (h[:, :, 9] * amps[9]).real
            pair = np.stack((linear, target), axis=2)
            whole = ins.whiten_channels(pair, full)
            distance_factor = parent_snr / np.linalg.norm(whole[:, 0])
            scenario = ins.whiten_channels(pair, indices) * distance_factor
            positive = scenario.sum(axis=1)
            records.append(dict(excitation_modes=count, mass_ratio=float(MASSES[p.m]),
                                spin_offset=float(SPINS[p.s]), location=p.location,
                                partition=p.partition, full_parent_snr=parent_snr,
                                full_target_snr=distance_factor * np.linalg.norm(whole[:, 1]),
                                full_positive_snr=distance_factor * np.linalg.norm(whole.sum(axis=1)),
                                distance_factor_over_central=distance_factor / reference_scale))
            nulls.append(scenario[:, 0])
            positives.append(positive)
            if p.location == "center" and count == 4:
                np.testing.assert_allclose(scenario[:, 0], reference_scale * (
                    nominal_w[:, 24] - nominal_w[:, 22:24] @ b), rtol=4e-10, atol=2e-9)
                np.testing.assert_allclose(positive, reference_scale * nominal_w[:, 24],
                                           rtol=4e-10, atol=2e-9)
    return np.stack(nulls, axis=1), np.stack(positives, axis=1), records, excitations


class BasisSpace:
    """Coordinates of all template projections in a common whitened Gaussian space."""
    def __init__(self, bases):
        self.bases = bases
        n, d, t = bases.shape
        flat = bases.reshape(n * d, t)
        _, sv, vh = np.linalg.svd(flat, full_matrices=False)
        self.vectors = vh[sv > 2e-11]
        self.bank = (flat @ self.vectors.T).reshape(n, d, -1)
        self.rank = self.vectors.shape[0]
        reconstruction = self.bank.reshape(n * d, -1) @ self.vectors
        self.max_error = float(np.max(np.linalg.norm(flat - reconstruction, axis=1)))
        self.orthogonality_error = float(np.max(np.abs(bases @ bases.transpose(0, 2, 1) - np.eye(d))))
        if self.max_error > 1e-10 or self.orthogonality_error > 5e-9:
            raise ArithmeticError("Template projection error exceeded the numerical limit")


class Likelihoods:
    """Expand each projected squared norm into noise, mean and cross terms once."""
    def __init__(self, space, means):
        n, d, r = space.bank.shape
        self.space = space
        self.count = means.shape[1]
        shifts = (space.bases.reshape(n * d, -1) @ means).reshape(n, d, -1)
        coordinates = space.vectors @ means
        mean_norms = (coordinates ** 2).sum(axis=0)
        self.const0 = (shifts[:, :-2] ** 2).sum(axis=1) - mean_norms
        self.const1 = self.const0 + (shifts[:, -2:] ** 2).sum(axis=1)
        # A common linear and constant offset for each truth cancels in the two maxima.
        null_coeff = shifts[:, :-2].transpose(0, 2, 1) @ space.bank[:, :-2] - coordinates.T
        alt_coeff = null_coeff + shifts[:, -2:].transpose(0, 2, 1) @ space.bank[:, -2:]
        coeff = np.stack((null_coeff, alt_coeff)).reshape(-1, r)
        # Thin orthogonal compression for the cross terms, checked in coefficient norm.
        _, sv, vh = np.linalg.svd(coeff, full_matrices=False)
        self.linear_vectors = vh[sv > 5e-10]
        self.linear = np.ascontiguousarray(2 * (coeff @ self.linear_vectors.T))
        self.cross_error = float(np.max(np.linalg.norm(coeff - self.linear @ self.linear_vectors / 2,
                                                        axis=1)))
        if self.cross_error > 1e-9:
            raise ArithmeticError("Linear cross-term projection failed")

    def scores(self, noise):
        n, d, r = self.space.bank.shape
        batch = noise.shape[1]
        projected = (self.space.bank.reshape(n * d, r) @ noise).reshape(n, d, batch)
        squared = projected ** 2
        null_base = squared[:, :-2].sum(axis=1)
        alt_base = null_base + squared[:, -2:].sum(axis=1)
        likelihood = (self.linear @ (self.linear_vectors @ noise)).reshape(2, n, self.count, batch)
        likelihood[0] += (null_base[:, None, :] + self.const0[:, :, None])
        likelihood[1] += (alt_base[:, None, :] + self.const1[:, :, None])
        dense = likelihood.max(axis=1)
        coarse = likelihood.reshape(2, 9, 9, self.count, batch)[:, ::2, ::2].max(axis=(1, 2))
        return np.stack((coarse[1] - coarse[0], dense[1] - dense[0]))


def verify(space, means, rng):
    subset = np.unique(np.linspace(0, means.shape[1] - 1, 12, dtype=int))
    test = Likelihoods(space, means[:, subset])
    raw_noise = rng.standard_normal((space.bases.shape[-1], 18))
    approx = test.scores(space.vectors @ raw_noise)
    error = 0.
    for j, k in enumerate(subset):
        trial = space.bases @ (raw_noise + means[:, k, None])
        null = (trial[:, :-2] ** 2).sum(axis=1)
        alt = (trial ** 2).sum(axis=1)
        sel = np.arange(81).reshape(9, 9)[::2, ::2].ravel()
        direct = np.stack((alt[sel].max(axis=0) - null[sel].max(axis=0),
                           alt.max(axis=0) - null.max(axis=0)))
        error = max(error, float(np.max(np.abs(approx[:, j] - direct))))
    if error > 2e-7:
        raise ArithmeticError(f"Direct full-dimensional maximization disagrees by {error:g}")
    return error


def seed_for(case, mask, family, stream):
    return np.random.default_rng(np.random.SeedSequence(
        [SEED, int(case), MASKS.index(mask), FAMILIES.index(family), stream]))


def rank_threshold(x, rank):
    return np.partition(x, rank - 1, axis=-1)[..., rank - 1]


def train(likelihood, count, rng, rng_labels, published):
    all_scores = np.empty((2, count, N_TRAIN))
    for start in range(0, N_TRAIN, CHUNK):
        b = min(CHUNK, N_TRAIN - start)
        all_scores[:, :, start:start + b] = likelihood.scores(
            rng.standard_normal((likelihood.space.rank, b)))
    labels = rng_labels.integers(count, size=N_TRAIN)
    mix = all_scores[:, labels, np.arange(N_TRAIN)]
    rank = math.ceil((N_TRAIN + 1) * (1 - ALPHA))
    upper_rank = int(binom.ppf(1 - 0.05 / count, N_TRAIN, 1 - ALPHA)) + 1
    residual_bound = count * binom.sf(upper_rank - 1, N_TRAIN, 1 - ALPHA)
    if upper_rank > N_TRAIN or residual_bound > 0.05:
        raise ArithmeticError("The training size does not support the finite-stratum tolerance bound")
    tol = rank_threshold(all_scores, upper_rank)
    settings = []
    for g, bank_name in enumerate(BANKS):
        central = float(rank_threshold(all_scores[g, 0], rank))
        mixture = float(rank_threshold(mix[g], rank))
        worst_idx = int(np.argmax(tol[g]))
        thresholds = {"central": central, "mixture": mixture, "envelope": float(tol[g, worst_idx])}
        if g == 0:
            thresholds = {"published_central": published, **thresholds}
        settings.append(dict(bank=bank_name, thresholds=thresholds, worst_training_index=worst_idx))
    return settings, rank, upper_rank, float(residual_bound)


def interval(k, n, level=0.95):
    """Two-sided exact Clopper--Pearson intervals, valid for one specified rate."""
    tail = (1 - level) / 2
    lo = np.where(k == 0, 0., beta.ppf(tail, k, n - k + 1))
    hi = np.where(k == n, 1., beta.ppf(1 - tail, k + 1, n - k))
    return lo, hi


def evaluate(likelihood, settings, metadata, cal_indices, rng, rng_labels):
    n_strata = len(metadata)
    # The last entry is an independent uniform draw of a calibration stratum per noise trial.
    labels = rng_labels.choice(cal_indices, size=N_TEST)
    hits = {(g, name): np.zeros((2, n_strata + 1), dtype=int)
            for g, setting in enumerate(settings) for name in setting["thresholds"]}
    center_ids = np.array([i for i, rec in enumerate(metadata) if rec["location"] == "center"])
    # Predeclared paired comparisons on each central excitation and the equal-weight mixture.
    comparisons = [((0, "published_central"), (0, "envelope")),
                   ((0, "published_central"), (1, "envelope")),
                   ((0, "envelope"), (1, "envelope")),
                   ((1, "central"), (1, "envelope")),
                   ((1, "mixture"), (1, "envelope"))]
    discordance = np.zeros((len(comparisons), 2, len(center_ids) + 1, 2), dtype=int)
    for start in range(0, N_TEST, CHUNK):
        b = min(CHUNK, N_TEST - start)
        scores = likelihood.scores(rng.standard_normal((likelihood.space.rank, b)))
        labels_b = labels[start:start + b]
        paired = {}
        for g, setting in enumerate(settings):
            pairs = scores[g].reshape(2, n_strata, b)
            mixture = pairs[:, labels_b, np.arange(b)]
            tracked = np.concatenate((pairs[:, center_ids], mixture[:, None]), axis=1)
            for name, threshold in setting["thresholds"].items():
                hits[g, name][:, :-1] += np.sum(pairs > threshold, axis=-1)
                hits[g, name][:, -1] += np.sum(mixture > threshold, axis=-1)
                paired[g, name] = tracked > threshold
        for j, (previous, updated) in enumerate(comparisons):
            before, after = paired[previous], paired[updated]
            discordance[j, :, :, 0] += np.sum(after & ~before, axis=-1)
            discordance[j, :, :, 1] += np.sum(before & ~after, axis=-1)
    out = []
    mixture_meta = {key: None for key in metadata[0]}
    mixture_meta.update(location="equal_weight_calibration_mixture", partition="mixture")
    for (g, name), counts in hits.items():
        lo, hi = interval(counts, N_TEST)
        for j, rec in enumerate([*metadata, mixture_meta]):
            out.append(dict(bank=BANKS[g], policy=name, threshold=settings[g]["thresholds"][name],
                            **rec, n_test=N_TEST, null_hits=int(counts[0, j]),
                            null_rate=counts[0, j] / N_TEST, null_lo95=lo[0, j], null_hi95=hi[0, j],
                            positive_hits=int(counts[1, j]), power=counts[1, j] / N_TEST,
                            power_lo95=lo[1, j], power_hi95=hi[1, j]))
    contrasted = []
    samples = [f"central_{metadata[i]['excitation_modes']}_mode" for i in center_ids] + ["mixture"]
    for j, ((g0, p0), (g1, p1)) in enumerate(comparisons):
        for u, quantity in enumerate(("null_rate", "power")):
            for v, population in enumerate(samples):
                gained, lost = discordance[j, u, v]
                if g0 == g1:
                    # Rejection sets at two cutoffs for the same statistic are nested.
                    # Only the band between the cutoffs has nonzero probability.
                    if gained and lost:
                        raise ArithmeticError("Nested rejection sets changed in both directions")
                    lo, hi = interval(np.array(abs(gained - lost)), N_TEST)
                    if settings[g1]["thresholds"][p1] > settings[g0]["thresholds"][p0]:
                        lo, hi = -hi, -lo
                else:
                    # Simultaneous limits on both marginal discordance probabilities;
                    # combining their differences gives conservative >=95% paired coverage.
                    lo_pair, hi_pair = interval(np.array([gained, lost]), N_TEST, level=0.975)
                    lo, hi = lo_pair[0] - hi_pair[1], hi_pair[0] - lo_pair[1]
                contrasted.append(dict(from_bank=BANKS[g0], from_policy=p0, to_bank=BANKS[g1],
                                       to_policy=p1, quantity=quantity, population=population,
                                       n_test=N_TEST, gained=int(gained), lost=int(lost),
                                       delta=(gained - lost) / N_TEST, delta_lo95=float(lo), delta_hi95=float(hi)))
    return out, contrasted


def compare_auditor():
    """Replay the independent ambient-noise stream on the four held-mass trials."""
    rng = np.random.default_rng(AUDIT_SEED)
    ins = Instrument(0.5)
    rows = []
    expected = {("0001", "core"): (2391, 341, 1346, 1362), ("0001", "extended"): (308, 253, 267, 294),
                ("0010", "core"): (377, 314, 490, 561), ("0010", "extended"): (316, 313, 307, 354)}
    pp = [Point(m, 8, "center" if m == 8 else "mass_axis_half") for m in (8, 2, 10, 14)]
    for case in CASES:
        with np.load(DATA / f"ext_{case}_high.npz") as f, np.load(DATA / "offgrid_frequencies.npz") as gr:
            data, frequencies = dict(f), gr["w_" + case]
        columns, b, tau = right_side(data, ins.t, 16, THETA, 0)
        indices = next(idx for label, _, idx in ins.masks(tau, True) if label == "tau")
        null, _, _, _ = make_means(data, ins, indices, frequencies, [4], columns, b, pp)
        order = [1, 0, 2, 3]
        with np.load(DATA / "search_frequencies.npz") as g:
            grid = g["w_" + case]
        for family in FAMILIES:
            thr = original_thresholds()[case, "tau", family]
            bases = original_bank(ins, indices, grid, THETA, family)
            scores = search_scores(bases, null[:, order], rng, 32768)
            counts = (scores > thr).sum(axis=1)
            if tuple(counts) != expected[case, family]:
                raise ArithmeticError("The independent published-threshold audit did not reproduce")
            lo, hi = interval(counts, 32768)
            for j, k in enumerate(order):
                rows.append(dict(case=case, family=family, mask="tau", mass_ratio=float(MASSES[pp[k].m]),
                                 spin_offset=0., threshold=thr, n_test=32768, seed=AUDIT_SEED,
                                 null_hits=int(counts[j]), null_rate=counts[j] / 32768,
                                 null_lo95=lo[j], null_hi95=hi[j]))
    return rows


def original_thresholds():
    with (RESULTS / "search.csv").open(encoding="utf-8", newline="") as stream:
        return {(r["case"], r["mask"], r["family"]): float(r["threshold"]) for r in csv.DictReader(stream)}


def simple_setting(rows, setting):
    """Validation extrema, mixture results and multiplicity-adjusted diagnostics."""
    summary = {}
    for policy in setting["thresholds"]:
        current = [r for r in rows if r["bank"] == setting["bank"] and r["policy"] == policy]
        strata = [r for r in current if r["partition"] != "mixture"]
        # One family of validation CIs comprises every tested truth in this setting.
        tail = 0.05 / len(strata)
        rec = {}
        for partition in ("calibration", "holdout"):
            subset = [r for r in strata if r["partition"] == partition]
            worst = max(subset, key=lambda r: r["null_hits"])
            hits = np.array([r["null_hits"] for r in subset])
            lower = np.where(hits == 0, 0., beta.ppf(tail, hits, N_TEST - hits + 1))
            upper = np.where(hits == N_TEST, 1., beta.ppf(1-tail, hits + 1, N_TEST - hits))
            rec[partition] = dict(strata=len(subset), worst={k: worst[k] for k in
                ("excitation_modes", "mass_ratio", "spin_offset", "location",
                 "null_hits", "null_rate", "null_lo95", "null_hi95")},
                n_point_estimates_above_1pct=int(np.sum(hits > N_TEST * ALPHA)),
                n_simultaneous_lower_above_1pct=int(np.sum(lower > ALPHA)),
                simultaneous_upper_for_max=float(np.max(upper)),
                min_median_max_power=np.quantile([r["power"] for r in subset], [0, .5, 1]).tolist())
        mix, = (r for r in current if r["partition"] == "mixture")
        rec["mixture"] = {k: mix[k] for k in ("n_test", "null_hits", "null_rate", "null_lo95", "null_hi95",
                                                "positive_hits", "power", "power_lo95", "power_hi95")}
        rec["four_mode_center"] = next({k: r[k] for k in ("null_hits", "null_rate", "null_lo95", "null_hi95",
                                                           "positive_hits", "power", "power_lo95", "power_hi95")}
                                        for r in strata if r["location"] == "center" and r["excitation_modes"] == 4)
        summary[policy] = rec
    return summary


def one_setting(task):
    case, mask, family = task
    started = time.monotonic()
    ins = Instrument(0.5)
    with np.load(DATA / f"ext_{case}_high.npz") as f, np.load(DATA / "offgrid_frequencies.npz") as g:
        data, frequencies = dict(f), g["w_" + case]
        np.testing.assert_allclose(g["spin_offsets"], SPINS, atol=1e-15)
    columns, b, tau = right_side(data, ins.t, 16, THETA, 0)
    indices = next(idx for label, _, idx in ins.masks(tau, True) if label == mask)
    counts = [4] if family == "core" else [4, 9]
    points = truth_design()
    null, positive, meta, amps = make_means(data, ins, indices, frequencies, counts, columns, b, points)
    means = np.column_stack((null, positive))
    bank = build_bank(ins, indices, frequencies, counts[-1])
    space = BasisSpace(bank)
    direct_error = verify(space, means, seed_for(*task, 4))
    cal = np.array([j for j, r in enumerate(meta) if r["partition"] == "calibration"])
    trainer = Likelihoods(space, null[:, cal])
    settings, rank, upper_rank, tail_bound = train(
        trainer, len(cal), seed_for(*task, 0), seed_for(*task, 1), original_thresholds()[task])
    validated = Likelihoods(space, means)
    rows, contrasted = evaluate(validated, settings, meta, cal, seed_for(*task, 2), seed_for(*task, 3))
    label = dict(case=case, mask=mask, family=family)
    summary = dict(**label, reference_spin=float(data["spin"]), tau_mf=float(tau),
                   tau_seconds=float(tau * MASS_SEC), removed_per_channel=len(ins.t) - len(indices[0]),
                   available_whitened_coordinates=bank.shape[-1], union_rank=space.rank,
                   max_template_row_error=space.max_error, max_basis_orthogonality_error=space.orthogonality_error,
                   max_direct_statistic_error=direct_error,
                   cross_term_ranks=[trainer.linear_vectors.shape[0], validated.linear_vectors.shape[0]],
                   max_cross_term_coefficient_error=max(trainer.cross_error, validated.cross_error),
                   per_input_excitations=amps, n_calibration_strata=len(cal), n_holdout_strata=len(meta)-len(cal),
                   nominal_quantile_rank=rank, tolerance_rank=upper_rank, tolerance_error_bound=tail_bound,
                   banks={})
    for setting in settings:
        row = meta[cal[setting["worst_training_index"]]]
        summary["banks"][setting["bank"]] = dict(thresholds=setting["thresholds"],
            envelope_training_stratum={k: row[k] for k in ("excitation_modes", "mass_ratio", "spin_offset", "location")},
            validation=simple_setting(rows, setting))
    print(f"{case} {mask} {family}: {len(rows)} rows in {time.monotonic()-started:.1f}s.", flush=True)
    return [{**label, **r} for r in rows], summary, [{**label, **r} for r in contrasted]


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4, help="Independent single-BLAS-thread workers")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be a positive integer")
    started = time.monotonic()
    audit = compare_auditor()
    tasks = [(c, m, f) for c in CASES for m in MASKS for f in FAMILIES]
    if args.workers == 1:
        results = [one_setting(task) for task in tasks]
    else:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            results = list(pool.map(one_setting, tasks))
    rows = [r for records, _, _ in results for r in records]
    contrasts = [r for _, _, paired in results for r in paired]
    inputs = [DATA / f"ext_{case}_high.npz" for case in CASES]
    inputs.extend([DATA / "offgrid_frequencies.npz", DATA / "search_frequencies.npz", RESULTS / "search.csv"])
    with np.load(DATA / "offgrid_frequencies.npz") as g:
        qnm_version = str(g["qnm_version"])
    summary = dict(seed=SEED, audit_seed=AUDIT_SEED, n_train=N_TRAIN, n_test=N_TEST, alpha=ALPHA,
        qnm_version=qnm_version, noise="i.i.d. standard Gaussian after exact retained-covariance whitening",
        seed_sequence="[2026120307, integer case, mask index (none,tau), family index (core,extended), stream]. "
                      "0/1 train noise/mixture labels; 2/3 test noise/mixture labels; 4 numerical checks.",
        source_geometry="16 reference remnant masses after peak, sky 0, inclination 60 degrees, fixed 0.5 M cadence",
        mask_definition="Shared A/E gap [3 tau_ref,4 tau_ref); held fixed as injected mass/spin changes. "
                        "tau_ref=-1/Im(2 omega_220) at the source reference spin.",
        amplitude="Each component shares a distance. The four/nine complex linear excitations and candidate "
                  "are fitted at the reference point. At every truth the full-data linear norm equals its own "
                  "central value with the NR strain normalized to full A/E SNR 200. The positive adds the "
                  "native fitted quadratic excitation at frequency 2 omega_220 of the injected mass and spin.",
        threshold_definition="central and mixture use ceil((n+1)*0.99); the mixture independently samples "
            "one uniform calibration stratum for each independent noise draw. The envelope is the maximum "
            "over calibration strata of order statistic 1+Binom.ppf(1-0.05/K,n,0.99). Bonferroni gives at "
            "least 95% training confidence that all K listed conditional FAPs are <=1%. This confidence "
            "statement covers those finite calibration means only.",
        validation="Strata and banks use common Gaussian draws within each setting. All validation draws "
                   "are independent of threshold training. Marginal 95% intervals are exact binomial; "
                   "validation simultaneous one-sided bounds use tail 0.05/(calibration plus holdout strata) "
                   "separately in each source, mask, family, bank and threshold. No pooling of common-noise counts.",
        paired_contrasts="Differences are updated minus reference rates on paired Gaussian trials and mixture "
                         "assignments. For nested cutoffs the exact 95% interval is for the probability in the "
                         "threshold band. For different banks, the difference of simultaneous marginal "
                         "97.5% Clopper--Pearson bounds on gained/lost gives conservative 95% coverage.",
        bank_definition="Both banks cover [0.96,1.04] x [-0.06,+0.06]. Steps are 0.02 and 0.03 (5x5) "
                        "or 0.01 and 0.015 (9x9). Profile the two maxima independently.",
        coordinates_per_excitation={"calibration":77,"holdout":32},
        input_sha256={path.relative_to(HERE).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs},
        settings=[result[1] for result in results])
    write_csv(RESULTS / "offgrid_auditor.csv", audit)
    write_csv(RESULTS / "offgrid_strata.csv", rows)
    write_csv(RESULTS / "offgrid_contrasts.csv", contrasts)
    (RESULTS / "offgrid_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                                  encoding="utf-8")
    print(f"Saved {len(rows)} validation rows and {len(audit)} auditor checks in {time.monotonic()-started:.1f}s.")


if __name__ == "__main__":
    main()
