"""Propagate each source's three fitted quadratic excitations to the same analysis.

Hold the detector configuration, numerical-strain distance, nuisance space and
hybrid background fixed. Only the complex quadratic coefficient is changed.
"""
from pilot import HERE, CRITICAL
from experiment import Instrument, write_rows
from geometry import basis_and_info
from tdi import right_side

from collections import defaultdict
from itertools import groupby
import json
import numpy as np
from scipy.stats import ncx2


def run():
    inst = Instrument(0.5)
    full = (inst.full_indices, inst.full_indices)
    starts = (12, 16, 20)
    rows = []
    for path in sorted((HERE / "data" / "extcce").glob("ext_*_high.npz")):
        case = path.stem.split("_")[1]
        with np.load(path) as src:
            data = dict(src)
        wq = 2 * data["omega"][0]
        for sky in (0, 1):
            for inc in (60, 90):
                synthetic = {t: right_side(data, inst.t, t, np.deg2rad(inc), sky,
                                           include_linear44=True) for t in starts}
                excitation = {t: complex(*s[1]) for t, s in synthetic.items()}
                for start, (col, nominal, tau) in synthetic.items():
                    distance_scale = 200 / np.linalg.norm(inst.whiten_channels(col[:, :, 25:26], full))
                    hybrid = col[:, :, 26] + col[:, :, 28]
                    projected = {}
                    for mask, _, idx in inst.masks(tau, special=True):
                        if mask not in ("none", "tau", "190s"):
                            continue
                        design = inst.whiten_channels(col[:, :, :24], idx)
                        u, _ = basis_and_info(design[:, :22], design[:, 22:24])
                        z = distance_scale * u.T @ design[:, 22:24]
                        e = distance_scale * u.T @ inst.whiten_channels(hybrid[:, :, None], idx)[:, 0]
                        projected[mask] = z, e
                    for calibration in starts:
                        amp = excitation[calibration] * np.exp(-1j * wq * (start - calibration))
                        b = np.array([amp.real, amp.imag])
                        if calibration == start:
                            np.testing.assert_allclose(b, nominal)
                        full_signal = projected["none"][0] @ b
                        for mask, (z, e) in projected.items():
                            signal = z @ b
                            mean_gain = signal @ signal + 2 * (e @ signal)
                            base_p = ncx2.sf(CRITICAL, 2, e @ e)
                            mix_p = ncx2.sf(CRITICAL, 2, (e + signal) @ (e + signal))
                            rows.append({"case": case, "start_mf": start, "sky": sky, "inclination_deg": inc,
                                         "calibration_mf": calibration, "mask": mask,
                                         "retention": (signal @ signal)/(full_signal @ full_signal),
                                         "power": ncx2.sf(CRITICAL, 2, signal @ signal),
                                         "hybrid_mean_change": mean_gain,
                                         "hybrid_probability_change_pp": 100*(mix_p-base_p)})
    write_rows("excitation_transfer.csv", rows)
    summary = {"background": "nine modes plus local mass and spin tangents",
               "reference": "complete unmodified numerical-strain network SNR 200"}
    for calibration in (*starts, "same_window"):
        subset = [r for r in rows if r["calibration_mf"] ==
                  (r["start_mf"] if calibration == "same_window" else calibration)]
        statistics = {}
        for mask in ("none", "tau", "190s"):
            chosen = [r for r in subset if r["mask"] == mask]
            assert len(chosen) == 120
            statistics[mask] = {
                "n": len(chosen), "median_retention": np.median([r["retention"] for r in chosen]),
                "median_controlled_power": np.median([r["power"] for r in chosen]),
                "n_power_at_least_80pct": sum(r["power"] >= 0.8 for r in chosen),
                "n_negative_hybrid_mean_change": sum(r["hybrid_mean_change"] < 0 for r in chosen)}
        summary[str(calibration)] = statistics
    tau_rows = sorted((r for r in rows if r["mask"] == "tau"), key=cell_key)
    counts = defaultdict(int)
    for _, group in groupby(tau_rows, key=cell_key):
        n_negative = int(sum(r["hybrid_mean_change"] < 0 for r in group))
        counts[n_negative] += 1
    summary["tau_negative_for_k_of_three_fits"] = dict(sorted(counts.items()))
    assert sum(counts.values()) == 120
    (HERE / "results" / "excitation_transfer_summary.json").write_text(
        json.dumps(summary, indent=2, default=lambda v: v.item()) + "\n", encoding="utf-8")


def cell_key(row):
    return row["case"], row["start_mf"], row["sky"], row["inclination_deg"]


if __name__ == "__main__":
    run()
