"""Co-inject a calibrated quadratic mode and actual numerical-waveform residuals.

The same source phase is applied in both channels, with a common source amplitude
for the hybrids, the control, all phases and all masks at a given geometry.
"""
from pilot import HERE, CRITICAL, LAMBDA_80
from experiment import Instrument, write_rows
from geometry import basis_and_info
from search_check import bank, search_scores, GRID
from tdi import right_side

import csv
import json
import numpy as np
from scipy.optimize import brentq
from scipy.stats import ncx2

OUT = HERE / "results"
FALSE_05 = brentq(lambda lam: ncx2.sf(CRITICAL, 2, lam) - 0.05, 0, 20)
SEED = 620261203
TRIALS = 8192
FAMILIES = {"core": 12, "extended": 22}


def mixed_waveforms(columns, excitation):
    """Construct all means in two detector time series before masking or whitening."""
    candidate = columns[:, :, 22:24]
    native = candidate @ excitation
    quarter_turn = candidate @ np.array([-excitation[1], excitation[0]])
    original = columns[:, :, 25]
    hybrid_base = columns[:, :, 26] + columns[:, :, 28]  # no |m|=4 plus fitted 440,441
    replaced_base = original - native
    return native, quarter_turn, {"angular_reinjection": hybrid_base,
                                  "nr_phase_replacement": replaced_base}


def phase_extrema(error, u, v):
    """All extrema of ||error+u*cos(phi)+v*sin(phi)||^2 on the phase circle."""
    b1, c1 = 2 * np.dot(error, u), 2 * np.dot(error, v)
    b2, c2 = (np.dot(u, u) - np.dot(v, v)) / 2, np.dot(u, v)
    poly = np.array([c1 + 2*c2, -2*b1 - 8*b2, -12*c2, -2*b1 + 8*b2, -c1 + 2*c2])
    angles = [0., np.pi]  # includes the point at infinity of tan(phi/2)
    if np.any(poly):
        roots = np.polynomial.polynomial.polyroots(poly / np.max(np.abs(poly)))
        angles.extend(float((2*np.arctan(z.real)) % (2*np.pi))
                      for z in roots if abs(z.imag) < 1e-7 * (1+abs(z.real)))
    angles = np.array(angles)
    values = np.linalg.norm(error + np.cos(angles)[:,None]*u + np.sin(angles)[:,None]*v, axis=1)**2
    low, high = np.argmin(values), np.argmax(values)
    grid = 2*np.pi*np.arange(256)/256
    sampled = np.linalg.norm(error + np.cos(grid)[:,None]*u + np.sin(grid)[:,None]*v, axis=1)**2
    tolerance = 1e-10 * (1 + values[high])
    if np.min(sampled) < values[low] - tolerance or np.max(sampled) > values[high] + tolerance:
        raise ArithmeticError("A sampled phase lies outside the computed extrema")
    return float(angles[low]), float(angles[high]), float(values[low]), float(values[high])


def fixed_design():
    instrument = Instrument(0.5)
    rows, curves = [], []
    full_indices = (instrument.full_indices, instrument.full_indices)
    for path in sorted((HERE / "data" / "extcce").glob("ext_*_high.npz")):
        case = path.stem.split("_")[1]
        with np.load(path) as source:
            data = dict(source)
        for start in (12, 16, 20):
            for sky in (0, 1):
                for inc in (60, 90):
                    columns, excitation, tau = right_side(data, instrument.t, start, np.deg2rad(inc),
                                                         sky, include_linear44=True)
                    q, q90, bases = mixed_waveforms(columns, excitation)
                    raw = columns[:, :, 25]
                    scale = 200 / np.linalg.norm(instrument.whiten_channels(raw[:, :, None], full_indices))
                    select = ("none", "tau", "190s")
                    for label, pos, indices in instrument.masks(tau, special=True):
                        if label not in select:
                            continue
                        design = instrument.whiten_channels(columns[:, :, :24], indices)
                        for family, last in FAMILIES.items():
                            projection, _ = basis_and_info(design[:, :last], design[:, 22:24])
                            for kind, baseline in bases.items():
                                # Computing the complete combined mean separately checks linearity.
                                signals = np.stack((baseline, q, q90, baseline+q, baseline-q, raw), axis=2)
                                w = scale * instrument.whiten_channels(signals, indices)
                                error, u, v, native, flip, original = (projection.T @ w).T
                                if not (np.allclose(native,error+u,rtol=1e-9,atol=2e-10)
                                        and np.allclose(flip,error-u,rtol=1e-9,atol=2e-10)):
                                    raise ArithmeticError("Direct co-injection and projected sum disagree")
                                if kind=="nr_phase_replacement" and not np.allclose(native,original,atol=2e-10):
                                    raise ArithmeticError("The native replacement must recover the original strain")
                                lo, hi, lam_lo, lam_hi = phase_extrema(error, u, v)
                                lam_e, lam_q = error@error, u@u
                                lam0, lampi, cross = native@native, flip@flip, 2*(error@u)
                                if not np.isclose(lam0-lampi, 2*cross, rtol=2e-8, atol=2e-8):
                                    raise ArithmeticError("Phase-reversal identity failed")
                                keys = dict(case=case,start_mf=start,sky=sky,inclination_deg=inc,
                                            family=family,mask=label,gap_start_tau=pos,construction=kind)
                                threshold = LAMBDA_80 * lam_e / FALSE_05
                                eligibility = {}
                                for name, value in [("isolated",lam_q),("native",lam0),
                                                    ("all_phases",lam_lo),("some_phase",lam_hi)]:
                                    eligibility["eligible_"+name] = (
                                        int(value>0 and value>=threshold) if kind=="angular_reinjection" else None)
                                rows.append({**keys,"lambda_residual":lam_e,"lambda_q_native":lam_q,
                                    "signed_cross_native":cross,"lambda_mix_native":lam0,"lambda_mix_flip":lampi,
                                    "min_phase_rad":lo,"max_phase_rad":hi,"lambda_mix_min":lam_lo,"lambda_mix_max":lam_hi,
                                    "p_baseline":ncx2.sf(CRITICAL,2,lam_e),"p_target_only":ncx2.sf(CRITICAL,2,lam_q),
                                    "p_mix_native":ncx2.sf(CRITICAL,2,lam0),"p_mix_flip":ncx2.sf(CRITICAL,2,lampi),
                                    "p_mix_min":ncx2.sf(CRITICAL,2,lam_lo),"p_mix_max":ncx2.sf(CRITICAL,2,lam_hi),
                                    **eligibility})
                                if (case in ("0001","0010") and start==16 and sky==0 and inc==60
                                        and label=="tau"):
                                    for degree in range(0,361,5):
                                        angle = np.deg2rad(degree)
                                        component = u*np.cos(angle) + v*np.sin(angle)
                                        inc_sum = lam_e + component@component
                                        mix = np.dot(error+component,error+component)
                                        curves.append({**keys,"phase_deg":degree,"lambda_q":component@component,
                                                     "lambda_e":lam_e,"lambda_incoherent_sum":inc_sum,"lambda_mix":mix,
                                                     "relative_interference":(mix-inc_sum)/inc_sum,
                                                     "p_mix":ncx2.sf(CRITICAL,2,mix)})
    write_rows("coherent_cells.csv", rows)
    write_rows("coherent_phase_curves.csv", curves)
    return rows


def finite_search():
    """Use the original grid thresholds on fresh paired draws for the combined inputs."""
    with (OUT/"search.csv").open(encoding="utf-8",newline="") as f:
        thresholds = {(r["case"],r["mask"],r["family"]):float(r["threshold"]) for r in csv.DictReader(f)}
    rng = np.random.default_rng(SEED)
    instrument = Instrument(0.5)
    full_sets = (instrument.full_indices,instrument.full_indices)
    theta = np.deg2rad(60)
    rows = []
    for case in ("0001","0010"):
        with np.load(HERE/"data"/"extcce"/f"ext_{case}_high.npz") as f, np.load(GRID) as grid:
            columns, b, tau = right_side(dict(f),instrument.t,16,theta,0,include_linear44=True)
            frequencies = grid["w_"+case]
        q, q90, baselines = mixed_waveforms(columns,b)
        raw = columns[:,:,25]
        scale = 200/np.linalg.norm(instrument.whiten_channels(raw[:,:,None],full_sets))
        for label,pos,idx in instrument.masks(tau,special=True):
            if label not in ("none","tau"):
                continue
            wd = instrument.whiten_channels(columns[:,:,:24],idx)
            for family,last in FAMILIES.items():
                profiled_bank = bank(instrument,idx,frequencies,theta,family)
                projection,_ = basis_and_info(wd[:,:last],wd[:,22:24])
                all_signals, names = [], []
                for kind, r in baselines.items():
                    w = scale*instrument.whiten_channels(np.stack((r,q,q90),axis=2),idx)
                    err, u, v = (projection.T@w).T
                    lo,hi,_,_ = phase_extrema(err,u,v)
                    for state,angle in [("baseline",None),("native",0.),("flip",np.pi),
                                        ("fixed_design_min",lo),("fixed_design_max",hi)]:
                        all_signals.append(r if angle is None else r+np.cos(angle)*q+np.sin(angle)*q90)
                        names.append((kind,state,angle))
                all_signals.append(raw)
                means = scale*instrument.whiten_channels(np.stack(all_signals,axis=2),idx)
                scores = search_scores(profiled_bank,means,rng,TRIALS)
                threshold = thresholds[case,label,family]
                decisions = scores > threshold
                original_index = names.index(("nr_phase_replacement","native",0.))
                if not np.array_equal(decisions[original_index],decisions[-1]):
                    raise ArithmeticError("Numerical-strain native replacement changed finite-search decisions")
                for j,(kind,state,angle) in enumerate(names):
                    null_index = next(i for i,n in enumerate(names) if n[:2]==(kind,"baseline"))
                    hits = decisions[j]
                    base = decisions[null_index]
                    rows.append(dict(case=case,mask=label,gap_start_tau=pos,family=family,construction=kind,
                                     input=state,phase_rad=angle,threshold=threshold,seed=SEED,
                                     draws=TRIALS,hits=int(hits.sum()),
                                     added_vs_baseline=int(np.sum(hits & ~base)),
                                     lost_vs_baseline=int(np.sum(base & ~hits))))
    write_rows("coherent_search.csv",rows)


def summarize(rows):
    summary = {}
    for label in ("none","tau","190s"):
        for family in FAMILIES:
            for kind in ("angular_reinjection","nr_phase_replacement"):
                selected = [r for r in rows if (r["mask"],r["family"],r["construction"])==(label,family,kind)]
                assert len(selected)==120
                rec={"cells":len(selected),
                     "native_constructive":sum(int(r["signed_cross_native"]>0) for r in selected),
                     "native_destructive":sum(int(r["signed_cross_native"]<0) for r in selected),
                     "native_below_baseline":sum(int(r["lambda_mix_native"]<r["lambda_residual"]) for r in selected)}
                if kind=="angular_reinjection":
                    for key in ("isolated","native","all_phases","some_phase"):
                        rec["eligible_"+key]=sum(r["eligible_"+key] for r in selected)
                for name in ("p_baseline","p_target_only","p_mix_native","p_mix_flip","p_mix_min","p_mix_max"):
                    rec[name+"_median"]=float(np.median([r[name] for r in selected]))
                summary[label+"_"+family+"_"+kind]=rec
    (OUT/"coherent_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    cells = fixed_design()
    finite_search()
    summarize(cells)
    print(f"Completed {len(cells)} fixed-design co-injection rows and the paired Kerr-grid tests.")
