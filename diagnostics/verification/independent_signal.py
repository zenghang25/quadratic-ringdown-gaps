"""Check continuous exposure on the numerical strain, analytic modes and their tangents.

The independent evaluator samples the unfiltered baseline A/E responses inside
each exposure. It integrates with composite Simpson quadrature and a
truncated-power representation of the kernel. No filter weights or filtered
mode columns from the candidate calculation enter the reference integral.
"""
import argparse
import json
import os
from pathlib import Path
import sys
from math import comb

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.integrate import simpson
from scipy.interpolate import CubicSpline


HERE = Path(__file__).resolve().parent
SAMPLE_TIMES = np.array([0., 12.25, 48., 95.75])
CASE, START, INCLINATION, SKY = "0012", 12., 60., 1
WIDTH = .25
N_LAGS = 2049


def fit_original_amplitudes(data, frequencies):
    """Fit the original two source harmonics on the shared coarse grid."""
    t = np.arange(0., 96., .5)
    knots = np.searchsorted(data["t"], START + t)
    assert np.array_equal(data["t"][knots], START+t)
    amp = np.zeros(len(frequencies), complex)
    source_modes = list(map(tuple, data["modes"]))
    for harmonic, modes in [((2,2),[0,1]), ((4,4),[2,3,9])]:
        waves = np.exp(-1j * t[:,None] * frequencies[modes])
        design = np.column_stack((waves, np.ones(len(t))))
        y = data["h"][knots, source_modes.index(harmonic)]
        amp[modes] = np.linalg.lstsq(design, y, rcond=None)[0][:-1]
    return amp


def explicit_kernel(lag):
    u = lag / WIDTH
    return sum((-1)**k * comb(4,k) * np.maximum(u-k, 0.)**3 for k in range(5)) / (6*WIDTH)


def direct_integrals(tdi, data, amp, frequencies):
    theta = np.deg2rad(INCLINATION)
    lag = np.linspace(0., 4*WIDTH, N_LAGS)
    kernel = explicit_kernel(lag)
    assert abs(simpson(kernel,x=lag)-1) < 1e-13
    harmonics = data["h"] * np.array([tdi.harmonic(l,m,theta) for l,m in data["modes"]])
    raw = harmonics.sum(axis=1)
    angular = harmonics[:,abs(data["modes"][:,1])!=4].sum(axis=1)
    spline = CubicSpline(data["t"], np.column_stack((raw,angular)), extrapolate=False)
    mode_indices = [k[:2] for k in tdi.KERR] + [(4,4)]
    columns = []
    for sample_time in SAMPLE_TIMES:
        t = sample_time-lag
        modal = tdi.modal_columns(t, frequencies, mode_indices, theta, SKY)
        strains = tdi.strain_response(spline, START, t, SKY)
        blocks = [np.broadcast_to(np.eye(2)[:,None,:], (2,len(t),2)),
                  modal[:,:,:4].real,-modal[:,:,:4].imag]
        for direction in (-frequencies[:4], data["domega"][:4]):
            step = 1.e-4
            plus = tdi.modal_columns(t,frequencies[:4]+step*direction,mode_indices[:4],theta,SKY)
            minus = tdi.modal_columns(t,frequencies[:4]-step*direction,mode_indices[:4],theta,SKY)
            blocks.append((((plus-minus) @ amp[:4]).real/(2*step))[:,:,None])
        blocks.extend([modal[:,:,4:9].real,-modal[:,:,4:9].imag,
                       modal[:,:,9:10].real,-modal[:,:,9:10].imag,strains])
        integrand = np.concatenate(blocks,axis=2) * kernel[None,:,None]
        columns.append(simpson(integrand,x=lag,axis=1))
    return np.stack(columns,axis=1)


def check(baseline):
    sys.path.insert(0,str(baseline/"repro"))
    sys.path.insert(0,str(HERE.parent/"common_observation"))
    import tdi
    import common_observation as production

    with np.load(baseline/"repro"/"data"/"extcce"/f"ext_{CASE}_high.npz") as record:
        data = dict(record)
    frequencies = np.r_[data["omega"],2*data["omega"][0]]
    amp = fit_original_amplitudes(data, frequencies)
    assert np.allclose(amp,production.source_amplitudes(data,START),rtol=1e-12,atol=1e-17)
    target,_,_ = production.filtered_columns(data,START,SAMPLE_TIMES,np.deg2rad(INCLINATION),SKY,amp)
    reference = direct_integrals(tdi, data, amp, frequencies)
    relative = np.linalg.norm(reference-target, axis=(0,1))/np.linalg.norm(reference,axis=(0,1))
    assert np.all(np.isfinite(relative)) and relative.max()<1e-8
    lookback = tdi.taps(SKY)[0].max() + 4*WIDTH
    return {"case":CASE, "start_M":START, "inclination_deg":INCLINATION, "sky_index":SKY,
            "sample_times_M":SAMPLE_TIMES.tolist(), "box_width_M":WIDTH, "quadrature_nodes":N_LAGS,
            "upstream_shared":"Unfiltered baseline TDI response, source data and Kerr frequencies",
            "independent_reference":"Simpson integral of unfiltered TDI columns under a truncated-power cubic kernel",
            "column_errors_L2_over_channels_and_sample_times":relative.tolist(),
            "max_offsets_and_modal_relative_error":float(np.r_[relative[:10],relative[12:24]].max()),
            "log_mass_tangent_relative_error":float(relative[10]),"spin_tangent_relative_error":float(relative[11]),
            "full_nr_relative_error":float(relative[24]),"angular_control_relative_error":float(relative[25]),
            "largest_pre_fit_lookback_M":float(lookback),
            "largest_analytic_mode_growth_over_this_lookback":float(np.exp(-min(frequencies.imag)*lookback))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",type=Path,required=True,help="Repository root directory (containing repro/)")
    parser.add_argument("--output",type=Path,default=HERE/"independent_signal.json")
    args = parser.parse_args()
    result = check(args.baseline.resolve())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_bytes((json.dumps(result,indent=2)+"\n").encode())
    print(json.dumps(result,indent=2))
