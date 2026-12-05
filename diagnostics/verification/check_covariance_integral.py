"""Independent cosine quadrature of the filtered output covariance (no FFT or alias sum).

Use --reference for a two-column CSV of time lag in remnant-mass units and covariance
in units of the unfiltered continuous variance up to the coarse Nyquist frequency.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import cholesky, eigvalsh, solve_triangular, toeplitz

T_M = 3.e6 * 4.92549095e-6
LIGHT = 299792458.
T_ARM = 2.5e9 / LIGHT
LAGS = np.arange(384) / 4


def psd(u):
    f = u / T_M
    w = 2*np.pi*f
    x = w*T_ARM
    c = np.cos(x)
    optical = (1.5e-11*w/LIGHT)**2 * (1+(.002/f)**4)
    acceleration = (3e-15/(w*LIGHT))**2 * (1+(.0004/f)**2) * (1+(f/.008)**4)
    return 32*np.sin(2*x)**2*np.sin(x)**2 * (4*(1+c+c**2)*acceleration+(2+c)*optical)


def cosine_integral(lo, hi, nodes, filtered=True):
    abscissae, weights = leggauss(nodes)
    edges = np.linspace(lo,hi,int((hi-lo)*16)+1)
    half = np.diff(edges)/2
    u = (edges[:-1,None]+half[:,None]*(1+abscissae)).ravel()
    measure = (half[:,None]*weights).ravel()*psd(u)/T_M
    if not filtered:
        return float(measure.sum())
    measure *= np.sinc(u*.25)**8
    result = np.zeros(len(LAGS))
    for i in range(0,len(u),1024):
        block = slice(i,i+1024)
        result += measure[block]@np.cos(2*np.pi*u[block,None]*LAGS)
    return result


def covariance_error(value, reference):
    delta=toeplitz(value-reference)
    factor=cholesky(toeplitz(reference),lower=True)
    white=solve_triangular(factor,delta,lower=True)
    white=solve_triangular(factor,white.T,lower=True).T
    ev=eigvalsh((white+white.T)/2)
    return {"max_absolute_lag":float(abs(value-reference).max()),
            "relative_covariance_operator_norm":float(abs(ev).max())}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path)
    parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parent)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    base=cosine_integral(0,1,32,False)
    coarse=cosine_integral(0,32,24)/base
    fine=cosine_integral(0,32,36)/base
    result={"coarse_band_unfiltered_variance":base,"lag_step_M":.25,"lag_count":len(LAGS),
            "quadrature_24_vs_36":covariance_error(coarse,fine)}
    for lo,hi in [(32,64),(64,128),(128,256),(256,512)]:
        longer=fine+cosine_integral(lo,hi,28)/base
        result[f"upper_limit_{lo}_vs_{hi}_cycles_per_M"]=covariance_error(fine,longer)
        fine=longer
    result["filtered_variance_over_original_variance"]=float(fine[0])
    result["condition_number_fine"]=float(np.linalg.cond(toeplitz(fine)))
    np.savetxt(args.output/"independent_lags.csv", np.c_[LAGS,fine], header="lag_M,covariance",comments="",delimiter=",",fmt="%.17g")
    if args.reference:
        other=np.loadtxt(args.reference,delimiter=",",skiprows=1,usecols=(0,1))
        if not np.array_equal(other[:,0],LAGS):
            raise ValueError("Unexpected lag grid")
        result["production_comparison"]=covariance_error(other[:,1],fine)
        result["production_normalized_shape"]=covariance_error(other[:,1]/other[0,1],fine/fine[0])
    (args.output/"quadrature.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    main()
