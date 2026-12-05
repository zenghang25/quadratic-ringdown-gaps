"""Sensitivity of fixed-design A/E fits to Kerr linear-mode angular mixing.

The target, negative-m reflection convention, calibration, full NR and angular
control, detector geometry, covariance, masks and SNR scale come from the
baseline repro/ directory. All work runs on copies in a temporary folder.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile
from functools import lru_cache
from itertools import product

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True

import numpy as np
from scipy.stats import ncx2

SPIN_WEIGHT = -2
STEP = 1e-4


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def cell_key(row):
    return (row["case"], int(float(row["start_mf"])), int(row["sky"]),
            int(float(row["inclination_deg"])), row["family"], row["mask"])


def calculate(work):
    import qnm
    from qnm.angular import C_and_sep_const_closest
    from experiment import Instrument
    from geometry import fit_design
    from tdi import KERR, harmonic, modal_columns, right_side

    assert qnm.__version__ == "0.4.4"
    instrument = Instrument(0.5)
    t = instrument.t
    root = work / "repro"
    baselines = {cell_key(r): r for r in read_rows(root / "results" / "network.csv")
                 if r["level"] == "high" and float(r["dt_mf"]) == 0.5
                 and r["mask"] in ("tau", "190s") and float(r["gap_start_tau"]) == 3.0}
    refit_rows = read_rows(root / "results" / "overtone442_cells.csv")
    refit_ref = {(r["case"], int(r["start"]), int(r["sky"]), int(r["inc"]), r["mask"]): float(r["refit_share"])
                 for r in refit_rows if r["model"] == "nine_original" and float(r["dt"]) == 0.5}

    @lru_cache(maxsize=None)
    def mixing(ell, m, c):
        """Follow the eigenpair from spin zero. Keep the archived parent-harmonic amplitude."""
        lo = max(abs(SPIN_WEIGHT), abs(m))
        def solve(lmax):
            value = complex(ell * (ell + 1) - SPIN_WEIGHT * (SPIN_WEIGHT + 1))
            for fraction in (0.25, 0.5, 0.75, 1.0):
                value, coeff = C_and_sep_const_closest(value, SPIN_WEIGHT, fraction * c, m, lmax)
            assert abs(coeff[ell-lo]) > 0.75
            return coeff[:5-lo] / coeff[ell-lo]
        a, b = solve(12), solve(18)
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=3e-12)
        return b

    def angular_modes(omega, c, labels, theta, sky):
        columns = []
        for om, ck, (ell,m,_) in zip(omega, c, labels):
            degrees = list(range(max(2, m), 5))
            coeff = mixing(ell, m, ck)
            spherical = modal_columns(t, np.full(len(degrees), om), [(j, m) for j in degrees], theta, sky)
            # Each single spherical template already includes h_{l,-m}=(-1)^l conjugate(h_{lm}).
            columns.append(spherical @ coeff)
        return np.stack(columns, axis=-1)

    def active_amplitudes(data, start):
        modes = list(map(tuple, data["modes"]))
        ii = np.searchsorted(data["t"], start + t)
        np.testing.assert_allclose(data["t"][ii], start+t, rtol=0, atol=1e-10)
        omegas = data["omega"]
        def fit(lm, frequencies):
            z = np.exp(-1j * t[:,None] * frequencies)
            return np.linalg.lstsq(np.column_stack((z, np.ones(len(t)))), data["h"][ii,modes.index(lm)], rcond=None)[0][:-1]
        parent = fit((2,2), omegas[:2])
        fourth = fit((4,4), np.r_[omegas[2:4], 2*omegas[0]])
        return np.r_[parent,fourth[:2]], np.array([fourth[2].real, fourth[2].imag])

    def alternatives(data, theta, sky):
        a = float(data["spin"])
        omega = data["omega"]
        changed = angular_modes(omega, a*omega, KERR, theta, sky)
        # Dimensionless spin/frequency and the angular coefficients are unchanged
        # by a mass-only perturbation. The transfer and temporal exponential do change.
        om = omega[:4]
        plus_mass = angular_modes(om*(1-STEP), a*om, KERR[:4], theta, sky)
        minus_mass = angular_modes(om*(1+STEP), a*om, KERR[:4], theta, sky)
        fplus = om + STEP * data["domega"][:4]
        fminus = om - STEP * data["domega"][:4]
        plus_spin = angular_modes(fplus, (a+STEP)*fplus, KERR[:4], theta, sky)
        minus_spin = angular_modes(fminus, (a-STEP)*fminus, KERR[:4], theta, sky)
        return changed, ((plus_mass-minus_mass)/(2*STEP), (plus_spin-minus_spin)/(2*STEP))

    def endpoint(matrix, width, b):
        x, q = matrix[:,:width], matrix[:,22:24]
        residual, coeff, _ = fit_design(x, q)
        u, sv, _ = np.linalg.svd(residual, full_matrices=False)
        assert sv[-1] > 1e-10*sv[0]
        qb = residual @ b
        linear_old = matrix[:,24] - q@b
        null_res, _, _ = fit_design(x, linear_old[:,None])
        z_l = u.T @ linear_old
        z_q = u.T @ (q@b)
        z_inj = u.T @ matrix[:,24]
        np.testing.assert_allclose(z_q@z_q, qb@qb, rtol=1e-7, atol=1e-23)
        np.testing.assert_allclose(z_inj, z_l + z_q, rtol=1e-8, atol=1e-15)
        return dict(lam_old=float(z_inj@z_inj), lam_lin_old=float(z_l@z_l),
                    residual_fraction=float(np.linalg.norm(null_res)/np.linalg.norm(linear_old)),
                    lam=float(qb @ qb), beta=coeff@b, x=x, signal=q@b,
                    no4=float(np.linalg.norm(u.T @ matrix[:,26])**2))

    # Fix the spherical convention sign: the positive ell+1 recurrence coefficient
    # of cos(theta) agrees with the angular basis used by qnm.
    for ell,m,_ in KERR:
        if ell < 2 or abs(m) > ell: continue
        theta = np.deg2rad(60)
        s = SPIN_WEIGHT
        def up(j):
            return np.sqrt(((j+1)**2-m*m)*((j+1)**2-s*s))/((j+1)*np.sqrt((2*j+1)*(2*j+3)))
        y = harmonic(ell,m,theta)
        rhs = up(ell)*harmonic(ell+1,m,theta) - m*s/(ell*(ell+1))*y
        if ell>max(abs(s),abs(m)): rhs += up(ell-1)*harmonic(ell-1,m,theta)
        np.testing.assert_allclose(np.cos(theta)*y,rhs,atol=2e-14)

    # Directly reconstruct the two polarizations, including conjugate negative-m
    # components, at the physical retarded times of every A/E tap. This
    # independently checks the coherent summation of complex angular weights.
    from tdi import taps
    with np.load(root/"data"/"extcce"/"ext_0001_high.npz") as trial:
        spin=float(trial["spin"])
        omega=trial["omega"]
    for index,inc,sky in product((0,6,7,8),(60,90),(0,1)):
        ell,m,_=KERR[index]
        om=omega[index]
        coeff=mixing(ell,m,spin*om)
        angle=np.deg2rad(inc)
        delays,response=taps(sky)
        u=t[None,:7]-delays[:,None]
        z=(0.83+0.41j)*np.exp(-1j*om*u)
        h=np.zeros_like(z)
        for lprime,v in zip(range(max(2,m),5),coeff):
            positive=v*z
            h+=harmonic(lprime,m,angle)*positive
            h+=(-1)**lprime*harmonic(lprime,-m,angle)*positive.conjugate()
        direct=np.einsum("dc,dt->ct",response[:,:,0],h.real)-np.einsum("dc,dt->ct",response[:,:,1],h.imag)
        angular=angular_modes([om],[spin*om],[KERR[index]],angle,sky)
        analytic=np.real((0.83+0.41j)*angular[:,:7,0])
        np.testing.assert_allclose(direct,analytic,rtol=1e-11,atol=1e-13)

    rows=[]
    for file in sorted((root / "data" / "extcce").glob("*_high.npz")):
        case = file.stem.split("_")[1]
        with np.load(file) as ar: data=dict(ar)
        for inc,sky in product((60,90),(0,1)):
            theta=np.deg2rad(inc)
            changed, deriv=alternatives(data,theta,sky)
            for start in (12,16,20):
                raw,b,tau = right_side(data,t,start,theta,sky)
                active,q_b = active_amplitudes(data,start)
                np.testing.assert_allclose(q_b,b,atol=2e-13)
                adjusted=raw.copy()
                adjusted[:,:,2:6]=changed[:,:,:4].real
                adjusted[:,:,6:10]=-changed[:,:,:4].imag
                adjusted[:,:,12:17]=changed[:,:,4:].real
                adjusted[:,:,17:22]=-changed[:,:,4:].imag
                recentered=adjusted.copy()
                for k,delta in enumerate(deriv):
                    recentered[:,:,10+k]=(delta @ active).real
                results={}
                for model,cols in (("spherical",raw),("mixed_frozen_tangents",adjusted),("mixed_updated_tangents",recentered)):
                    wf=instrument.whiten_channels(cols,(instrument.full_indices,instrument.full_indices))
                    scale=200**2/float(wf[:,25]@wf[:,25])
                    for mask,pos,obs in instrument.masks(tau,special=True):
                        if mask not in ("190s","tau"): continue
                        assert pos==3.0
                        wo=instrument.whiten_channels(cols,obs)
                        for family,width in (("core",12),("extended",22)):
                            full,cut=endpoint(wf,width,b),endpoint(wo,width,b)
                            lost=full["lam"]-cut["lam"]
                            frozen=cut["signal"]-cut["x"]@full["beta"]
                            refit=(float(frozen@frozen)-cut["lam"])/lost
                            assert 0 <= refit <= 1 and 0 < cut["lam"] <= full["lam"]
                            out=dict(case=case,start_mf=start,inc=inc,sky=sky,family=family,mask=mask,model=model,
                                     retention=cut["lam"]/full["lam"],refit_share=refit,
                                     lambda_full_200=scale*full["lam"],lambda_gap_200=scale*cut["lam"],
                                     angular_rejection_gap=float(ncx2.sf(-2*np.log(.01),2,scale*cut["no4"])))
                            for record, ep in (('F',full),('O',cut)):
                                out['residual_ratio_'+record]=ep['residual_fraction']
                                out['old_linear_lambda_'+record]=scale*ep['lam_lin_old']
                                out['old_injection_lambda_'+record]=scale*ep['lam_old']
                                if model=='spherical' or inc==90:
                                    assert ep['residual_fraction'] < 1e-9
                                    np.testing.assert_allclose(ep['lam_old'],ep['lam'],rtol=1e-7)
                            if model=='spherical':
                                ref=baselines[(case,start,sky,inc,family,mask)]
                                np.testing.assert_allclose([out['retention'],out['lambda_gap_200'],out['angular_rejection_gap']],
                                                           [float(ref[k]) for k in ('retained_independent','controlled_lambda_at_200','no4_false_at_200')],
                                                           rtol=2e-8,atol=1e-10)
                                if family=='extended':
                                    np.testing.assert_allclose(refit,refit_ref[(case,start,sky,inc,mask)],rtol=1e-8,atol=1e-10)
                                results[(mask,family)]=out
                            elif model=='mixed_frozen_tangents' and inc==90:
                                # Edge-on reflection removes the cross polarization. At fixed
                                # tangents the complex rescaling of each free mode preserves its span.
                                old=results[(mask,family)]
                                for k in ('retention','lambda_gap_200','angular_rejection_gap'):
                                    np.testing.assert_allclose(out[k],old[k],rtol=3e-7,atol=1e-9)
                            rows.append(out)
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('baseline',type=Path,help='repository root directory containing repro/ (or zip archive)')
    p.add_argument('output',type=Path,help='folder for CSV and summary JSON')
    args=p.parse_args()
    with TemporaryDirectory(prefix='angular_mixing_') as temp:
        work=Path(temp)
        os.environ.setdefault('NUMBA_CACHE_DIR',str(work/'numba'))
        os.environ.setdefault('QNMCACHEDIR',str(work/'qnm'))
        os.environ.setdefault('MPLCONFIGDIR',str(work/'matplotlib'))
        if args.baseline.is_dir():
            shutil.copytree(args.baseline/'repro', work/'repro')
        else:
            with ZipFile(args.baseline) as z: z.extractall(work)
        sys.path.insert(0,str(work/'repro'))
        rows=calculate(work)
    assert len(rows)==1440
    dest=args.output;dest.mkdir(parents=True,exist_ok=True)
    with (dest/'angular_cells.csv').open('w',encoding='utf-8',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    groups=[]
    for inc,family,mask,model in product(('all',60,90),('core','extended'),('190s','tau'),
                                          ('spherical','mixed_frozen_tangents','mixed_updated_tangents')):
        group=[r for r in rows if (inc=='all' or r['inc']==inc) and (r['family'],r['mask'],r['model'])==(family,mask,model)]
        assert len(group)==(120 if inc=='all' else 60)
        groups.append(dict(inclination=inc,family=family,mask=mask,model=model,n=len(group),
                           median={k:float(np.median([r[k] for r in group])) for k in
                                   ('retention','refit_share','lambda_full_200','lambda_gap_200','angular_rejection_gap')},
                           majority=sum(r['refit_share']>.5 for r in group)))
    (dest/'angular_summary.json').write_text(json.dumps(groups,indent=2),encoding='utf-8')
    for g in groups:
        if (g['family'],g['mask']) in [('extended','190s'),('core','tau'),('extended','tau')] and g['inclination'] in ('all',60):
            print(g['inclination'],g['family'],g['mask'],g['model'],g['n'],*(round(100*g['median'][k],3) for k in
                       ('retention','refit_share','angular_rejection_gap')),g['majority'])

if __name__=='__main__':
    main()

