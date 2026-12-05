"""Compute block deletions, independent ExtCCE tests and finite-arm A/E controls."""
from pilot import HERE, TIME, LAMBDA_80, ALPHA, CRITICAL, waveform, noise_covariance, observed_samples

import csv
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.linalg import block_diag, cholesky
from scipy.stats import ncx2

from geometry import basis_and_info, block_loss, phase_bounds, whiten
from tdi import MASS_SEC, covariance, right_side, taps, modal_columns, harmonic

OUT = HERE / "results"
OUT.mkdir(exist_ok=True)


def write_rows(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def scalar_deletions():
    rows = []
    cov = noise_covariance(3e6, "rcl")
    for case in ("0305","2420","2423"):
        for start in (12,16,20):
            w = waveform(case,start)
            q, x = w["quad"], w["tangent"]
            beta = np.linalg.lstsq(q,w["q"],rcond=None)[0]
            for pos in np.arange(0,5.01,0.25):
                for label,width in (("one_tau",w["tau"]),("190s",190/MASS_SEC)):
                    kept = observed_samples(pos,width,w["tau"])
                    full, part, direct, refit, err = block_loss(cov,x,q,kept)
                    denom = beta @ full @ beta
                    lo,hi = phase_bounds(part,full)
                    rows.append(dict(case=case,start=start,pos=pos,width=label,
                                     retain=beta@part@beta/denom,phase_min=lo,phase_max=hi,
                                     lost_innovation=beta@direct@beta/denom,
                                     lost_refit=beta@refit@beta/denom,identity_error=err))
    write_rows("scalar_blocks.csv",rows)


class Instrument:
    def __init__(self, dt):
        self.t = np.arange(0,96,dt)
        self.cov = covariance(self.t)
        self.full_indices = tuple(range(len(self.t)))
        self.factor = lru_cache(maxsize=192)(self.factor_uncached)

    def factor_uncached(self, idx):
        return cholesky(self.cov[np.ix_(idx,idx)],lower=True)

    def masks(self, tau, special=False):
        t = self.t
        yield "none",0.0,(self.full_indices,self.full_indices)
        for label,width,positions in [("tau",tau,[3.0] if special else np.arange(0,5.01,0.5)),
                                      ("190s",190/MASS_SEC,[3.0] if special else [0.5,1.5,3.0]),
                                      ("A_only",tau,[3.0])]:
            for pos in positions:
                idx = tuple(np.flatnonzero((t<pos*tau)|(t>=pos*tau+width)))
                yield label,float(pos),(idx,self.full_indices if label=="A_only" else idx)

    def whiten_channels(self, columns, indices):
        return np.vstack([whiten(self.factor(idx),columns[j,list(idx)]) for j,idx in enumerate(indices)])


def metrics(w, b, family):
    # 2 DC offsets, 8 base quadratures, 2 Kerr tangents, 10 extra quadratures,
    # 2 target quadratures, the controlled injection, and three NR projections.
    x = w[:,:12] if family=="core" else w[:,:22]
    q, y, raw, no4, only22 = w[:,22:24],w[:,24],w[:,25],w[:,26],w[:,27]
    u,j = basis_and_info(x,q)
    proj = u.T @ np.column_stack((raw,no4,only22))
    return dict(j=j, u=u, q2=np.linalg.norm(q@b)**2, independent=b@j@b,
                planted2=y@y,nr2=raw@raw, nr_excess=proj[:,0]@proj[:,0],
                null_excess=proj[:,1]@proj[:,1], only22_excess=proj[:,2]@proj[:,2])


def run_network(ins, files, starts=(12,16,20), skies=(0,1), inclinations=(60,90), special=False):
    rows = []
    for path in files:
        _,case,level = path.stem.split("_")
        with np.load(path) as source:
            data = dict(source)
        for start in starts:
            for sky in skies:
                for inc in inclinations:
                    cols,b,tau = right_side(data,ins.t,start,np.deg2rad(inc),sky)
                    full = {}
                    for label,pos,indices in ins.masks(tau,special):
                        w = ins.whiten_channels(cols,indices)
                        for family in ("core","extended"):
                            p = metrics(w,b,family)
                            if label=="none":
                                full[family] = p
                            f = full[family]
                            lo,hi = phase_bounds(p["j"],f["j"])
                            clean200 = 200**2 / f["nr2"]
                            ratio = p["independent"]/f["independent"]
                            if not lo-1e-7 <= ratio <= hi+1e-7:
                                raise AssertionError("Excitation outside the phase envelope")
                            rows.append(dict(case=case,level=level,start_mf=start,sky=sky,inclination_deg=inc,
                                    family=family,mask=label,gap_start_tau=pos,dt_mf=ins.t[1],
                                    removed_A=len(ins.t)-len(indices[0]),removed_E=len(ins.t)-len(indices[1]),
                                    retained_total=p["planted2"]/f["planted2"],retained_q=p["q2"]/f["q2"],
                                    retained_independent=ratio,phase_min=lo,phase_max=hi,
                                    independent_fraction_no_gap=f["independent"]/f["q2"],
                                    nr_gain_ratio=p["nr_excess"]/f["nr_excess"],
                                    controlled_lambda_at_200=clean200*p["independent"],
                                    nr_lambda_at_200=clean200*p["nr_excess"],
                                    no4_lambda_at_200=clean200*p["null_excess"],
                                    no4_false_at_200=ncx2.sf(CRITICAL,2,clean200*p["null_excess"]),
                                    only22_false_at_200=ncx2.sf(CRITICAL,2,clean200*p["only22_excess"]),
                                    controlled_power_at_200=ncx2.sf(CRITICAL,2,clean200*p["independent"]),
                                    controlled_rho80_no_gap=np.sqrt(LAMBDA_80*f["planted2"]/f["independent"])))
    return rows


def independent_checks(ins):
    from scipy.interpolate import CubicSpline
    from tdi import strain_response
    # Verify harmonic normalization and a face-on angular null.
    for theta in (0.,0.5,1.1,np.pi/2):
        for ell in range(2,5):
            norm = sum(harmonic(ell,m,theta)**2 for m in range(-ell,ell+1))
            assert np.isclose(norm,(2*ell+1)/(4*np.pi))
    assert abs(harmonic(4,4,0.0))<1e-14
    # Time-retarded finite-arm response vs a complex-frequency transfer evaluation.
    omega = np.array([0.7-0.08j])
    theta, sky, a, start = 0.81,1,0.45-0.13j,12.
    fine = np.arange(-5,124.001,0.025)
    z = a*np.exp(-1j*omega[0]*(fine-start))
    h = harmonic(2,2,theta)*z+harmonic(2,-2,theta)*z.conjugate()
    direct = strain_response(CubicSpline(fine,h[:,None],axis=0),start,ins.t,sky)[:,:,0]
    analytic = (a*modal_columns(ins.t,omega,[(2,2)],theta,sky)[:,:,0]).real
    response_error = np.linalg.norm(analytic-direct)/np.linalg.norm(analytic)
    assert response_error<2e-7
    rng = np.random.default_rng(251203)
    n = len(ins.t)
    full_idx = (ins.full_indices,ins.full_indices)
    chol = ins.factor(ins.full_indices)
    mc = []
    with np.load(HERE/"data"/"extcce"/"ext_0010_high.npz") as source:
        cols,b,tau = right_side(dict(source),ins.t,16,np.deg2rad(60),0)
    for family in ("core","extended"):
        f = metrics(ins.whiten_channels(cols,full_idx),b,family)
        for label,pos,idxs in ins.masks(tau,True):
            if label not in ("none","tau"):
                continue
            w = ins.whiten_channels(cols,idxs)
            p = metrics(w,b,family)
            # Controlled signal brightness has full-data power 0.8, held fixed after deletion.
            amp = np.sqrt(LAMBDA_80/f["independent"])
            scale_nr = 200/np.sqrt(f["nr2"])
            signals = np.column_stack((amp*(w[:,24]-w[:,22:24]@b),amp*w[:,24],scale_nr*w[:,26]))
            shifts = p["u"].T @ signals
            rates = ncx2.sf(CRITICAL,2,np.sum(shifts**2,axis=0))
            counts = np.zeros(3,int)
            for _ in range(32):
                pieces = []
                for idx in idxs:
                    white = rng.standard_normal((n,256))
                    pieces.append(whiten(ins.factor(idx),(chol@white)[list(idx)]))
                score = p["u"].T @ np.vstack(pieces)
                for j in range(3):
                    counts[j] += np.sum(np.sum((score+shifts[:,j,None])**2,axis=0)>CRITICAL)
            for j,name in enumerate(("in_family_null","controlled_signal","angular_null")):
                se = np.sqrt(rates[j]*(1-rates[j])/8192)
                assert abs(counts[j]/8192-rates[j])<6*se+1/8192
                mc.append(dict(family=family,mask=label,kind=name,n=8192,exceedances=int(counts[j]),
                               predicted=float(rates[j])))
    # Direct predictive update at a network gap, with both channels retained in C.
    known = cols.reshape(2*n,-1)
    selected = next(z[2] for z in ins.masks(tau,True) if z[0]=="tau")
    keep = np.r_[np.array(selected[0]),n+np.array(selected[1])]
    _,_,_,_,identity_error=block_loss(block_diag(ins.cov,ins.cov),known[:,:22],known[:,22:24],keep)
    return dict(seed=251203,response_relative_error=response_error,network_block_identity_relative_error=identity_error,
                condition_covariance=np.linalg.cond(ins.cov),noise_mc=mc)


if __name__=="__main__":
    scalar_deletions()
    files=sorted((HERE/"data"/"extcce").glob("ext_*_high.npz"))
    if len(files)!=10:
        raise ValueError("Expected the ten aligned ExtCCE cases")
    ins=Instrument(0.5)
    write_rows("network.csv",run_network(ins,files))
    checkfiles=[HERE/"data"/"extcce"/f"ext_{case}_{lev}.npz" for case in ("0001","0010") for lev in ("high","lower")]
    convergence=[]
    for step in (0.5,0.25):
        convergence.extend(run_network(Instrument(step),checkfiles,starts=(16,),skies=(0,),
                                       inclinations=(60,),special=True))
    write_rows("convergence.csv",convergence)
    checks=independent_checks(ins)
    (OUT/"network_checks.json").write_text(json.dumps(checks,indent=2)+"\n",encoding="utf-8")
    print("Completed 10-source A/E grid, resolution and cadence tests, and noise controls.")
