"""Paired cadence diagnostic for a continuous, finite-exposure TDI A/E measurement."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import scipy
from scipy.interpolate import BSpline, CubicSpline
from scipy.linalg import cholesky, eigh, qr, solve_triangular, toeplitz
from scipy.stats import ncx2

WIDTH = 0.25  # one box, in redshifted-remnant time units
DURATION = 96.
PERIOD = 16384.  # covariance frequency quadrature spacing = 1/(PERIOD*M)
FINE_DT, COARSE_DT = 0.25, 0.5
CRITICAL = -2*np.log(.01)
GAUSS_X, GAUSS_W = np.polynomial.legendre.leggauss(4)
KERNEL = BSpline.basis_element(np.arange(5.),extrapolate=False)


def ae_psd(f):
    """Continuous, one-sided equal-arm secondary-noise PSD in fractional-frequency units."""
    from tdi import ARM, C_LIGHT
    pos = np.where(f==0,1.,f)
    x=2*np.pi*pos*ARM
    co=np.cos(x)
    oms=(1.5e-11)**2*(1+(.002/pos)**4)*(2*np.pi*pos/C_LIGHT)**2
    acc=(3e-15)**2*(1+(.0004/pos)**2)*(1+(pos/.008)**4)/(2*np.pi*pos*C_LIGHT)**2
    psd=32*np.sin(2*x)**2*np.sin(x)**2*(4*(1+co+co**2)*acc+(2+co)*oms)
    dc=1536*(2*np.pi*ARM)**4*(3e-15*.0004/(2*np.pi*C_LIGHT))**2
    return np.where(f==0,dc,psd)


def original_variance():
    from tdi import MASS_SEC
    f=np.fft.rfftfreq(32768, COARSE_DT*MASS_SEC)
    s=ae_psd(f)
    s[0]=s[1]  # low-frequency convention matching the unfiltered baseline
    return np.trapezoid(s,f)


def covariance_lags(dt,period,tail,unit):
    from tdi import MASS_SEC
    nfft=round(period/dt)
    fs=1/(dt*MASS_SEC)
    f=np.fft.rfftfreq(nfft,dt*MASS_SEC)
    cutoff=tail/(FINE_DT*MASS_SEC)
    def observed(freq):
        # The transfer phase is common to both endpoints of the covariance.
        return np.where(freq<=cutoff,ae_psd(freq)*np.sinc(freq*WIDTH*MASS_SEC)**8,0.)
    spectrum=observed(f)
    for k in range(1,int(np.ceil(cutoff/fs))+1):
        spectrum+=observed(k*fs+f)+observed(k*fs-f)
    return np.fft.irfft(spectrum,nfft)[:round(DURATION/dt)]*(.5*fs/unit)


def relative(a,b):
    return float(np.linalg.norm(a-b)/max(np.linalg.norm(a),np.linalg.norm(b),np.finfo(float).tiny))


def whiten(factor,mat):
    return solve_triangular(factor,mat,lower=True,check_finite=False)


def covariance_audit(lags):
    c=toeplitz(lags)
    factor=cholesky(c,lower=True)
    eigen=eigh(c,eigvals_only=True,check_finite=False)
    return dict(condition=float(eigen[-1]/eigen[0]), min_eigenvalue=float(eigen[0]),
                max_eigenvalue=float(eigen[-1]), relative_factor_residual=relative(factor@factor.T,c))


def whitened_perturbation(reference,test):
    c=toeplitz(reference)
    l=cholesky(c,lower=True)
    diff=whiten(l,whiten(l,toeplitz(test)-c).T)
    return float(np.max(np.abs(eigh((diff+diff.T)/2,eigvals_only=True))))


def above_nyquist_fraction(dt,variance):
    from tdi import MASS_SEC
    f=np.fft.rfftfreq(32768,dt*MASS_SEC)
    inband=np.trapezoid(ae_psd(f)*np.sinc(f*WIDTH*MASS_SEC)**8,f)
    return float(1-inband/variance)


def source_amplitudes(data,start):
    t=np.arange(0.,DURATION,COARSE_DT)
    frequencies=np.r_[data["omega"],2*data["omega"][0]]
    z=np.exp(-1j*t[:,None]*frequencies)
    idx=np.searchsorted(data["t"],start+t)
    assert np.all(data["t"][idx]==start+t)
    modes=list(map(tuple,data["modes"]))
    amps=np.zeros(len(frequencies),complex)
    for lm,columns in [((2,2),[0,1]),((4,4),[2,3,9])]:
        x=np.column_stack((z[:,columns],np.ones(len(t))))
        amps[columns]=np.linalg.lstsq(x,data["h"][idx,modes.index(lm)],rcond=None)[0][:-1]
    return amps


def filtered_nr(data,start,t,theta,sky):
    from tdi import harmonic,taps
    modes=data["modes"]
    assert np.all(np.diff(data["t"])==.125)
    h=data["h"]*np.array([harmonic(l,m,theta) for l,m in modes])
    src=CubicSpline(data["t"],np.column_stack((h.sum(axis=1),h[:,abs(modes[:,1])!=4].sum(axis=1))),extrapolate=False)
    delays,weights=taps(sky)
    out=np.zeros((2,len(t),2))
    source_min,source_max=start+t[0]-delays.max()-4*WIDTH,start+t[-1]-delays.min()
    if source_min<src.x[0] or source_max>src.x[-1]:
        raise ValueError("Archive does not span the TDI and exposure history")
    for delay,weight in zip(delays,weights):
        # For both grids every time t is a multiple of the spline knot spacing.
        # Split at every knot of the spline and at each cubic exposure breakpoint.
        inside=np.mod(start-delay-src.x[0],.125)+.125*np.arange(9)
        breaks=np.unique(np.r_[np.arange(5)*WIDTH,inside[(inside>0)&(inside<4*WIDTH)]])
        mid=(breaks[:-1]+breaks[1:])/2
        half=np.diff(breaks)/2
        lag=(mid[:,None]+half[:,None]*GAUSS_X).ravel()
        quad=(half[:,None]*GAUSS_W).ravel()*KERNEL(lag/WIDTH)/WIDTH
        assert abs(quad.sum()-1)<2e-13
        latent=src(start+t[:,None]-delay-lag)
        hbar=np.einsum("tuk,u->tk",latent,quad)
        out+=weight[:,0,None,None]*hbar.real-weight[:,1,None,None]*hbar.imag
    return out,source_min,source_max


def filtered_columns(data,start,t,theta,sky,amps):
    from tdi import KERR,modal_columns
    omega=np.r_[data["omega"],2*data["omega"][0]]
    lm=[m[:2] for m in KERR]+[(4,4)]
    def modes(w,indices):
        box=np.expm1(1j*w*WIDTH)/(1j*w*WIDTH)
        return modal_columns(t,w,indices,theta,sky)*box**4
    ae=modes(omega,lm)
    offsets=np.broadcast_to(np.eye(2)[:,None,:],(2,len(t),2))
    parts=[offsets,ae[:,:,:4].real,-ae[:,:,:4].imag]
    for direction in (-omega[:4],data["domega"][:4]):
        step=1e-4
        plus=modes(omega[:4]+step*direction,lm[:4])
        minus=modes(omega[:4]-step*direction,lm[:4])
        parts.append((((plus-minus)@amps[:4]).real/(2*step))[:,:,None])
    raw,lo,hi=filtered_nr(data,start,t,theta,sky)
    parts+=[ae[:,:,4:9].real,-ae[:,:,4:9].imag,ae[:,:,9:10].real,-ae[:,:,9:10].imag,raw]
    return np.concatenate(parts,axis=2),lo,hi


def fit(w,b,nx):
    x=w[:,:nx]
    q=w[:,22:24]
    null=w[:,25]
    scale=np.linalg.norm(x,axis=0)
    unit=x/scale
    u,s,vt=np.linalg.svd(unit,full_matrices=False)
    if s[-1]/s[0]<np.finfo(float).eps*max(x.shape):
        raise ArithmeticError("Unresolved nuisance column")
    residual=q-u@(u.T@q)
    target=residual@b
    uq,sq,_=np.linalg.svd(residual,full_matrices=False)
    if sq[-1]/sq[0]<np.finfo(float).eps*len(x):
        raise ArithmeticError("Unresolved residual quadrature")
    beta=(vt.T@((u.T@(q@b))/s))/scale
    lam=target@target
    null_noncentral=np.linalg.norm(uq.T@null)**2
    # Pivoted Householder QR, including a separate target-basis factorization.
    qx,_,_=qr(unit,mode="economic",pivoting=True,check_finite=False)
    alt=q-qx@(qx.T@q)
    qa,_,_=qr(alt,mode="economic",pivoting=True,check_finite=False)
    la=np.linalg.norm(alt@b)**2
    na=np.linalg.norm(qa.T@null)**2
    diag=dict(cond_x=float(s[0]/s[-1]),cond_residual_quadratures=float(sq[0]/sq[-1]),
              rel_lambda_qr=abs(la-lam)/lam,rel_null_qr=abs(na-null_noncentral)/max(na,null_noncentral,1e-30),
              residual_orthogonality=np.linalg.norm(u.T@residual)/np.linalg.norm(residual))
    return lam,null_noncentral,beta,diag


def metrics(cols,cov,t,indices,b,brightness,nx):
    def white(idx):
        f=cholesky(cov[np.ix_(idx,idx)],lower=True)
        return np.vstack([whiten(f,ch[idx]) for ch in cols])
    allw=white(np.arange(len(t)))
    keptw=white(indices)
    lf,ef,bf,df=fit(allw,b,nx)
    lo,eo,bo,do=fit(keptw,b,nx)
    frozen=np.linalg.norm(keptw[:,22:24]@b-keptw[:,:nx]@bf)**2
    release=np.linalg.norm(keptw[:,:nx]@(bo-bf))**2
    loss=lf-lo
    assert 0<loss<lf and frozen<=lf*(1+1e-10) and frozen>=lo*(1-1e-10)
    qf=np.linalg.norm(allw[:,22:24]@b)**2
    qo=np.linalg.norm(keptw[:,22:24]@b)**2
    row=dict(lambda_full=lf*brightness,lambda_gap=lo*brightness,
             conditional_loss=(lf-frozen)*brightness,refit_loss=release*brightness,
             retention=lo/lf,refit_share=release/loss,isolated_retention=qo/qf,
             nr_full_snr=np.linalg.norm(allw[:,24])*np.sqrt(brightness),
             null_lambda_full=ef*brightness,null_lambda_gap=eo*brightness,
             null_p_full=ncx2.sf(CRITICAL,2,ef*brightness),null_p_gap=ncx2.sf(CRITICAL,2,eo*brightness),
             power_full=ncx2.sf(CRITICAL,2,lf*brightness),power_gap=ncx2.sf(CRITICAL,2,lo*brightness))
    diag={k:max(df[k],do[k]) for k in df}
    diag["loss_identity_error_over_full"]=abs(frozen-lo-release)/lf
    return row,diag


def dump_csv(path,rows):
    with path.open("w",encoding="utf8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(repro,output):
    sys.path.insert(0,str(repro))
    from tdi import MASS_SEC,right_side,covariance
    output.mkdir(parents=True,exist_ok=True)
    unit=original_variance()
    lags={dt:covariance_lags(dt,PERIOD,32,unit) for dt in (COARSE_DT,FINE_DT)}
    refined=covariance_lags(FINE_DT,2*PERIOD,64,unit)
    tail_refined=covariance_lags(FINE_DT,PERIOD,64,unit)
    cov={dt:toeplitz(l) for dt,l in lags.items()}
    fine=FINE_DT
    n=len(lags[fine])
    errors=dict(covariance_submatrix_rel=relative(cov[COARSE_DT],cov[fine][::2,::2]),
                fft_refinement_whitened=whitened_perturbation(lags[fine],refined),
                upper_limit_refinement_whitened=whitened_perturbation(lags[fine],tail_refined))
    audit={str(dt):covariance_audit(l) for dt,l in lags.items()}
    for dt,l in lags.items():
        audit[str(dt)]["filtered_variance_above_nyquist_fraction"]=above_nyquist_fraction(dt,l[0]*unit)
    dump_csv(output/"covariance_lags.csv",[dict(lag_M=j*fine,common_cov=lags[fine][j],
             refined_cov=refined[j],coarse_independent=lags[COARSE_DT][j//2] if j%2==0 else "") for j in range(n)])
    times={dt:np.arange(0,DURATION,dt) for dt in lags}
    base_chol=cholesky(covariance(times[COARSE_DT]),lower=True)
    result=[]
    archives=sorted((repro/"data"/"extcce").glob("ext_*_high.npz"))
    assert len(archives)==10
    hist_lo,hist_hi=np.inf,-np.inf
    for archive in archives:
        case=archive.stem.split("_")[1]
        with np.load(archive) as f:
            source=dict(f)
        for start in (12,16,20):
            amps=source_amplitudes(source,start)
            b=np.r_[amps[-1].real,amps[-1].imag]
            for sky in (0,1):
                for inc in (60,90):
                    theta=np.deg2rad(inc)
                    base,b_ref,tau=right_side(source,times[COARSE_DT],start,theta,sky)
                    assert np.allclose(b,b_ref,rtol=3e-13,atol=1e-17)
                    brightness=200.**2/sum(np.linalg.norm(whiten(base_chol,ch[:,25]))**2 for ch in base)
                    data={}
                    for dt,t in times.items():
                        data[dt],lo,hi=filtered_columns(source,start,t,theta,sky,amps)
                        hist_lo,hist_hi=min(lo,hist_lo),max(hi,hist_hi)
                    bounds=(relative(data[COARSE_DT][:,:,i],data[fine][:,::2,i]) for i in range(26))
                    errors["shared_signal_max_column_rel"]=max(errors.get("shared_signal_max_column_rel",0.),*bounds)
                    for mask,width in (("tau",tau),("190s",190/MASS_SEC)):
                        kept={dt:np.flatnonzero((t<3*tau)|(t>=3*tau+width)) for dt,t in times.items()}
                        assert np.array_equal(2*kept[COARSE_DT],kept[fine][kept[fine]%2==0])
                        for family,nx in (("four",12),("nine",22)):
                            pair={}
                            for dt in (COARSE_DT,fine):
                                row,diag=metrics(data[dt],cov[dt],times[dt],kept[dt],b,brightness,nx)
                                pair[dt]=row
                                for k,v in diag.items():
                                    errors[k]=max(errors.get(k,0),float(v))
                                result.append(dict(case=case,start=start,sky=sky,inc=inc,family=family,
                                       mask=mask,dt_M=dt,brightness_squared=brightness,gap_start_M=3*tau,
                                       gap_stop_M=3*tau+width,n_kept=len(kept[dt]),**row))
                            shared,_=metrics(data[fine][:,::2],cov[fine][::2,::2],times[fine][::2],kept[COARSE_DT],b,brightness,nx)
                            for k,v in shared.items():
                                other=pair[COARSE_DT][k]
                                err=abs(v-other)/max(1.,abs(v),abs(other))
                                errors["shared_statistics_scaled"]=max(errors.get("shared_statistics_scaled",0.),err)
                            for k in ("lambda_full","lambda_gap"):
                                if pair[fine][k] < pair[COARSE_DT][k]*(1-1e-9):
                                    raise ArithmeticError(("nested samples decrease information",case,mask,k))
        print(f"Completed {case} ({len(result)} rows).",flush=True)
    assert len(result)==960
    assert errors["fft_refinement_whitened"]<1e-5 and errors["shared_statistics_scaled"]<1e-7
    assert errors["rel_lambda_qr"]<1e-7 and errors["rel_null_qr"]<1e-5
    digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    groups={}
    for dt in times:
        for family in ("four","nine"):
            for mask in ("tau","190s"):
                group=[r for r in result if (r["dt_M"],r["family"],r["mask"])==(dt,family,mask)]
                assert len(group)==120
                groups[f"{family}/{mask}/{dt}"]={"n":len(group),
                    "medians":{k:float(np.median([r[k] for r in group])) for k in row},
                    "refit_majority":sum(int(r["refit_share"]>.5) for r in group),
                    "null_above_five_percent":sum(int(r["null_p_gap"]>.05) for r in group)}
    summary=dict(model="continuous one-sided baseline A/E secondary noise, four causal unit-area boxes preceding the output mask",
                 box_width_M=WIDTH,history_M=4*WIDTH,mass_seconds=MASS_SEC,baseline_variance=unit,
                 original_coarse_snr=200.,noise_threshold=CRITICAL,cutoff_hz=32/(fine*MASS_SEC),
                 frequency_step_hz=1/(PERIOD*MASS_SEC),source_time_span_M=[hist_lo,hist_hi],
                 covariance=audit,errors=errors,versions=dict(numpy=np.__version__,scipy=scipy.__version__),
                 input_sha256={p.name:digest(p) for p in [*archives,repro/"tdi.py",repro/"geometry.py"]},groups=groups)
    dump_csv(output/"common_observation_cells.csv",result)
    (output/"common_observation_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline",type=Path,required=True,help="Repository root directory (containing repro/)")
    parser.add_argument("--output",type=Path,default=Path(__file__).resolve().parent/"results")
    args=parser.parse_args()
    run((args.baseline/"repro").resolve(),args.output.resolve())
