"""Second numerical path for the deletion identities, power estimates and search counts.

Shared inputs are the extracted waveforms, response, noise covariance,
template grid and random streams. The fits, survival probability, and bank scoring
are implemented here independently of the SVD routines used in the scientific analysis.
"""
from pilot import HERE, TIME, SEED, DRAWS, MSUN_SECONDS, waveform, noise_covariance
from tdi import right_side, modal_columns, covariance, KERR, MASS_SEC

import csv
import json
import math
import numpy as np
from scipy.linalg import cholesky, eigh, lstsq, qr, solve_triangular
from scipy.optimize import brentq, minimize_scalar

OUT = HERE/"results"
ALPHA = 0.01
CUT = -2*math.log(ALPHA)


def table(name):
    with (OUT/name).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def lower_solve(l, y):
    return solve_triangular(l, y, lower=True, check_finite=False)


def orthogonal(x):
    scaled = x / np.linalg.norm(x,axis=0)
    u,r = qr(scaled,mode="economic",check_finite=False)
    if np.min(np.abs(np.diag(r))) < 1e-10:
        raise ValueError("Unresolved QR rank in alternate fit")
    return u


def survive_2df(lam):
    # Poisson mixture of even-dimensional central chi squares. Only used for Table I.
    mu = lam/2
    weight = math.exp(-mu)
    central_term = central_tail = math.exp(-CUT/2)
    survival = weight * central_tail
    for k in range(1,150):
        weight *= mu/k
        central_term *= (CUT/2)/k
        central_tail += central_term
        survival += weight*central_tail
        if k>mu and weight<1e-18:
            break
    return survival


def scalar_blocks():
    reference = table("scalar_blocks.csv")
    cov = noise_covariance(3e6,"rcl")
    l = cholesky(cov,lower=True)
    inv_l = lower_solve(l,np.eye(len(cov)))
    max_identity = max_split = max_reference = 0.
    for case in ("0305","2420","2423"):
        for start in (12,16,20):
            w = waveform(case,start)
            x,q = w["tangent"],w["quad"]
            xw,qw = lower_solve(l,x),lower_solve(l,q)
            u = orthogonal(xw)
            # The precision after profiling the full nuisance model.
            residual_operator = inv_l - u @ (u.T @ inv_l)
            precision = residual_operator.T @ residual_operator
            residual = residual_operator @ q
            moment = residual_operator.T @ residual
            full = residual.T @ residual
            bf = lstsq(xw,qw,lapack_driver="gelsy")[0]
            b = lstsq(q,w["q"],lapack_driver="gelsy")[0]
            denom = b @ full @ b
            for record in (r for r in reference if r["case"]==case and int(r["start"])==start):
                pos = float(record["pos"])*w["tau"]
                width = w["tau"] if record["width"]=="one_tau" else 190/(3e6*MSUN_SECONDS)
                gap = np.flatnonzero((TIME>=pos)&(TIME<pos+width))
                keep = np.setdiff1d(np.arange(len(TIME)),gap)
                perm = np.r_[keep,gap]
                lp = cholesky(cov[np.ix_(perm,perm)],lower=True)
                whiten_x, whiten_q = lower_solve(lp,x[perm]), lower_solve(lp,q[perm])
                xo,qo = whiten_x[:len(keep)],whiten_q[:len(keep)]
                bo = lstsq(xo,qo,lapack_driver="gelsy")[0]
                ro = qo - xo@bo
                part = ro.T@ro
                # Allow the missing entries arbitrary means, profile them last.
                lost = moment[gap].T @ np.linalg.solve(precision[np.ix_(gap,gap)],moment[gap])
                frozen_residual = (whiten_q-whiten_x@bf)[len(keep):]
                refit = xo@(bf-bo)
                direct, release = frozen_residual.T@frozen_residual, refit.T@refit
                max_identity=max(max_identity,np.linalg.norm(lost-(full-part))/np.linalg.norm(full))
                max_split=max(max_split,np.linalg.norm(lost-direct-release)/np.linalg.norm(full))
                ev=eigh(part,full,eigvals_only=True)
                estimates={"retain":b@part@b/denom,"phase_min":ev[0],"phase_max":ev[1],
                           "lost_innovation":b@direct@b/denom,"lost_refit":b@release@b/denom}
                max_reference=max(max_reference,max(abs(v-float(record[k])) for k,v in estimates.items()))
    if max(max_identity,max_split,max_reference)>1e-7:
        raise ValueError("Precision elimination and direct refits disagree")
    return dict(cases=len(reference),relative_precision_identity_error=max_identity,
                relative_split_error=max_split,reported_fraction_max_abs_error=max_reference)


def scalar_power():
    w=waveform("0305",12)
    c=noise_covariance(3e6,"rcl")
    lfull=cholesky(c,lower=True)
    target=brentq(lambda lam:survive_2df(lam)-0.8,0,45)
    rng=np.random.default_rng(SEED)
    original=json.loads((OUT/"checks.json").read_text(encoding="utf-8"))["monte_carlo"]
    checks=[]
    definitions=[("none",0.,0.),("early_internal",.5,w["tau"]),("late_internal",3.,w["tau"]),
                 ("late_190s",3.,190/(3e6*MSUN_SECONDS))]
    for (label,start,width),old in zip(definitions,original,strict=True):
        keep=np.flatnonzero((TIME<start*w["tau"])|(TIME>=start*w["tau"]+width))
        factor=cholesky(c[np.ix_(keep,keep)],lower=True)
        x=lower_solve(factor,w["tangent"][keep])
        q=lower_solve(factor,w["quad"][keep])
        y=lower_solve(factor,w["signal"][keep])
        u=orthogonal(np.column_stack((x,q)))[:,-2:]
        dist=(u.T@y)@(u.T@y)
        if label=="none":
            full_dist, full_all=dist,y@y
        amp_fixed=np.sqrt(target/full_dist)
        amp_matched=amp_fixed*np.sqrt(full_all/(y@y))
        rates=[survive_2df(a*a*dist) for a in (amp_fixed,amp_matched)]
        counts=np.zeros(2,int)
        for offset in range(0,DRAWS,500):
            noise=lfull@rng.standard_normal((len(TIME),min(500,DRAWS-offset)))
            p=u.T@lower_solve(factor,noise[keep])
            for i,a in enumerate((amp_fixed,amp_matched)):
                counts[i]+=np.sum(np.sum((p+a*(u.T@y)[:,None])**2,axis=0)>CUT)
        assert old["mask"]==label and list(counts)==[old["fixed_source_hits"],old["matched_hits"]]
        assert np.allclose(rates,[old["expected_power_fixed_source"],old["expected_power"]],atol=1e-10,rtol=0)
        checks.append(dict(mask=label,fixed_poisson=rates[0],matched_poisson=rates[1],
                           fixed_QR_hits=int(counts[0]),matched_QR_hits=int(counts[1])))
    return checks


def channel_whiten(y, kept, factors):
    return np.concatenate([lower_solve(f,y[j,idx]) for j,(idx,f) in enumerate(zip(kept,factors))],axis=0)


def direct_bank(t,theta,grid,family,kept,factors):
    # Separately QR-factor each complete hypothesis at each spectral point.
    q0,q1=[],[]
    lm=[(l,m) for l,m,n in KERR]+[(4,4)]
    offsets=np.broadcast_to(np.eye(2)[:,None,:],(2,len(t),2))
    total=4 if family=="core" else 9
    for omega in grid:
        for mass in (0.96,0.98,1.,1.02,1.04):
            z=modal_columns(t,omega/mass,lm,theta,0)
            null=np.concatenate((offsets,z[:,:,:total].real,-z[:,:,:total].imag),axis=2)
            extended=np.concatenate((null,z[:,:,9:10].real,-z[:,:,9:10].imag),axis=2)
            q0.append(orthogonal(channel_whiten(null,kept,factors)).T)
            q1.append(orthogonal(channel_whiten(extended,kept,factors)).T)
    return np.stack(q0),np.stack(q1)


def score_draws(models,means,generator,n):
    # The independently maximized fitted norms share the same data norm.
    # Their difference is the difference of the two minimized squared residuals.
    bases=[b.reshape(-1,b.shape[-1]) for b in models]
    shapes=[b.shape[:2] for b in models]
    shifts=[(b@means).reshape(*shape,-1) for b,shape in zip(bases,shapes)]
    result=np.empty((means.shape[1],n))
    for off in range(0,n,256):
        k=min(256,n-off)
        draw=generator.normal(size=(means.shape[0],k))
        noise=[(b@draw).reshape(*shape,k) for b,shape in zip(bases,shapes)]
        for col in range(means.shape[1]):
            best=[np.max(np.sum((p+shift[:,:,col,None])**2,axis=1),axis=0) for p,shift in zip(noise,shifts)]
            result[col,off:off+k]=best[1]-best[0]
    return result


def audit_searches():
    original={(r["case"],r["mask"],r["family"]):r for r in table("search.csv")}
    paired={(r["case"],r["mask"],r["family"],r["construction"],r["input"]):r for r in table("coherent_search.csv")}
    t=np.arange(0,96,.5)
    cov=covariance(t)
    rng_first=np.random.default_rng(2031206)
    rng_joint=np.random.default_rng(620261203)
    theta=np.pi/3
    reports=[]
    for case in ("0001","0010"):
        with np.load(HERE/"data"/"extcce"/f"ext_{case}_high.npz") as f, np.load(HERE/"data"/"extcce"/"search_frequencies.npz") as g:
            cols,b,tau=right_side(dict(f),t,16,theta,0,include_linear44=True)
            grid=g["w_"+case]
        all_idx=np.arange(len(t))
        full_l=cholesky(cov,lower=True)
        scale=200/np.linalg.norm(channel_whiten(cols[:,:,25:26],[all_idx]*2,[full_l]*2))
        candidate=cols[:,:,22]*b[0]+cols[:,:,23]*b[1]
        for label,idx in (("none",all_idx),("tau",np.flatnonzero((t<3*tau)|(t>=4*tau)))):
            factors=[cholesky(cov[np.ix_(idx,idx)],lower=True)]*2
            kept=[idx]*2
            references=(cols[:,:,26]+cols[:,:,28],cols[:,:,25]-candidate)
            joint_samples=[m for ref in references for m in (ref,ref+candidate,ref-candidate)]
            joint_mean=scale*channel_whiten(np.stack(joint_samples,axis=2),kept,factors)
            old_mean=scale*channel_whiten(np.stack((cols[:,:,24]-candidate,cols[:,:,24],cols[:,:,26]),axis=2),kept,factors)
            for family in ("core","extended"):
                key=(case,label,family)
                old=original[key]
                models=direct_bank(t,theta,grid,family,kept,factors)
                train=score_draws(models,old_mean[:,:1],rng_first,8192)[0]
                cut=float(np.partition(train,math.ceil(8193*.99)-1)[math.ceil(8193*.99)-1])
                counts=np.sum(score_draws(models,old_mean,rng_first,8192)>cut,axis=1)
                expected=[int(old[k]) for k in ("calibrated_null_count","controlled_count","angular_null_count")]
                assert list(counts)==expected and abs(cut-float(old["threshold"]))<1e-6
                decisions=score_draws(models,joint_mean,rng_joint,8192)>cut
                joint_counts=[]
                for block,kind in enumerate(("angular_reinjection","nr_phase_replacement")):
                    base=decisions[3*block]
                    for j,state in enumerate(("baseline","native","flip")):
                        hits=decisions[3*block+j]
                        expected=paired[key+(kind,state)]
                        triple=[int(hits.sum()),int((hits&~base).sum()),int((base&~hits).sum())]
                        assert triple==[int(expected[k]) for k in ("hits","added_vs_baseline","lost_vs_baseline")]
                        joint_counts.append(triple[0])
                reports.append(dict(case=case,mask=label,family=family,QR_threshold=cut,
                                    threshold_difference=cut-float(old["threshold"]),
                                    table_II_counts=counts.tolist(),coherent_native_flip_checks=joint_counts))
    return reports


def refine_extrema(err,u,v):
    # Independent of the production quartic: sample the circle, then minimize locally.
    def objective(angle):
        z=err+u*np.cos(angle)+v*np.sin(angle)
        return float(z@z)
    angles=np.arange(256)*2*np.pi/256
    values=np.sum((err+np.cos(angles)[:,None]*u+np.sin(angles)[:,None]*v)**2,axis=1)
    step=2*np.pi/256
    result=[]
    for sign in (1,-1):
        mid=angles[np.argmin(sign*values)]
        fit=minimize_scalar(lambda angle:sign*objective(angle),bounds=(mid-step,mid+step),method="bounded",
                            options={"xatol":1e-10})
        result.append(sign*fit.fun)
    return result


def audit_coherent_cells():
    records={(r["case"],int(r["start_mf"]),int(r["sky"]),int(r["inclination_deg"]),
              r["family"],r["mask"],r["construction"]):r for r in table("coherent_cells.csv")}
    net={(r["case"],int(r["start_mf"]),int(r["sky"]),int(r["inclination_deg"]),r["family"],r["mask"]):r
         for r in table("network.csv") if r["mask"]=="none" or (r["mask"] in ("tau","190s") and float(r["gap_start_tau"])==3.)}
    t=np.arange(0,96,.5)
    cov=covariance(t)
    full_l=cholesky(cov,lower=True)
    all_idx=np.arange(len(t))
    seen=0
    max_coherent=max_geom=0.
    for path in sorted((HERE/"data"/"extcce").glob("ext_*_high.npz")):
        case=path.stem.split("_")[1]
        with np.load(path) as file: data=dict(file)
        for start in (12,16,20):
            for sky in (0,1):
                for inc in (60,90):
                    cols,b,tau=right_side(data,t,start,np.deg2rad(inc),sky,include_linear44=True)
                    scale=200/np.linalg.norm(channel_whiten(cols[:,:,25:26],[all_idx]*2,[full_l]*2))
                    full={}
                    for label,width in (("none",0.),("tau",tau),("190s",190/MASS_SEC)):
                        idx=np.flatnonzero((t<3*tau)|(t>=3*tau+width))
                        factor=cholesky(cov[np.ix_(idx,idx)],lower=True)
                        w=scale*channel_whiten(cols,[idx]*2,[factor]*2)
                        q=w[:,22:24]@b
                        q90=w[:,22:24]@np.array([-b[1],b[0]])
                        for family,last in (("core",12),("extended",22)):
                            extra=orthogonal(np.column_stack((w[:,:last],w[:,22:24])))[:,-2:]
                            u=extra.T@q
                            v=extra.T@q90
                            if label=="none":
                                full[family]=(q@q,u@u)
                            key=(case,start,sky,inc,family,label)
                            nr=net[key]
                            max_geom=max(max_geom,abs(q@q/full[family][0]-float(nr["retained_q"])),
                                         abs(u@u/full[family][1]-float(nr["retained_independent"])))
                            for kind,r in (("angular_reinjection",w[:,26]+w[:,28]),
                                           ("nr_phase_replacement",w[:,25]-q)):
                                old=records[key+(kind,)]
                                err=extra.T@r
                                low,high=refine_extrema(err,u,v)
                                vals={"lambda_mix_min":low,"lambda_mix_max":high,
                                      "lambda_mix_native":np.linalg.norm(extra.T@(r+q))**2,
                                      "lambda_mix_flip":np.linalg.norm(extra.T@(r-q))**2,
                                      "signed_cross_native":2*(err@u)}
                                max_coherent=max(max_coherent,max(abs(x-float(old[k]))/(1+abs(x)) for k,x in vals.items()))
                                seen+=1
    if seen!=len(records) or max_coherent>2e-7 or max_geom>1e-7:
        raise ArithmeticError("Alternate fixed-design checks fail")
    return dict(coherent_rows=seen,max_error_divided_by_one_plus_magnitude=max_coherent,
                network_rows=len(net),largest_absolute_retention_error=max_geom)


if __name__=="__main__":
    result={"method":"Full precision elimination; Householder QR; Poisson-mixture survival; separate QR fits of both Kerr-bank hypotheses using shared inputs and seeds.",
            "deletion":scalar_blocks(),"scalar_table":scalar_power(),"network_and_phase":audit_coherent_cells(),
            "Kerr_search":audit_searches()}
    (OUT/"identity_checks.json").write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print("Alternative deletion, power, network and finite-search checks passed.")
