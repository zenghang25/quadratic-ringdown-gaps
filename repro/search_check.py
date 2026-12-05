"""Independently calibrate a discrete Kerr-template search in the A/E channels."""
from pilot import HERE, ALPHA
from experiment import Instrument, write_rows
from tdi import KERR, modal_columns, right_side
from geometry import basis_and_info

import argparse
import math
import numpy as np

CASES = ("0001", "0010")
GRID = HERE/"data"/"extcce"/"search_frequencies.npz"
MASS_RATIOS = np.array([0.96,0.98,1.0,1.02,1.04])
SPIN_OFFSETS = np.array([-0.06,-0.03,0.0,0.03,0.06])
N = 8192


def build_grid():
    import qnm
    data = {}
    for case in CASES:
        with np.load(HERE/"data"/"extcce"/f"ext_{case}_high.npz") as src:
            spins = float(src["spin"]) + SPIN_OFFSETS
        frequencies = []
        for spin in spins:
            row = [qnm.modes_cache(s=-2,l=l,m=m,n=n)(a=float(spin))[0] for l,m,n in KERR]
            frequencies.append(row+[2*row[0]])
        data["w_"+case]=np.array(frequencies)
    np.savez_compressed(GRID,**data)


def bank(ins,indices,frequencies,theta,family):
    bases = []
    tangent_free = np.broadcast_to(np.eye(2)[:,None,:],(2,len(ins.t),2))
    lm = [(l,m) for l,m,n in KERR]+[(4,4)]
    k = 4 if family=="core" else 9
    for ws in frequencies:
        for ratio in MASS_RATIOS:
            h = modal_columns(ins.t,ws/ratio,lm,theta,0)
            x = np.concatenate((tangent_free,h[:,:,:k].real,-h[:,:,:k].imag,
                                h[:,:,9:10].real,-h[:,:,9:10].imag),axis=2)
            w = ins.whiten_channels(x,indices)
            u,sv,_=np.linalg.svd(w[:,:-2]/np.linalg.norm(w[:,:-2],axis=0),full_matrices=False)
            if sv[-1]<1e-10*sv[0]:
                raise ValueError("Degenerate grid template")
            extra,_=basis_and_info(w[:,:-2],w[:,-2:])
            bases.append(np.column_stack((u,extra)).T)
    return np.stack(bases)


def search_scores(bases,means,rng,n):
    nodes,dim,nsamples = bases.shape
    flat=bases.reshape(nodes*dim,nsamples)
    shifts=(flat@means).reshape(nodes,dim,-1)
    ans=np.empty((means.shape[1],n))
    for offset in range(0,n,256):
        size=min(256,n-offset)
        noise=(flat@rng.normal(size=(nsamples,size))).reshape(nodes,dim,size)
        for j in range(means.shape[1]):
            score=noise+shifts[:,:,j,None]
            null=np.sum(score[:,:-2]**2,axis=1)
            alt=null+np.sum(score[:,-2:]**2,axis=1)
            ans[j,offset:offset+size]=np.max(alt,axis=0)-np.max(null,axis=0)
    return ans


def calibrate():
    ins=Instrument(0.5)
    rng=np.random.default_rng(2031206)
    theta=np.deg2rad(60)
    rows=[]
    for case in CASES:
        with np.load(HERE/"data"/"extcce"/f"ext_{case}_high.npz") as f, np.load(GRID) as grid:
            data=dict(f)
            freqs=grid["w_"+case]
        assert np.allclose(freqs[2,:9],data["omega"])
        columns,b,tau=right_side(data,ins.t,16,theta,0)
        full=ins.whiten_channels(columns,(ins.full_indices,ins.full_indices))
        scale=200/np.linalg.norm(full[:,25])
        for label,_,idx in ins.masks(tau,True):
            if label not in ("none","tau"):
                continue
            w=ins.whiten_channels(columns,idx)
            means=scale*np.column_stack((w[:,24]-w[:,22:24]@b,w[:,24],w[:,26]))
            for family in ("core","extended"):
                bases=bank(ins,idx,freqs,theta,family)
                training=search_scores(bases,means[:,:1],rng,N)[0]
                critical=np.sort(training)[math.ceil((N+1)*(1-ALPHA))-1]
                eval_scores=search_scores(bases,means,rng,N)
                counts=np.sum(eval_scores>critical,axis=1)
                rows.append(dict(case=case,mask=label,family=family,threshold=critical,n_train=N,n_test=N,seed=2031206,
                                 calibrated_null_count=counts[0],controlled_count=counts[1],angular_null_count=counts[2]))
    write_rows("search.csv",rows)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--make-grid",action="store_true")
    args=p.parse_args()
    if args.make_grid:
        build_grid()
    calibrate()
    print("Saved independently trained and tested 25-template searches.")
