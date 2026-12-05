"""Regenerate the manuscript's vector figures and numerical summary."""
from pilot import HERE, CRITICAL

import csv
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq
from scipy.stats import ncx2

OUT=HERE/"results"
FIG=HERE.parent/"figures"
FIG.mkdir(exist_ok=True)
BLUE,TEAL,ORANGE,GRAY="#244868","#007A72","#B34D20","#65727A"
plt.rcParams.update({"font.family":"STIXGeneral","mathtext.fontset":"stix","font.size":9.2,
                     "axes.labelsize":9.6,"legend.fontsize":8.3,"axes.linewidth":0.75,
                     "xtick.labelsize":8.2,"ytick.labelsize":8.2,"pdf.fonttype":42,
                     "axes.spines.top":False,"axes.spines.right":False,"figure.dpi":170})


def read(name):
    with (OUT/name).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def pick(rows,**values):
    return [r for r in rows if all(r[k]==str(v) for k,v in values.items())]


def vec(rows,key):
    return np.array([float(r[key]) for r in rows])


def clean(ax):
    ax.grid(axis="y",color="#dee3e5",lw=.65)
    ax.set_axisbelow(True)
    ax.tick_params(direction="out",length=3)


def save(fig,name):
    fig.savefig(FIG/(name+".pdf"),bbox_inches="tight",pad_inches=.035,
                metadata={"Creator":"Matplotlib","CreationDate":None,"ModDate":None})
    plt.close(fig)


def figure_one():
    a=pick(read("scan.csv"),sxs_id="0305",start_mf=12,noise="rcl",nuisance="tangent",
           mass_z_msun=3000000,width_label="one_tau")
    b=pick(read("scalar_blocks.csv"),case="0305",start=12,width="one_tau")
    t=vec(b,"pos");fig,ax=plt.subplots(1,2,figsize=(7.02,2.57),layout="constrained")
    ax[0].fill_between(t,vec(b,"phase_min"),vec(b,"phase_max"),color="#c7dce7",label="All quadratic phases")
    ax[0].plot(t,vec(a,"retain_q_sq"),ls="--",c=TEAL,label="Isolated quadratic SNR²")
    ax[0].plot(t,vec(a,"retain_total_sq"),ls=":",lw=1.8,c=GRAY,label="Total SNR²")
    ax[0].plot(t,vec(b,"retain"),c=BLUE,lw=1.8,label="Distinguishable component")
    ax[0].set(ylabel="Fraction retained",title="(a)   Information retained")
    ax[0].legend(loc="lower right",frameon=False,handlelength=1.9,labelspacing=.17)
    direct,refit=vec(b,"lost_innovation"),vec(b,"lost_refit")
    ax[1].fill_between(t,0,direct,color="#9dc6ba",label="Conditional residual at full fit")
    ax[1].fill_between(t,direct,direct+refit,color="#efd0ae",label="Gain from refitting")
    ax[1].plot(t,direct+refit,c=ORANGE,lw=1.7,label="Total loss")
    ax[1].set(ylabel="Fraction of full information lost",title="(b)   Cost of the missing block")
    ax[1].legend(loc="upper right",frameon=False,handlelength=1.8,labelspacing=.18)
    for axis in ax:
        axis.axvline(3,c=GRAY,lw=.65,ls=":")
        axis.set(xlim=(0,5),ylim=(0,1.04),xlabel=r"Gap start after fit onset   [$\tau_Q$]")
        clean(axis)
    save(fig,"block_loss")


def figure_two(net):
    parts=read("extended_network_cells.csv")
    fig,axes=plt.subplots(2,2,figsize=(7.06,3.95),layout="constrained",
                          sharex="col",sharey="row",gridspec_kw={"height_ratios":(1.2,1)})
    for col,(mask,title) in enumerate([("tau",r"(a)   Gap width $\tau_Q$"),("190s","(b)   Gap width 190 s")]):
        ax=axes[0,col]
        rows=pick(net,family="extended",mask=mask,gap_start_tau=3.0)
        cases=sorted({r["case"] for r in rows})
        for offset,key,color,marker,lab in [(-.11,"retained_q",TEAL,"o","Isolated quadratic SNR²"),
                                            (.11,"retained_independent",ORANGE,"s","Distinguishable component")]:
            y=np.array([np.quantile(vec(pick(rows,case=c),key),[0,.5,1]) for c in cases]).T
            ax.errorbar(np.arange(10)+offset,y[1],yerr=np.vstack((y[1]-y[0],y[2]-y[1])),
                        fmt=marker,ms=3.6,color=color,mfc="white" if offset<0 else color,
                        lw=0.9,capsize=1.8,label=lab)
        ax.set(title=title,ylim=(0,1.04))
        loss_ax=axes[1,col]
        sample=pick(parts,family="extended",mask=mask,gap_start_tau=3.0)
        if len(sample)!=120:
            raise ValueError("Expected 12 measurements for each of 10 sources.")
        for j,case in enumerate(cases):
            group=sorted(pick(sample,case=case),key=lambda x:(int(x["start_mf"]),int(x["sky"]),int(x["inclination_deg"])))
            if len(group)!=12:
                raise ValueError("Incomplete source group in the deletion calculation.")
            share=vec(group,"refit_share_of_lost")
            loss_ax.scatter(j+np.linspace(-.20,.20,len(share)),share,s=6.5,
                            facecolors="#9ab0bb",edgecolors="none",zorder=2)
            loss_ax.hlines(np.median(share),j-.26,j+.26,color=BLUE,lw=2,zorder=3)
        majority=np.count_nonzero(vec(sample,"refit_share_of_lost")>.5)
        panel="c" if col==0 else "d"
        loss_ax.set(title=f"({panel})   Refit share above 1/2 in {majority}/120",
                    ylim=(0,1.02),yticks=[0,.25,.5,.75,1],
                    xticks=np.arange(10),xticklabels=[c[-2:] for c in cases],
                    xlabel="ExtCCE simulation ID (last two digits)")
        for pane in (ax,loss_ax):
            pane.axvline(6.5,lw=.7,ls=":",c=GRAY)
            clean(pane)
        loss_ax.axhline(.5,color=GRAY,lw=.8,ls="--",zorder=1)
    axes[0,0].set_ylabel("Fraction retained")
    axes[1,0].set_ylabel("Refit share of loss")
    axes[0,0].legend(loc="lower left",frameon=False,fontsize=7.7)
    save(fig,"network_retention")


def figure_three(net):
    fig,axes=plt.subplots(2,2,figsize=(7.0,3.85),sharex="col",layout="constrained",
                          gridspec_kw={"height_ratios":(1.7,1)})
    rho=np.linspace(0,320,121)
    groups=[("core",ORANGE,"--","Four linear modes"),("extended",BLUE,"-","Nine linear modes")]
    for family,color,ls,label in groups:
        rows=pick(net,family=family,mask="tau",gap_start_tau=3.0)
        for col,key in enumerate(("no4_lambda_at_200","controlled_lambda_at_200")):
            curve=100*ncx2.sf(CRITICAL,2,vec(rows,key)[:,None]*(rho[None,:]/200)**2)
            lo,med,hi=np.quantile(curve,[.25,.5,.75],axis=0)
            for pane in axes[:,col]:
                pane.fill_between(rho,lo,hi,color=color,alpha=.12,lw=0)
                pane.plot(rho,med,c=color,ls=ls,lw=1.65,label=label)
    axes[0,0].set(title=r"(a)  Angular control with $m=\pm4$ removed",ylabel="Rejection probability (%)")
    axes[0,1].set(title="(b)  Controlled quadratic injection",ylabel="Detection probability (%)")
    for a in axes.flat:
        a.axhline(1,c=GRAY,ls=":",lw=.8)
        a.axvline(200,c=GRAY,ls=":",lw=.7)
        a.set_xlim(0,320)
        clean(a)
    for a in axes[0]:
        a.set(ylim=(0,101),yticks=(0,25,50,75,100))
    for a in axes[1]:
        a.set(ylim=(0,5.01),yticks=(0,1,3,5),xlabel="Full numerical-strain network SNR")
    axes[1,0].set_ylabel("Detail, 0–5%")
    axes[1,1].set_ylabel("Detail, 0–5%")
    axes[0,0].legend(loc="upper left",frameon=False)
    save(fig,"attribution")


def figure_four():
    series=read("coherent_phase_curves.csv")
    fig,axes=plt.subplots(1,2,figsize=(7.0,2.55),layout="constrained")
    for panel,case,family,title in zip(axes,("0001","0010"),("core","extended"),
            ("(a)   ExtCCE:0001, four linear modes","(b)   ExtCCE:0010, nine linear modes")):
        row=pick(series,case=case,family=family,construction="angular_reinjection")
        phases=vec(row,"phase_deg")/180.
        coherent=100*vec(row,"p_mix")
        omitted=100*ncx2.sf(CRITICAL,2,vec(row,"lambda_incoherent_sum"))
        baseline=100*ncx2.sf(CRITICAL,2,float(row[0]["lambda_e"]))
        panel.plot(phases,coherent,lw=1.9,color=BLUE,label="Coherent injection")
        panel.plot(phases,omitted,lw=1.5,ls="--",color=ORANGE,label="Cross term omitted")
        panel.axhline(baseline,color=TEAL,ls=":",lw=1.6,label="Target absent")
        marked=(phases==0)|(phases==1)
        panel.scatter(phases[marked],coherent[marked],color=BLUE,zorder=3,s=12)
        panel.set(title=title,xlim=(0,2),xticks=[0,.5,1,1.5,2],
                  xlabel=r"Injected phase offset $\phi/\pi$",ylabel="Rejection probability (%)")
        clean(panel)
    axes[0].set_ylim(0,104)
    # A common legend under both panels avoids obscuring the low-probability curve.
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="outside lower center",ncol=3,frameon=False,fontsize=8.3)
    save(fig,"coherent_interference")


def figure_five():
    rows = pick(read("sector_holdout_scores.csv"), resolution="high", donor_resolution="high",
                split="forward", background="440_441_442")
    single = sorted(pick(rows, holdout="source"), key=lambda row: row["case"])
    family = sorted(pick(rows, holdout="mass_ratio"), key=lambda row: row["case"])
    assert len(single) == len(family) == 10
    assert [row["case"] for row in single] == [row["case"] for row in family]
    xx = np.arange(10)
    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.75), layout="constrained")
    for offset, key, col, mark, lab in [
        (-.18, "valid_linear", GRAY, "^", "Linear Kerr modes"),
        (0, "valid_fixed_q", TEAL, "o", "Parent-predicted amplitude"),
        (.18, "valid_free_pole", ORANGE, "s", "Freely fitted complex frequency"),
    ]:
        axes[0].scatter(xx+offset, vec(single,key), marker=mark, color=col, s=17,
                        facecolors="none" if offset != 0 else col, label=lab, zorder=3)
    axes[0].set(yscale="log", ylabel="Relative prediction error",
                title=r"(a)  Raw $h_{44}$ on the later interval")
    for offset, data, col, mark, lab in [
        (-.09, single, TEAL, "o", "One source held out"),
        (.09, family, BLUE, "s", "Mass-ratio group held out"),
    ]:
        ratio = vec(data,"valid_fixed_q") / vec(data,"valid_free_pole")
        axes[1].scatter(xx+offset, ratio, marker=mark, color=col, s=17,
                        facecolors=col if offset<0 else "none", label=lab, zorder=3)
    axes[1].set(yscale="log", ylabel=r"$E_{\rm predicted}/E_{\rm free}$",
                title="(b)  Comparison with a free frequency")
    axes[1].axhline(1, color=GRAY, lw=.85, ls="--")
    for ax in axes:
        ax.axvline(6.5,lw=.65,ls=":",color=GRAY)
        ax.set(xticks=xx, xticklabels=[r["case"][-2:] for r in single],
               xlabel="ExtCCE simulation ID (last two digits)")
        clean(ax)
    h0, l0 = axes[0].get_legend_handles_labels()
    h1, l1 = axes[1].get_legend_handles_labels()
    fig.legend(h0+h1,l0+l1,loc="outside lower center",ncol=3,frameon=False,
               columnspacing=1.0,handletextpad=.3,fontsize=8.0)
    save(fig,"sector_prediction")


def report(net):
    out={}
    intervals=[]
    l80=brentq(lambda t:ncx2.sf(CRITICAL,2,t)-.8,0,100)
    l05=brentq(lambda t:ncx2.sf(CRITICAL,2,t)-.05,0,100)
    for row in net:
        signal=float(row["controlled_lambda_at_200"])
        error=float(row["no4_lambda_at_200"])
        bottom=200*np.sqrt(l80/signal)
        top=200*np.sqrt(l05/error) if error>0 else np.inf
        metadata={key:row[key] for key in ("case","start_mf","sky","inclination_deg","family","mask","gap_start_tau")}
        intervals.append({**metadata,"rho_for_80pct_power":bottom,"rho_limit_for_5pct_false":top,
                          "common_amplitude_exists":int(bottom<=top)})
    with (OUT/"amplitude_intervals.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=intervals[0].keys())
        writer.writeheader()
        writer.writerows(intervals)
    for family in ("core","extended"):
        for mask in ("none","tau","190s","A_only"):
            r=pick(net,family=family,mask=mask,gap_start_tau=0.0 if mask=="none" else 3.0)
            out[family+"_"+mask]={"n":len(r),"false_gt_005":int(sum(vec(r,"no4_false_at_200")>.05)),
                                    "raw_gain_gt_1":int(sum(vec(r,"nr_gain_ratio")>1.0000001))}
            ints=pick(intervals,family=family,mask=mask,gap_start_tau=0.0 if mask=="none" else 3.0)
            out[family+"_"+mask]["common_amplitude_exists"]=int(sum(v["common_amplitude_exists"] for v in ints))
            for key in ("retained_total","retained_q","retained_independent","controlled_rho80_no_gap",
                        "no4_false_at_200","only22_false_at_200","phase_min","phase_max"):
                out[family+"_"+mask][key]=np.quantile(vec(r,key),[0,.25,.5,.75,1]).tolist()
    out["epsilon_2pct_5pct"]=[brentq(lambda e:ncx2.sf(CRITICAL,2,e*e)-p,0,10) for p in (.02,.05)]
    out["max_scalar_identity_error"]=float(np.max(vec(read("scalar_blocks.csv"),"identity_error")))
    (OUT/"paper_summary.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    network=read("network.csv")
    figure_one()
    figure_two(network)
    figure_three(network)
    figure_four()
    figure_five()
    report(network)
