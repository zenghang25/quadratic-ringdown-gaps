"""Generate the paper's common-observation fragment, taking each median from the released cell file."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

BODY = r"""\subsection{Two cadences of one filtered output}
\label{app:common-sampling}

\begin{table*}[t]
\caption{\label{tab:bandwidth}Paired cadences with one continuous exposure, noise spectrum and source distance per configuration. Both channels lose the interval beginning at \(3\tau_Q\). Each numerical entry apart from the counts is a median over 120 configurations. The noncentralities \(\lambda_F,\lambda_O\) refer to the projected controlled target on complete and observed records. The retention and refitting percentages are medians of individual ratios. The final columns use the numerical angular control formed by removing the \((4,\pm4)\) harmonics from the original strain through \(\ell=4\), at the single-test \(1\%\) threshold. The count gives the number of gapped records whose conditional rejection probability exceeds \(5\%\).}
\begin{ruledtabular}\begin{tabular}{llrrrrrrrr}
&&&&&&&\multicolumn{2}{c}{Angular rejection (\%)}&\\
Modes & Gap width & Step (\(M\)) & \(\lambda_F\)& \(\lambda_O\)& Retained (\%) & Refit share (\%) & Full & Gap & \(>5\%\)\\
\colrule
@ROWS@
\end{tabular}\end{ruledtabular}
\end{table*}

To separate a change of sampling from a change of noise model, we define a continuous measurement on each TDI output. We cascade four causal unit-area box exposures of width \(w=0.25M\), half the coarse sample spacing. The power transfer is \(\operatorname{sinc}^{8}(fw)\), with \(\operatorname{sinc}(x)=\sin(\pi x)/(\pi x)\). Its half-power point, \(0.0616\,{\rm Hz}\), lies just below the coarse Nyquist frequency, \(0.0677\,{\rm Hz}\). The compact response has a known history of \(4w=1M\) and finite roll-off. This choice defines a diagnostic readout. It makes no assumption about the flight anti-aliasing filter.

We convolve the mode columns and their parameter derivatives with this exposure and integrate the delayed numerical strain using the cubic spline interpolant of the archived samples. We fit the source excitation once at the original \(0.5M\) cadence for each start time. Both samplers use the same source amplitude that gives full numerical-strain SNR 200 in the original unfiltered coarse calculation. After exposure, we retain times \(0\leq t-t_0<96M\) outside the same half-open physical gap. Each retained output averages the preceding \(1M\) of the latent TDI response, including at the first time after the gap. The assumed loss is in the recorded outputs, after exposure. The calculation uses no filtering or interpolation of an already gapped record.

For the one-sided continuous noise spectrum \(S_A=S_E\) above, we form the lag covariance by integrating \(S_A(f)\operatorname{sinc}^{8}(fw)\cos(2\pi f\,\Delta t)\) over positive frequencies, using the same variance unit as the original coarse calculation. We sum the spectral aliases before the inverse transform for each sampler. Doubling the integration limit and halving the frequency spacing perturbs the fine covariance by \(@FFT_REF@\) in whitened operator norm. Independent cosine quadrature agrees within \(4.2\times10^{-8}\) in the same norm. The fine-grid covariance has condition number \(@FINE_COND@\). We use the Cholesky factor of each observed covariance submatrix to whiten the retained waveform and design columns. All nuisance columns and both residual quadratures enter the fit. Column-normalized nuisance condition numbers are below \(@COND_X@\). Pivoted QR and SVD agree on the target noncentrality to \(@REL_QR@\) in relative terms.

On common times, the direct coarse signals and masks equal the even-indexed fine ones. The covariance submatrices agree to \(10^{-16}\) in relative Frobenius norm and all reported statistics to \(@SHARED_ERR@\) after division by the larger of unity and the magnitudes compared. Adding the intervening samples increases absolute target information on both records in every paired fit. The filtered noise fractions lying above the coarse and fine Nyquist frequencies are \(@NYQ_COARSE@\%\) and \(@NYQ_FINE@\%\), respectively. At fixed source amplitude the median full numerical-strain SNR changes from \(@SNR_COARSE@\) to \(@SNR_FINE@\). The size of the angular-control rejection in Table~\ref{tab:bandwidth} therefore depends strongly on cadence for this readout. For the nine-mode 190-s gap, refitting accounts for more than half the loss in \(@MAJ_COARSE@/120\) coarse and \(@MAJ_FINE@/120\) fine configurations.


"""


def render(directory):
    with (directory/"common_observation_cells.csv").open(encoding="utf-8",newline="") as stream:
        rows=list(csv.DictReader(stream))
    summary=json.loads((directory/"common_observation_summary.json").read_text(encoding="utf8"))
    result=[]
    for family,mask,nmod,width in [("nine","190s","Nine","190 s"),("four","tau","Four",r"\(\tau_Q\)")]:
        for dt in ("0.5","0.25"):
            g=[r for r in rows if (r["family"],r["mask"],r["dt_M"])==(family,mask,dt)]
            assert len(g)==120
            def med(field):
                return median(float(r[field]) for r in g)
            assert med("retention")==summary["groups"][f"{family}/{mask}/{dt}"]["medians"]["retention"]
            above=sum(float(r["null_p_gap"])>.05 for r in g)
            result.append(" & ".join([nmod,width,dt,f'{med("lambda_full"):.4f}',f'{med("lambda_gap"):.4f}',
                            f'{100*med("retention"):.2f}',f'{100*med("refit_share"):.2f}',
                            f'{100*med("null_p_full"):.2f}',f'{100*med("null_p_gap"):.2f}',f"{above}/120"])+r"\\")
    def sci(val, digits=1):
        exp = int(f"{val:.1e}".split("e")[1])
        mant = val / (10 ** exp)
        return f"{mant:.{digits}f}\\times10^{{{exp}}}"

    err = summary["errors"]
    cov = summary["covariance"]
    grp = summary["groups"]
    text = BODY.replace("@ROWS@","\n".join(result))
    reps = {
        "@FFT_REF@": sci(err["fft_refinement_whitened"], 1),
        "@FINE_COND@": sci(cov["0.25"]["condition"], 2),
        "@COND_X@": sci(err["cond_x"], 2),
        "@REL_QR@": sci(err["rel_lambda_qr"], 1),
        "@SHARED_ERR@": sci(err["shared_statistics_scaled"], 1),
        "@NYQ_COARSE@": f"{100*cov['0.5']['filtered_variance_above_nyquist_fraction']:.1f}",
        "@NYQ_FINE@": f"{100*cov['0.25']['filtered_variance_above_nyquist_fraction']:.1f}",
        "@SNR_COARSE@": f"{grp['nine/190s/0.5']['medians']['nr_full_snr']:.1f}",
        "@SNR_FINE@": f"{grp['nine/190s/0.25']['medians']['nr_full_snr']:.1f}",
        "@MAJ_COARSE@": str(grp["nine/190s/0.5"]["refit_majority"]),
        "@MAJ_FINE@": str(grp["nine/190s/0.25"]["refit_majority"]),
    }
    for k, v in reps.items():
        text = text.replace(k, v)
    return text


if __name__=="__main__":
    here=Path(__file__).resolve().parent
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=here/"results")
    parser.add_argument("--output",type=Path,default=here/"bandwidth.tex")
    args=parser.parse_args()
    args.output.write_text(render(args.results),encoding="utf8",newline="\n")
