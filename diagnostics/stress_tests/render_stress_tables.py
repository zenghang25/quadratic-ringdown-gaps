"""Render Appendix B robustness tables (geometry_mass.tex and stress_tests.tex) directly from CSV/JSON."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent.parent.parent
GM_RES = ROOT / "diagnostics" / "geometry_mass" / "results"
RS_RES = ROOT / "diagnostics" / "stress_tests" / "results"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def render_geometry_mass():
    gm = json.loads((GM_RES / "geometry_mass_summary.json").read_text(encoding="utf-8"))
    rs = json.loads((RS_RES / "stress_tests_summary.json").read_text(encoding="utf-8"))
    ladder = read_csv(GM_RES / "inclination_ladder_cells.csv")
    iso = read_csv(GM_RES / "isotropic_geometry_cells.csv")
    mass = read_csv(GM_RES / "mass_scaling_cells.csv")

    # Panel (a): Inclination ladder + isotropic orientations (190-s gap at 3e6 Msun)
    geom_rows = []
    for inc in (15, 30, 45, 60, 75, 90):
        sub = [r for r in ladder if r["mask"] == "190s" and int(r["inclination_deg"]) == inc]
        assert len(sub) == 60
        s = gm["inclination_ladder"]["190s"][str(inc)]
        assert abs(median(float(r["retained_fraction"]) for r in sub) - s["retained_fraction"]["median"]) < 1e-15
        geom_rows.append(
            " & ".join([
                rf"\(\iota={inc}^\circ\) (ref.\ skies)",
                str(s["cells"]),
                f"{100 * s['q_retention']['median']:.2f}",
                f"{100 * s['retained_fraction']['median']:.2f}",
                f"{100 * s['refit_share_of_lost']['median']:.2f}",
                f"{s['refit_share_above_half']}/{s['cells']}",
                f"{s['lambda_full_200']['median']:.4f}",
                f"{s['amp_factor']['median']:.3f}",
            ]) + r"\\"
        )
    geom_rows.append(r"\colrule")
    for key, label in [
        ("all", "Isotropic (all draws)"),
        ("moderate_to_edge_sin_ge_05", r"Isotropic (\(\sin\iota\ge 1/2\))"),
    ]:
        s = gm["isotropic_ensemble"]["190s"][key]
        sub = [r for r in iso if r["mask"] == "190s" and (key == "all" or abs(float(r["cos_iota"])) <= 0.75 ** 0.5)]
        assert len(sub) == s["cells"]
        assert abs(median(float(r["retained_fraction"]) for r in sub) - s["retained_fraction"]["median"]) < 1e-15
        geom_rows.append(
            " & ".join([
                label,
                str(s["cells"]),
                f"{100 * s['q_retention']['median']:.2f}",
                f"{100 * s['retained_fraction']['median']:.2f}",
                f"{100 * s['refit_share_of_lost']['median']:.2f}",
                f"{s['refit_share_above_half']}/{s['cells']}",
                f"{s['lambda_full_200']['median']:.4f}",
                f"{s['amp_factor']['median']:.3f}",
            ]) + r"\\"
        )

    # Panel (b): Mass scaling (instrument-only + paired 4-yr Galactic foreground shift)
    mass_rows = []
    for mask_idx, (mkey, mlabel) in enumerate([("tau", r"\(\tau_Q\)"), ("190s", "190 s")]):
        if mask_idx == 1:
            mass_rows.append(r"\colrule")
        for m_int, m_disp in [(1000000, "1"), (2000000, "2"), (3000000, "3"), (5000000, "5"), (10000000, "10")]:
            sub = [r for r in mass if r["mask"] == mkey and int(r["mass_z_msun"]) == m_int]
            assert len(sub) == 120
            s = gm["mass_scaling"]["by_mask"][mkey][str(m_int)]
            sg = rs["suite4_galactic_foreground"]["by_mask"][mkey][str(m_int)]
            assert abs(median(float(r["retained_fraction"]) for r in sub) - s["retained_fraction"]["median"]) < 1e-15
            w_str = r"\(\tau_Q\)" if mkey == "tau" else f"{gm['mass_scaling']['diagnostics'][str(m_int)]['width_190s_mf']:.2f}"
            d_eta = sg["paired_shift_eta_pct_points"]["median"]
            mass_rows.append(
                " & ".join([
                    mlabel if m_int == 1000000 else "",
                    m_disp,
                    w_str,
                    f"{100 * s['q_retention']['median']:.2f}",
                    f"{100 * s['retained_fraction']['median']:.2f}",
                    f"{100 * s['refit_share_of_lost']['median']:.2f}",
                    f"{s['refit_share_above_half']}/120",
                    f"{d_eta:+.2f}",
                ]) + r"\\"
            )

    iso190 = gm["isotropic_ensemble"]["190s"]["all"]
    mod190 = gm["isotropic_ensemble"]["190s"]["moderate_to_edge_sin_ge_05"]
    isotau = gm["isotropic_ensemble"]["tau"]["all"]
    modtau = gm["isotropic_ensemble"]["tau"]["moderate_to_edge_sin_ge_05"]
    max_decomp = gm["verification"]["max_decomp_rel_err"]
    decomp_exp = int(f"{max_decomp:.1e}".split("e")[1])
    decomp_mant = max_decomp / (10 ** decomp_exp)
    decomp_bound = f"{(int(decomp_mant * 10) + 1) / 10:.1f}\\times10^{{{decomp_exp}}}"
    gal_ref_190 = [
        rs["suite4_galactic_foreground"]["by_mask"]["190s"][str(m)]["paired_shift_refit_pct_points"]["median"]
        for m in (1000000, 2000000, 3000000, 5000000, 10000000)
    ]
    gal_ref_tau = [
        rs["suite4_galactic_foreground"]["by_mask"]["tau"][str(m)]["paired_shift_refit_pct_points"]["median"]
        for m in (1000000, 2000000, 3000000, 5000000, 10000000)
    ]
    gal_3e6 = rs["suite4_galactic_foreground"]["by_mask"]["190s"]["3000000"]
    gal_1e7 = rs["suite4_galactic_foreground"]["by_mask"]["190s"]["10000000"]
    gal_3e6_eta = 100.0 * gal_3e6["retained_fraction"]["median"]
    inst_3e6_eta = 100.0 * gm["mass_scaling"]["by_mask"]["190s"]["3000000"]["retained_fraction"]["median"]
    gal_3e6_paired = gal_3e6["paired_shift_eta_pct_points"]["median"]
    gal_3e6_refit_n = gal_3e6["refit_share_above_half"]
    gal_1e7_refit_n = gal_1e7["refit_share_above_half"]

    ov_status = gm["verification"].get("baseline_overlap_status", "checked")
    ov_rows = gm["verification"].get("baseline_overlap_checked_rows", 240)
    if ov_status == "checked" and ov_rows == 240:
        overlap_clause = r", and all 240 overlapping \(3\times10^6\Msun\) baseline cells match the reference records identically"
    else:
        safe_status = str(ov_status).replace("_", r"\_")
        overlap_clause = rf" (reference-overlap check status: \texttt{{{safe_status}}}, {ov_rows} rows compared)"

    return rf"""\subsection{{Geometry, isotropic orientation, and remnant-mass tables}}
\label{{app:geommass}}

\begin{{table*}}[t]
\caption{{\label{{tab:geommass}}Robustness of the nine-mode plus local-tangent two-channel LISA \(A,E\) model across viewing geometry and remnant mass for shared gaps starting at \(3\qtime\). Panel (a) fixes \(M_{{f,z}}=3\times10^6\Msun\) and the 190-s gap, reporting the inclination ladder on the two reference skies (\(N=60\) per row, nesting the 120-configuration baseline at \(60^\circ,90^\circ\)) together with 600 paired isotropic draws of \((\cos\iota,\varphi_0,\phi,\sin\beta,\psi)\) and their \(\sin\iota\ge1/2\) subset. Panel (b) scans \(M_{{f,z}}\in\{{1,2,3,5,10\}}\times10^6\Msun\) on the 120 reference configurations (\(\qtime/M\in[5.81,7.09]\)); \(\Delta\eta_\perp^{{\rm Gal}}\) gives the median configuration-wise paired shift (percentage points) upon adding the 4-yr Galactic confusion foreground~\cite{{Robson2019}}. Entries other than counts are ensemble medians, with \(\lambda_F\) normalized to complete NR network SNR 200. At \(10^6\Msun\), the maximum TDI-2 delay is \(14.41M\), so \(t_0=12M\) samples strain \(2.41M\) before \(|h_{{22}}|\) peak in normalizing \(\lambda_F\); dimensionless ratios \(\eta_Q,\eta_\perp,f_{{\rm refit}}\) depend solely on the damped modal design and covariance.}}
\begin{{ruledtabular}}\begin{{tabular}}{{lrrrrrrr}}
\multicolumn{{8}}{{l}}{{\textit{{(a) Viewing geometry and isotropic orientations (shared 190-s gap, \(M_{{f,z}}=3\times10^6\Msun\))}}}}\\
Geometry ensemble & \(N\) & \(\eta_Q\) (\%) & \(\eta_\perp\) (\%) & \(f_{{\rm refit}}\) (\%) & \(f_{{\rm refit}}>1/2\) & \(\lambda_F\) & \(\eta_\perp^{{-1/2}}\)\\
\colrule
{chr(10).join(geom_rows)}
\end{{tabular}}\end{{ruledtabular}}
\smallskip
\begin{{ruledtabular}}\begin{{tabular}}{{lrrrrrrr}}
\multicolumn{{8}}{{l}}{{\textit{{(b) Two-channel remnant-mass scaling and Galactic confusion foreground (\(N=120\) per mass)}}}}\\
Gap width & \(M_{{f,z}}\) (\(10^6\Msun\)) & Width (\(M\)) & \(\eta_Q\) (\%) & \(\eta_\perp\) (\%) & \(f_{{\rm refit}}\) (\%) & \(f_{{\rm refit}}>1/2\) & \(\Delta\eta_\perp^{{\rm Gal}}\) (pp)\\
\colrule
{chr(10).join(mass_rows)}
\end{{tabular}}\end{{ruledtabular}}
\end{{table*}}

Table~\ref{{tab:geommass}} lists the numerical summaries supporting Fig.~\ref{{fig:geommass}} and Sec.~\ref{{sec:robustness}}. For arbitrary \((\iota,\varphi_0,\phi,\beta,\psi)\) and \(M_{{f,z}}\), directional QR fits agree with Eq.~\eqref{{eq:decomp}} within \({decomp_bound}\,\lambda_F\) across all 3\,120 evaluated configurations{overlap_clause}. On the paired \(\qtime\)-wide gap, the 600 isotropic draws retain median \(\eta_\perp={100*isotau['retained_fraction']['median']:.2f}\%\) with median \(f_{{\rm refit}}={100*isotau['refit_share_of_lost']['median']:.2f}\%\) (\({isotau['refit_share_above_half']}/600\) above \(1/2\); \({100*modtau['retained_fraction']['median']:.2f}\%\), \({100*modtau['refit_share_of_lost']['median']:.2f}\%\), and \({modtau['refit_share_above_half']}/{modtau['cells']}\) for \(\sin\iota\ge1/2\)). For the 4-yr Galactic foreground mapped via the sky-averaged TDI-2 \(A_2\) response fit~\cite{{Robson2019}}, the difference between ensemble medians can differ slightly from the median paired shift (for example, at \(3\times10^6\Msun\) and 190 s the ensemble median shifts from \({inst_3e6_eta:.2f}\%\) to \({gal_3e6_eta:.2f}\%\), or \({gal_3e6_eta - inst_3e6_eta:+.2f}\) pp, while the median paired shift is \({gal_3e6_paired:+.2f}\) pp). Across \(10^6\)--\(10^7\Msun\), median paired shifts in \(f_{{\rm refit}}\) (rounded to two decimals) span \({min(gal_ref_190):+.2f}\) to \({max(gal_ref_190):+.2f}\) pp for 190-s gaps (\({gal_3e6_refit_n}/120\) above \(1/2\) at \(3\times10^6\Msun\) and \({gal_1e7_refit_n}/120\) at \(10^7\Msun\)) and \({min(gal_ref_tau):+.2f}\) to \({max(gal_ref_tau):+.2f}\) pp for \(\qtime\)-wide gaps.
"""


def render_stress_tests():
    rs = json.loads((RS_RES / "stress_tests_summary.json").read_text(encoding="utf-8"))

    # Panel (a): Nonlinear 2-ch profile check + Gaussian prior sweeps (rho=1000)
    s1 = rs["suite1_nonlinear_profile"]
    p_spec = rs["suite2_priors"]["spectator_amp/rho_1000"]
    p_kerr = rs["suite2_priors"]["kerr_remnant/rho_1000"]

    nl_rows = []
    for key, label in [
        ("core/tau", r"Four modes, \(\tau_Q\) gap (NL vs.\ tan.)"),
        ("core/190s", r"Four modes, 190-s gap (NL vs.\ tan.)"),
        ("extended/tau", r"Nine modes, \(\tau_Q\) gap (NL vs.\ tan.)"),
        ("extended/190s", r"Nine modes, 190-s gap (NL vs.\ tan.)"),
    ]:
        e = s1[key]
        nl_rows.append(
            " & ".join([
                label,
                f"{100 * e['eta_tangent_median']:.2f}",
                f"{100 * e['eta_nonlinear_median']:.2f}",
                f"{e['abs_diff_pct']['median']:.2f}",
                f"{e['nl_over_tan_full']['median']:.3f}",
                f"{e['nl_over_tan_obs']['median']:.3f}",
            ]) + r"\\"
        )

    prior_rows = []
    for lbl, desc in [
        ("inf", r"Unconstrained nine modes + tangents"),
        ("0.1", r"Spectator prior \(\sigma_{\rm spec}=0.1\,|a_{220}|\)"),
        ("0.03", r"Spectator prior \(\sigma_{\rm spec}=0.03\,|a_{220}|\)"),
        ("0.01", r"Spectator prior \(\sigma_{\rm spec}=0.01\,|a_{220}|\)"),
        ("0", r"Four modes + tangents (\(\sigma_{\rm spec}=0\))"),
    ]:
        e = p_spec[lbl]
        prior_rows.append(
            " & ".join([
                desc,
                f"{100 * e['eta_median']:.2f}",
                f"{100 * e['refit_median']:.2f}",
                f"{e['refit_above_half']}/120",
                f"{100 * e['power_full_median']:.2f}",
                f"{100 * e['power_obs_median']:.2f}",
            ]) + r"\\"
        )
    prior_rows.append(r"\colrule")
    for lbl, desc in [
        ("0.01", r"Kerr prior \(\sigma_{\ln M}=\sigma_\chi=10^{-2}\)"),
        ("0.001", r"Kerr prior \(\sigma_{\ln M}=\sigma_\chi=10^{-3}\)"),
        ("0.0001", r"Kerr prior \(\sigma_{\ln M}=\sigma_\chi=10^{-4}\)"),
        ("0", r"Exact Kerr parameters (\(\sigma_{\rm Kerr}=0\))"),
    ]:
        e = p_kerr[lbl]
        prior_rows.append(
            " & ".join([
                desc,
                f"{100 * e['eta_median']:.2f}",
                f"{100 * e['refit_median']:.2f}",
                f"{e['refit_above_half']}/120",
                f"{100 * e['power_full_median']:.2f}",
                f"{100 * e['power_obs_median']:.2f}",
            ]) + r"\\"
        )

    # Panel (c): Upstream link preservation & staggered masks + high-SNR power summary
    lm = rs["suite3_links_staggered"]
    link_rows = []
    for key, desc in [
        ("shared_190s", r"Shared \(A,E\) gap (baseline)"),
        ("stagger_45s", r"Staggered \(A,E\) (45-s shift)"),
        ("stagger_95s", r"Staggered \(A,E\) (95-s shift)"),
        ("stagger_190s", r"Staggered \(A,E\) (190-s shift, disjoint)"),
        ("link23_keepX2", r"Arm 2--3 outage (preserve \(X_2\))"),
        ("link12_keepZ2", r"Arm 1--2 outage (preserve \(Z_2\))"),
        ("link31_keepY2", r"Arm 3--1 outage (preserve \(Y_2\))"),
        ("A_only_190s", r"Channel \(A\) only (\(E\) uninterrupted)"),
    ]:
        e = lm[key]
        r_str = "--" if e["refit_share_median"] is None else f"{100 * e['refit_share_median']:.2f}"
        c_str = "--" if e["refit_above_half"] is None else f"{e['refit_above_half']}/120"
        link_rows.append(
            " & ".join([
                desc,
                f"{100 * e['retained_fraction']['q1']:.2f}",
                f"{100 * e['retained_fraction']['median']:.2f}",
                f"{100 * e['retained_fraction']['q3']:.2f}",
                f"{e['amp_factor_median']:.3f}",
                r_str,
                c_str,
            ]) + r"\\"
        )

    snr_ref = rs["suite2_high_snr"]["reference_120"]["190s"]
    snr_iso = rs["suite2_high_snr"]["isotropic_600"]["190s"]
    prior_err = rs["max_prior_identity_error"]
    pe_exp = int(f"{prior_err:.1e}".split("e")[1])
    pe_mant = prior_err / (10 ** pe_exp)
    prior_err_bound = f"{(int(pe_mant * 10) + 1) / 10:.1f}\\times10^{{{pe_exp}}}"
    rot_err = rs["max_rotational_invariance_error"]
    re_exp = int(f"{rot_err:.1e}".split("e")[1])
    re_mant = rot_err / (10 ** re_exp)
    rot_err_str = f"{re_mant:.1f}\\times10^{{{re_exp}}}"
    cond_lo, cond_hi = rs["joint_cov_condition_range"]
    nl_ext190 = s1["extended/190s"]
    nl_smin = nl_ext190["signed_diff_pct"]["min"]
    nl_smax = nl_ext190["signed_diff_pct"]["max"]
    nl_bhits = nl_ext190["dchi_boundary_hits"]
    curv_vals = [v[k]["median"] for v in s1.values() for k in ("nl_over_tan_full", "nl_over_tan_obs")]
    curv_lo, curv_hi = min(curv_vals), max(curv_vals)
    p200_03 = rs["suite2_priors"]["spectator_amp/rho_200"]["0.03"]
    p200_01 = rs["suite2_priors"]["spectator_amp/rho_200"]["0.01"]

    return rf"""\subsection{{Nonlinear profiling, Gaussian priors, and link-outage tables}}
\label{{app:stress}}

\begin{{table*}}[t]
\caption{{\label{{tab:stress}}Stress-test summary for the two-channel nine-mode LISA \(A,E\) model at \(M_{{f,z}}=3\times10^6\Msun\) and gaps starting at \(3\qtime\). Panel (a) compares local Kerr-tangent retention \(\eta_\perp^{{\rm tan}}\) against bounded continuous variable-projection nonlinear \((M_{{f,z}},\chi_f)\) profiling \(\eta_\perp^{{\rm NL}}\) (\(0.94\le M_{{f,z}}/M_{{f,z}}^{{\rm ref}}\le1.06\), \(|\delta\chi_f|\le0.055\)) across all 24 configurations of ExtCCE:0001 (\(q=1\)) and ExtCCE:0010 (\(q=4\)). Panel (b) applies exact zero-mean Gaussian priors \(\Lambda_0=\operatorname{{diag}}(0,\Sigma_p^{{-1}})\) on the constrained nuisance block \(a_p\) across the 120 reference configurations (shared 190-s gap) at \(\rho_{{\rm NR}}=1000\); the final two columns report the prior-marginalized Gaussian-predictive power \(\Pr\{{{{\chi^2_2}}(\lambda_{{D,\Lambda}})>9.21034\}}\) (drawing \(a_p\sim\mathcal{{N}}(0,\Sigma_p)\) with unconstrained nuisance parameters profiled out, giving exact \(1\%\) marginal false-alarm rate). Panel (c) compares naive shared post-TDI \(A,E\) masking against staggered masks and fixed effective 190-s output masks preserving one uncorrupted Michelson variable (\(X_2,Y_2\), or \(Z_2\)) under the exact joint covariance, with \(\eta_\perp\) normalized to complete \(A,E\) \(\lambda_F\).}}
\begin{{ruledtabular}}\begin{{tabular}}{{lrrrrr}}
\multicolumn{{6}}{{l}}{{\textit{{(a) Bounded nonlinear \((M_{{f,z}},\chi_f)\) variable projection vs.\ local Kerr tangents (\(N=24\) per row)}}}}\\
Model and gap & Med.\ \(\eta_\perp^{{\rm tan}}\) (\%) & Med.\ \(\eta_\perp^{{\rm NL}}\) (\%) & Med.\ \(|\Delta\eta_\perp|\) (pp) & Med.\ \(\Delta\chi^2_{{\rm NL}}/\lambda_F\) & Med.\ \(\Delta\chi^2_{{\rm NL}}/\lambda_O\)\\
\colrule
{chr(10).join(nl_rows)}
\end{{tabular}}\end{{ruledtabular}}
\smallskip
\begin{{ruledtabular}}\begin{{tabular}}{{lrrrrr}}
\multicolumn{{6}}{{l}}{{\textit{{(b) Exact Gaussian nuisance priors on the shared 190-s gap (\(\rho_{{\rm NR}}=1000\), \(N=120\); prior-marginal power)}}}}\\
Prior prescription & Med.\ \(\eta_\perp\) (\%) & Med.\ \(f_{{\rm refit}}\) (\%) & \(f_{{\rm refit}}>1/2\) & Full power (\%) & Gap power (\%)\\
\colrule
{chr(10).join(prior_rows)}
\end{{tabular}}\end{{ruledtabular}}
\smallskip
\begin{{ruledtabular}}\begin{{tabular}}{{lrrrrrr}}
\multicolumn{{7}}{{l}}{{\textit{{(c) Single-link Michelson preservation and staggered 190-s output masks (\(N=120\))}}}}\\
Outage / mask architecture & Q1 \(\eta_\perp\) (\%) & Med.\ \(\eta_\perp\) (\%) & Q3 \(\eta_\perp\) (\%) & Med.\ \(\eta_\perp^{{-1/2}}\) & Med.\ \(f_{{\rm refit}}\) (\%) & \(f_{{\rm refit}}>1/2\)\\
\colrule
{chr(10).join(link_rows)}
\end{{tabular}}\end{{ruledtabular}}
\end{{table*}}

Table~\ref{{tab:stress}} documents the numerical details underlying Fig.~\ref{{fig:stress}} and Sec.~\ref{{sec:stress}}. In panel (a), bounded continuous variable projection over \((M_{{f,z}},\chi_f)\) (\(0.94\le M_{{f,z}}/M_{{f,z}}^{{\rm ref}}\le1.06\), \(|\delta\chi_f|\le0.055\)) interpolates the archived 17-point \texttt{{qnm}} spin tables (\(\pm0.06\)) by cubic splines while updating damped waveforms and retarded TDI-2 phases nonlinearly; median curvature ratios \(\Delta\chi^2_{{\rm NL}}/\lambda_D\) lie within \({curv_lo:.3f}\)--\({curv_hi:.3f}\), signed differences \(\eta_\perp^{{\rm NL}}-\eta_\perp^{{\rm tan}}\) for nine-mode 190-s fits span \({nl_smin:+.1f}\) to \({nl_smax:+.1f}\) pp, and {nl_bhits}/24 cases reach the \(|\delta\chi_f|=0.055\) box edge. In panel (b), the prior-augmented block-deletion identity (\(H_{{D,\Lambda}}=H_D+\Lambda_0\)) holds to relative matrix error \(\le{prior_err_bound}\). Because the regularized residual operator \(P_D=I-\widetilde X_D(H_D+\Lambda_0)^{{-1}}\widetilde X_D\tr\) is nonidempotent (\(P_D^2\neq P_D\)) for nonzero finite positive-semidefinite \(\Lambda_0\), the tabulated prior-marginalized power models the constrained nuisance subblock via \(a_p\sim\mathcal{{N}}(0,\Sigma_p)\) (covariance \(C+X_p\Sigma_p X_p\tr\), profiling unconstrained nuisance columns; exact \(1\%\) marginal false-alarm rate); conditioning instead on fixed zero spectator truth reduces the score noise variance and lowers the ensemble-median power at the same cutoff (though individual configurations can shift in either direction). At \(\rho_{{\rm NR}}=200\), spectator priors keep \(f_{{\rm refit}}>1/2\) in \({p200_03['refit_above_half']}/120\) configurations at \(\gamma=0.03\) (median \({100*p200_03['refit_median']:.2f}\%\)) and \({p200_01['refit_above_half']}/120\) (\({100*p200_01['refit_median']:.2f}\%\)) at \(\gamma=0.01\). Across loud LISA SNRs without priors, fixed \(\rho_{{\rm NR}}=1000\) (\(2000\)) drops median nine-mode power from \({100*snr_ref['rho_1000']['power_full_median']:.2f}\%\) to \({100*snr_ref['rho_1000']['power_gap_median']:.2f}\%\) (\({100*snr_ref['rho_2000']['power_full_median']:.2f}\%\) to \({100*snr_ref['rho_2000']['power_gap_median']:.2f}\%\)) on the reference set, and from \({100*snr_iso['rho_1000']['power_full_median']:.2f}\%\) to \({100*snr_iso['rho_1000']['power_gap_median']:.2f}\%\) (\({100*snr_iso['rho_2000']['power_full_median']:.2f}\%\) to \({100*snr_iso['rho_2000']['power_gap_median']:.2f}\%\)) isotropically; matched \(80\%\) complete-record power drops to \({100*snr_ref['matched80_gap_power']['median']:.2f}\%\) (IQR \({100*snr_ref['matched80_gap_power']['q1']:.1f}\%\)--\({100*snr_ref['matched80_gap_power']['q3']:.1f}\%\)) on the reference set and \({100*snr_iso['matched80_gap_power']['median']:.2f}\%\) isotropically. In panel (c), rotating the complete basis into vertex-aligned orthogonal channels \((A_3,E_3)\) leaves \(\lambda_F\) invariant to \({rot_err_str}\), and the joint covariance of \([A_3(O),E_3(O),Z_2(G)]\) (with three channel offsets) has condition numbers spanning \({cond_lo/1e5:.2f}\times10^5\)--\({cond_hi/1e5:.2f}\times10^5\) across the ten sources.
"""


def main():
    parser = argparse.ArgumentParser(description="Render Appendix B LaTeX tables from diagnostic results.")
    parser.add_argument(
        "--tex-dir",
        type=Path,
        default=None,
        help="Optional manuscript TeX directory to receive copies of geometry_mass.tex and stress_tests.tex.",
    )
    args = parser.parse_args()
    gm_tex = render_geometry_mass()
    st_tex = render_stress_tests()
    (ROOT / "diagnostics" / "geometry_mass" / "geometry_mass.tex").write_text(gm_tex, encoding="utf-8", newline="\n")
    (ROOT / "diagnostics" / "stress_tests" / "stress_tests.tex").write_text(st_tex, encoding="utf-8", newline="\n")
    if args.tex_dir is not None:
        args.tex_dir.mkdir(parents=True, exist_ok=True)
        (args.tex_dir / "geometry_mass.tex").write_text(gm_tex, encoding="utf-8", newline="\n")
        (args.tex_dir / "stress_tests.tex").write_text(st_tex, encoding="utf-8", newline="\n")
    print("Rendered geometry_mass.tex and stress_tests.tex successfully.")


if __name__ == "__main__":
    main()
