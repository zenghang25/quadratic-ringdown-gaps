# Nonlinear profiling, Gaussian priors, and link-outage diagnostics

This directory contains four targeted robustness suites extending the baseline two-channel LISA $A,E$ nine-mode plus local-tangent calculation:

1. **Continuous nonlinear $(M_{f,z}, \chi_f)$ variable projection (`results/nonlinear_profile_2ch.csv`)**: compares linearized local Kerr-tangent retention against continuous nonlinear $(M_{f,z}, \chi_f)$ profile-likelihood refitting across all 24 configurations of `ExtCCE:0001` ($q=1$) and `ExtCCE:0010` ($q=4$) for both four- and nine-mode backgrounds and both gap widths ($\tau_Q$ and 190 s).
2. **Bayesian Gaussian nuisance priors & high-SNR LISA power (`results/prior_sweep.csv`, `results/high_snr_power.csv`)**: evaluates the exact prior-augmented GLS block-deletion identity ($H_{D,\Lambda} = H_D + \Lambda_0$) across spectator-mode priors $\sigma_{\rm spec} = \gamma|a_{220}|$ and inspiral-informed Kerr parameter priors $\sigma_{\ln M} = \sigma_\chi$, plus detection power drops at $\rho_{\rm NR} \in \{200, 500, 1000, 2000\}$ and matched $80\%$ complete-record power.
3. **Upstream single-link outages, staggered masks, and two-channel gap scans (`results/link_and_staggered.csv`, `results/gap_position_scan.csv`, `results/gap_width_scan.csv`)**: quantifies preservation of the uncorrupted Michelson variable ($X_2, Y_2$, or $Z_2$) during single-link outages under the exact joint covariance, staggered $A/E$ masks, two-channel gap-start scans over $[0,5]\tau_Q$, and gap-duration scans over $30$--$300\,\mathrm{s}$.
4. **4-yr Galactic white-dwarf confusion foreground (`results/galactic_foreground.csv`)**: adds Robson et al. (2019) Eq. (14) mapped via the sky-averaged TDI-2 $A_2$ transfer function across $M_{f,z} \in \{1, 2, 3, 5, 10\}\times 10^6\,M_\odot$.

## Reproduce

From the repository root:

```bash
python diagnostics/stress_tests/stress_tests.py --baseline . --output diagnostics/stress_tests/results
python diagnostics/stress_tests/render_stress_tables.py
python diagnostics/stress_tests/build_figures.py
```

The standalone PGFPlots figure sources are written to `fig_tex/` and compile with `pdflatex` to produce `figures/geometry_mass.pdf` and `figures/stress_robustness.pdf`.
