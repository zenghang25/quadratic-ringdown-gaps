# Diagnostic calculations for the quadratic ringdown gap analysis

This directory contains the paired-sampling, angular-mixing, viewing-geometry/mass-scaling, and robustness stress-test calculations for the paper. In a repository checkout you can run them directly with the waveform extracts in the parent directory. [Commands for a checkout](../REPRODUCE.md#sampling-and-angular-diagnostics)

| Directory | Calculation | Manuscript location |
| --- | --- | --- |
| `angular_mixing/` | Angular responses and frozen or updated Kerr derivatives. Identically keyed target and old-injection records, signed interference terms and conditional probabilities. | Sec. IV.C, Sec. V.B, and Appendix B.2 |
| `common_observation/` | Causal filtered detector outputs at two nested cadences with common noise, source fits, gaps and distances. | Sec. IV.C and Appendix B.2 |
| `geometry_mass/` | Inclination ladder (15°–90°), 600 paired isotropic orientations, and five-point remnant-mass scaling ($10^6$–$10^7\,M_\odot$). | Sec. IV.C, Fig. 3, and Appendix B.3 (Table III) |
| `stress_tests/` | Continuous nonlinear $(M_{f,z},\chi_f)$ 2-channel profiling, Gaussian nuisance priors, high-SNR power drops, upstream single-link preservation ($X_2/Y_2/Z_2$), two-channel gap-timing/duration scans, and 4-yr Galactic confusion foreground. | Sec. IV.D, Fig. 4, and Appendix B.4 (Table IV) |
| `verification/` | Separate numerical evaluations of the measurement model. | Checks on Appendix B.2 |

## Reproduce from the repository root

Install the dependencies listed in `requirements.txt` in a Python 3.12 environment. The angular aggregation and table rendering scripts use the Python standard library. Optional regeneration of the underlying angular fits has pinned dependencies in `angular_mixing/requirements-lock.txt`. From the repository root:

```text
python -m pip install -r requirements.txt
python diagnostics/angular_mixing/aggregate.py
python diagnostics/common_observation/common_observation.py --baseline . --output replay/common
python diagnostics/common_observation/render_table.py --results replay/common --output replay/bandwidth.tex
python diagnostics/verification/check_covariance_integral.py --reference replay/common/covariance_lags.csv --output replay/quadrature
python diagnostics/verification/independent_signal.py --baseline . --output replay/independent_signal.json
python diagnostics/geometry_mass/geometry_mass.py --baseline . --output replay/geometry_mass
python diagnostics/stress_tests/stress_tests.py --baseline . --output replay/stress_tests
python diagnostics/stress_tests/render_stress_tables.py
python diagnostics/stress_tests/build_figures.py
```

Compare the files in `replay/common/` with `common_observation/results/`. The four-mode numerical angular control and the in-family quadratic signal denote different inputs. Full and gapped refer to observations of the same input. The distance factor is fixed before adding the common exposure filter or changing cadence. Each of the 120 source and geometry combinations is repeated for two linear backgrounds, two gap widths and two cadences (960 rows). See the directory guides for the frequency integral, signal history, column definitions, and commands used to rebuild the tables. The additional angular checks use the original observation model. The sampling calculation uses the single-spherical-component templates.

The independent covariance check uses composite Gauss–Legendre quadrature of the continuous one-sided spectrum times the fourth-order exposure power response and a cosine at each of the 384 lags. It integrates in cycles per redshifted remnant-mass time unit. The final integration limit is 512 cycles per unit, with a separate check at 256. The analytic continuous coarse-band variance and the finite-frequency reference convention of the baseline differ by about one part in 10⁸. The JSON reports both the absolute covariance comparison (in those original variance units) and the normalized shape comparison in the whitened operator norm.

SHA-256 digests for the contents of this directory are recorded in `diagnostics/MANIFEST.sha256` (and included in the repository root `MANIFEST.sha256`). The baseline data and their original licences and provenance are documented in `repro/data/`.
