# Distinguishability of a quadratic black hole ringdown mode in gapped gravitational-wave data

This repository accompanies Hang Zeng's study of the quadratic ringdown mode driven by the dominant 220 black hole oscillation. It contains the waveform extracts, numerical experiments, per-configuration results, and plotting code for the paper.

The paired-sampling calculation compares the same filtered detector output on two time grids. Its 960 records give the target information, refitting loss and angular-control rejection probability for each configuration. [Sampling results](diagnostics/common_observation/results/common_observation_cells.csv) · [Calculation](diagnostics/common_observation/common_observation.py)

The angular-mixing calculation tests how the results change when one linear Kerr mode contributes to several spherical harmonics. It records the response to the original injected waveform separately from the information in the quadratic target. [Angular-mixing results](diagnostics/angular_mixing/inputs/target_cells.csv) · [Injection probabilities](diagnostics/angular_mixing/inputs/threshold_probabilities.csv)

The geometry, mass-scaling, and stress-test diagnostics extend the two-channel LISA analysis across an inclination ladder, 600 paired isotropic orientations, redshifted remnant masses from $10^6$ to $10^7\,M_\odot$, the 4-yr Galactic confusion foreground, continuous nonlinear $(M_{f,z},\chi_f)$ profiling, Gaussian nuisance priors, gap timing/duration scans, and upstream single-link outages. [Geometry and mass summary](diagnostics/geometry_mass/results/geometry_mass_summary.json) · [Stress-test summary](diagnostics/stress_tests/results/stress_tests_summary.json)

## Reproduce the results

From the repository root, run the following command to reconstruct all reference and archived audit tables with the Python standard library. To verify Tables I, II(a), II(b), and V in `main.tex` directly against `repro/results/`, add `--tex path/to/main.tex` (Tables III and IV are generated directly by `diagnostics/stress_tests/render_stress_tables.py`). The guide also lists the commands for the diagnostic suites and figures. [Reproduction guide](REPRODUCE.md)

```bash
python check_tables.py
```

To repeat the reference calculations and diagnostics from the waveform extracts, use Python 3.12 with the pinned dependencies.

```bash
python -m pip install -r requirements.txt
python reproduce.py
python diagnostics/common_observation/common_observation.py --baseline . --output replay/common
python diagnostics/geometry_mass/geometry_mass.py --baseline . --output replay/geometry_mass
python diagnostics/stress_tests/stress_tests.py --baseline . --output replay/stress_tests
```

The calculations run offline once the dependencies are installed.

| Material | Location |
| --- | --- |
| Waveform extracts, Kerr frequency grids, and source records | [Input data](repro/data/) |
| Scalar, detector-channel, and coherent-injection calculations | [Analysis scripts](repro/) |
| Reference configuration-level tables and numerical checks | [Reference results](repro/results/) |
| Paired sampling with a common exposure and noise model | [Tables, covariance and summary](diagnostics/common_observation/results/) |
| Angular mixing and projections of the original injection | [Angular records](diagnostics/angular_mixing/inputs/) |
| Viewing geometry, 600 isotropic orientations, and mass scaling | [Geometry and mass records](diagnostics/geometry_mass/results/) |
| Nonlinear profiling, Gaussian priors, link preservation, and Galactic foreground | [Stress-test records](diagnostics/stress_tests/results/) |
| Independent checks of the filtered signal and covariance | [Verification](diagnostics/verification/) |
| Five manuscript figures plus two archived supplemental figures | [Vector figures](figures/) |
| SHA-256 digests of the distributed files | [Manifest](MANIFEST.sha256) |

## Credit and licensing

The original Python code in this repository is licensed under the MIT License. [Software license](LICENSE)

The scalar extracts derive from SXS:BBH:0305 and the waveform data released by Giesler and colleagues for SXS:BBH:2420 and 2423. Their source releases use CC BY 4.0. The scalar data manifest identifies the creators, exact files, checksums, and transformations. [SXS:BBH:0305](https://doi.org/10.5281/zenodo.1215528) · [Giesler et al. waveform data](https://doi.org/10.5281/zenodo.15086488) · [Scalar data manifest](repro/data/sources.json)

The ExtCCE extracts derive from SXS Collaboration records released under CC0 1.0. The ExtCCE manifest lists each source DOI, extraction radius, numerical resolution, processing steps, and license. [ExtCCE data manifest](repro/data/extcce/sources.json)

The same-harmonic experiment also uses the adjacent lower Cauchy resolution for all ten sources. The additional extracts, source checksums, Kerr frequencies and normalization are recorded with the experiment. [Same-harmonic input manifest](repro/data/sector_holdout_inputs.json)

## Author

- [Hang Zeng](https://github.com/zenghang25)
