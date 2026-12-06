# Reproducing the numerical results

**Article** — Distinguishability of a quadratic black hole ringdown mode in gapped gravitational-wave data  
**Author** — Hang Zeng

## Read the numerical tables

Run these commands from the repository root. The first reconstructs all reference and archived verification tables plus principal counts. The second verifies Tables I, II(a), II(b), and V in `main.tex` against `repro/results/` by TeX label (Tables III and IV are generated directly into `geometry_mass.tex` and `stress_tests.tex` by `diagnostics/stress_tests/render_stress_tables.py`). Both commands use the Python standard library.

    python check_tables.py
    python check_tables.py --tex path/to/main.tex

## Recompute from the waveform extracts

    python -m pip install -r requirements.txt
    python reproduce.py

The tested environment uses Python 3.12, NumPy 2.5.5, SciPy 1.18.1 and Matplotlib 3.11.2. After installation, all calculations above use the shipped inputs. All generated results go to repro/results/ and the five baseline publication figures to figures/. Each numerical process uses one BLAS thread. The test of the search between Kerr templates distributes its eight settings over four processes by default. The calibration alone can also be run in one process with python repro/offgrid_calibration.py --workers 1.

REFERENCE_ENVIRONMENT.json records the interpreter and packages that produced the release. A completed run writes its actual Python patch version and package versions to RUN_ENVIRONMENT.json in the working directory. This separates environment provenance from the numerical JSON payload. To repeat only the internal-deletion, calibration-window and additional-coordinate checks against previously generated intermediate results, run python repro/extended_checks.py. Its --check option recomputes the seven files and compares their bytes without replacing them.

## Sampling and angular diagnostics

From the repository root, use the same waveform extracts to reproduce the 960 configuration rows for the paired-cadence audit summarized in Appendix B.2. The output directory is created automatically. The two verification scripts check the signal and covariance by independent numerical integration.

    python diagnostics/common_observation/common_observation.py --baseline . --output replay/common
    python diagnostics/common_observation/render_table.py --results replay/common --output replay/bandwidth.tex
    python diagnostics/verification/check_covariance_integral.py --reference replay/common/covariance_lags.csv --output replay/quadrature
    python diagnostics/verification/independent_signal.py --baseline . --output replay/independent_signal.json

Compare the outputs with the [sampling records](diagnostics/common_observation/results/) and the [archived table](diagnostics/common_observation/bandwidth.tex). To reconstruct the angular-mixing audit summarized in Appendix B.2 and the corresponding old-injection statistics from the two supplied angular tables, run the following command.

    python diagnostics/angular_mixing/aggregate.py

The [angular calculation guide](diagnostics/angular_mixing/README.md) also gives the commands and dependencies for refitting the underlying waveforms.

## Geometry, remnant-mass, and stress-test diagnostics

From the repository root, run the following commands to reproduce Figs. 3 and 4 and Tables III and IV (viewing-geometry ladder, 600 paired isotropic orientations, five-point remnant-mass scaling, continuous two-channel nonlinear $(M_{f,z},\chi_f)$ profiling, Bayesian Gaussian nuisance priors, high-SNR power drops, upstream single-link preservation, two-channel gap-timing/duration scans, and the 4-yr Galactic confusion foreground):

    python diagnostics/geometry_mass/geometry_mass.py --baseline . --output diagnostics/geometry_mass/results
    python diagnostics/stress_tests/stress_tests.py --baseline . --output diagnostics/stress_tests/results
    python diagnostics/stress_tests/render_stress_tables.py
    python diagnostics/stress_tests/build_figures.py

Standalone PGFPlots figure sources are written to `diagnostics/stress_tests/fig_tex/` and compile with `pdflatex` (or via `python diagnostics/stress_tests/build_figures.py --compile`) to `figures/geometry_mass.pdf` and `figures/stress_robustness.pdf`.

## Locate each result

| Manuscript item / archived audit | Records in repro/results/ unless another path is given |
| --- | --- |
| Table I, scalar powers and counts | checks.json and scan.csv. Select 0305, start 12, mass 3000000, rcl noise and tangent model. |
| Figure 1, lost conditional residual and nuisance refit | scalar_blocks.csv and scan.csv. The residual and refit each use the complete-record distinguishable squared SNR as denominator. |
| Table II(a), background-mode comparison | model_diagnostics_backgrounds.csv, 840 rows. Each of the seven models is fitted to the same 120 configurations. Each retention ratio uses its own complete-record denominator. |
| Table II(b), fixed-design 442 comparison | overtone442_cells.csv and overtone442_summary.json. Select dt=0.5 and mask=190s. The three printed rows use nine_original, ten_same_injection, and ten_joint. |
| Figure 2, network retention and refitting | Top panels use network.csv (level=high, family=extended, gap_start_tau=3.0); bottom panels use extended_network_cells.csv and extended_network_summary.json. |
| Figure 3 and Table III, viewing geometry, 600 isotropic orientations, mass scaling, and Galactic foreground | [Inclination ladder](diagnostics/geometry_mass/results/inclination_ladder_cells.csv), [600 isotropic draws](diagnostics/geometry_mass/results/isotropic_geometry_cells.csv), [remnant-mass scaling](diagnostics/geometry_mass/results/mass_scaling_cells.csv), [summary](diagnostics/geometry_mass/results/geometry_mass_summary.json), [Galactic foreground](diagnostics/stress_tests/results/galactic_foreground.csv), and rendered [geometry_mass.tex](diagnostics/geometry_mass/geometry_mass.tex). |
| Figure 4 and Table IV, gap scans, nonlinear profiling, Gaussian priors, and upstream link outages | [Nonlinear two-channel profile](diagnostics/stress_tests/results/nonlinear_profile_2ch.csv), [prior sweep](diagnostics/stress_tests/results/prior_sweep.csv), [high-SNR powers](diagnostics/stress_tests/results/high_snr_power.csv), [gap-position scan](diagnostics/stress_tests/results/gap_position_scan.csv), [gap-width scan](diagnostics/stress_tests/results/gap_width_scan.csv), [upstream links and staggered masks](diagnostics/stress_tests/results/link_and_staggered.csv), [summary](diagnostics/stress_tests/results/stress_tests_summary.json), and rendered [stress_tests.tex](diagnostics/stress_tests/stress_tests.tex). |
| Figure 5, angular null and controlled power | network.csv. Upper and lower panels use the same records; lower panels zoom to 0–5%. |
| Table V, stratified calibration between mass/spin templates | offgrid_strata.csv, offgrid_summary.json, offgrid_contrasts.csv, offgrid_auditor.csv, extended_extra_nulls.csv, and extended_offgrid_summary.json (mask=tau; 32 reserved + 180 complementary coordinates). |
| Appendix B.2 audit: paired sampling under a common exposure | [Per-configuration records](diagnostics/common_observation/results/common_observation_cells.csv), [summary](diagnostics/common_observation/results/common_observation_summary.json), and archived [bandwidth.tex](diagnostics/common_observation/bandwidth.tex). |
| Appendix B.2 audit: spheroidal–spherical angular mixing | [Target projections](diagnostics/angular_mixing/inputs/target_cells.csv), [threshold probabilities](diagnostics/angular_mixing/inputs/threshold_probabilities.csv), and archived [mixing.tex](diagnostics/angular_mixing/mixing.tex). |
| Appendix B.2 audit: source-level, fit-start, and resolution stability | model_diagnostics_sources.csv, model_diagnostics_excitations.csv, excitation_transfer.csv, extended_network_source_omission.csv, and convergence.csv. |
| Appendix C.2–C.3 audit: central search and coherent phase interference | search.csv, coherent_cells.csv, coherent_phase_curves.csv, coherent_search.csv, coherent_summary.json, and archived figure [coherent_interference.pdf](figures/coherent_interference.pdf). |
| Sec. V.C audit: cross-source h44 prediction and window sensitivity | sector_holdout_scores.csv, sector_holdout_primary.csv, sector_holdout_calibration.csv, sector_holdout_controls.csv, sector_holdout_summary.json, extended_donor_windows.csv, extended_donor_summary.json, and archived figure [sector_prediction.pdf](figures/sector_prediction.pdf). |
| Baseline numerical and provenance checks | amplitude_intervals.csv, paper_summary.json, profile.csv, network_checks.json, identity_checks.json, and raw_verification.json. |

## Units, trials and controls

The 442 calculation uses the same ten sources, three fit starts, two inclinations and two sky positions in each fit. The table in the paper uses the shared 190-s gap beginning three quadratic damping times after the fit start. The CSV also contains the shared one-damping-time gap and repeats both gap widths at the finer sampling interval of 0.25 remnant-mass time units. These choices give 1,920 rows. With baseline results in place, run `python repro/overtone442.py` to repeat this calculation.

For each row, distinguishable retention is the gapped noncentrality divided by the complete-record noncentrality for that same model. The refitting share divides the reduction in observed cost from refitting by the actual loss, the difference between complete and gapped noncentralities. The quoted medians are taken over the 120 individual ratios. At fixed injection and fixed tangents, adding 442 reduces both the complete and the gapped noncentrality in every configuration. Detection power uses the noncentral chi-square tail at the single-test 1% threshold and reference network SNR 200. The mass–spin search and its threshold calibration use the composite generalized likelihood-ratio test (maximizing the augmented and background likelihoods independently over the four- and nine-mode template banks).

The network calculation fixes the distance using the complete numerical strain through degree four at reference SNR 200. In the mass–spin coverage experiment the central source determines the complete linear-signal SNR. For each shifted truth the whole linear waveform is rescaled to that SNR, and the quadratic component receives the same distance factor. The gapped null and signal share that normalization. The 77 calibration coordinates and 32 validation coordinates are disjoint; four- and nine-mode excitations are separate strata in the nine-mode search. Confidence of the training order-statistic bound applies to its finite calibration set. Noise is independent between training and evaluation, and paired across truth positions and banks within each setting. The mixture power weights its specified input strata equally.

The angular control removes both m=±4 harmonics through degree four. The hybrid control restores fitted 440 and 441 components to it. The phase-replacement baseline instead subtracts the fitted quadratic waveform from the numerical strain; adding it back at its fitted phase recovers the original strain. Each configuration has its own amplitude interval for the separate (per-record 80%-matched) and coherent tests; nine-mode matched-80%-power angular-control rates across the paired filtered 0.5M and 0.25M readouts are derived directly from `diagnostics/common_observation/results/common_observation_cells.csv`. Waveform peak localization subtracts the mean `h22` offset over the final 50 native simulation time units before resampling onto peak-centered remnant-mass time via `t_native = t_peak_native + u * M_f / M_ref` (equivalently `u = (t_native - t_peak_native) * M_ref / M_f`), without modifying the stored strain. The held-out h44 experiment uses intact complex strain normalized to `r h_lm / M_f` in remnant-mass time with all amplitudes referenced to epoch `u = 16`, no detector noise, donor calibrations fitting `(220, 221, 222, offset)` to `h22` and `(440, 441, 442, 540, 220x220, offset)` to `h44` over `[16, 48)`, unweighted complex arithmetic-mean coupling across held-out donors (leave-one-source-out or mass-ratio holdout), and target linear baseline `(440, 441, 442, offset)` on `[12, 28)` scored on `[28, 44)`. Its prediction error is a source-domain quantity.

## Rebuild the optional raw inputs

The original data, checksums, units, versioned URLs and licenses are identified by repro/data/sources.json, repro/data/extcce/sources.json and repro/data/sector_holdout_inputs.json. For a full rebuild, additionally install h5py 3.16.0, qnm 0.4.4 and sxs 2026.0.8 as appropriate for the extractor. Cache directories for downloads can be chosen by the caller.

    python repro/prepare_data.py --cache scalar_raw
    python repro/prepare_extcce.py --cache extcce_raw
    python repro/verify_raw_extracts.py --scalar-cache scalar_raw --cce-cache extcce_raw
    python repro/prepare_offgrid_frequencies.py
    python repro/prepare_sector_holdout.py --cache extcce_sector_raw
    python repro/prepare_overtone442.py

The last command reconstructs repro/data/overtone442_frequencies.csv with qnm 0.4.4. It checks each frequency against the same-harmonic input manifest and obtains the spin derivative by a central difference of step 0.0001. To write a separate comparison copy, pass --output followed by the desired CSV path.

MANIFEST.sha256 lists the hashes of the distributed repository files, excluding the manifest itself.
