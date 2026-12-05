# Spin-weighted spheroidal--spherical angular mixing diagnostics

This directory evaluates the sensitivity of the four- and nine-mode fixed-design LISA $A,E$ fits to spin-weighted spheroidal--spherical harmonic mixing through $\ell'=4$ using the baseline inputs in `repro/`.

## Reconstruct the summary table

From this directory run:

```bash
python aggregate.py
```

This standard-library command verifies the shared columns of the two 1,440-row CSVs by configuration key, checks retention against the absolute noncentralities and the original-injection cross terms, computes all 36 grouped summaries, and writes `angular_aggregation.json` and `mixing.tex` (rendered from `mixing.template.tex`).

## Recompute the underlying fits and exports

Using the pinned numerical packages (`requirements-lock.txt`), run from `diagnostics/angular_mixing/`:

```bash
python -m pip install -r requirements-lock.txt
python -X utf8 -B src/diagnostic.py ../.. replay
python -X utf8 -B src/export_probabilities.py replay/angular_cells.csv replay/probabilities.csv
python -X utf8 -B src/export_coefficients.py ../.. src/diagnostic.py replay/coefficients.csv
```

Compare those three outputs with `inputs/injection_cells.csv`, `inputs/threshold_probabilities.csv`, and `inputs/mixing_coefficients.csv`. To recompute the target-only table separately, run `python -X utf8 -B src/angular_check.py ../.. replay_target` and compare `replay_target/angular_cells.csv` with `inputs/target_cells.csv`. Rebuilding the probability export uses the exact two-degree-of-freedom noncentral $\chi^2_2$ survival function at the single-test threshold $9.210340371976182$ with zero random draws.

## Selections and normalization

Select `family=extended`, `mask=190s` to reconstruct the nine-mode angular-mixing summary. Each fit covers the ten ExtCCE sources, three onset times, two sky directions, and two inclinations (120 configurations). Every angular prescription uses the same source distance per configuration, normalized to complete-record unmodified NR network SNR $200$ in $A$ and $E$, while holding either the original spherical tangents fixed or updating both Kerr tangents around the mixed linear waveform.

For the injection-mismatch comparison in Sec. V.B, select `model=mixed_updated_tangents` and `inc=60` (60 configurations). In `threshold_probabilities.csv`, `p_target_F/O` gives the detection power for an in-family linear mean plus the target, whereas `p_old_injection_F/O` gives the crossing probability when the original spherical linear injection is analyzed under the spheroidal-mixed basis. `inputs/parameters.json` records all numerical settings, and `inputs/external_inputs.csv` lists the 17 upstream `repro/` files and their SHA-256 digests.
