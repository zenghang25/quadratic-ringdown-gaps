# Viewing-geometry, isotropic-orientation, and remnant-mass diagnostics

This diagnostic evaluates three robustness suites for the nine-mode plus local Kerr-tangent two-channel LISA $A,E$ model on the ten high-resolution SXS ExtCCE waveforms:

1. **Inclination ladder (`results/inclination_ladder_cells.csv`)**: $\iota \in \{15^\circ, 30^\circ, 45^\circ, 60^\circ, 75^\circ, 90^\circ\}$ across all 10 sources, 3 fit starts ($t_0/M \in \{12, 16, 20\}$), 2 reference sky directions, and both shared gap widths ($\tau_Q$ and 190 s starting at $3\tau_Q$) at $M_{f,z} = 3\times 10^6\,M_\odot$ (720 rows; nests the 120-configuration reference ensemble at $60^\circ, 90^\circ$).
2. **Isotropic orientation ensemble (`results/isotropic_geometry_cells.csv`)**: 20 independent random draws of $(\cos\iota, \varphi_0, \lambda, \sin\beta, \psi)$ per `(source, start)` with fixed seed `20261204` at $M_{f,z} = 3\times 10^6\,M_\odot$ (600 paired configurations across both gap widths, 1,200 rows).
3. **Two-channel remnant-mass scaling (`results/mass_scaling_cells.csv`)**: $M_{f,z} \in \{1, 2, 3, 5, 10\}\times 10^6\,M_\odot$ on the 120 reference configurations across both gap widths (1,200 rows; nests $M_{f,z} = 3\times 10^6\,M_\odot$).

## Reproduce

From the repository root:

```bash
python diagnostics/geometry_mass/geometry_mass.py --baseline . --output diagnostics/geometry_mass/results
python diagnostics/stress_tests/render_stress_tables.py
```

Every row is checked against the exact two-term GLS block-deletion identity (`block_loss`) and generalized-eigenvalue phase bounds, and the 240 overlapping reference rows at $M_{f,z} = 3\times 10^6\,M_\odot$ are verified against `repro/results/extended_network_cells.csv`.
