# Paired sampling under a common filtered detector readout

The records in `results/` measure what changes when additional samples are observed from the same continuous-time boxcar-filtered LISA $A,E$ process at $\Delta t=0.5M$ and $0.25M$. They complement the native-grid baseline records in `repro/results/`.

## Reproduce from the repository root

```bash
python diagnostics/common_observation/common_observation.py --baseline . --output replay/common
python diagnostics/common_observation/render_table.py
```

Key design choices:
- Apply four cascaded causal unit-area boxcar exposures of width $w=0.25M$ (power transfer $\operatorname{sinc}^8(fw)$) to both analytical modes and interpolated numerical-relativity waveforms before sampling at $\Delta t=0.5M$ and $0.25M$.
- Use the baseline one-sided $A,E$ secondary-noise spectrum (fractional-frequency units, identical independent channels), continued above coarse Nyquist and integrated with exact lag weights to construct the filtered Toeplitz covariance.
- Keep physical source distance, mode excitations, and physical gap intervals matched across both cadences.
