# BayDiff-Python-ClaudeOptimized

A Python port of **Baydiff** (Bayesian diffusion chronometry of forsterite zoning in olivine), with an optional fast solver.

Original MATLAB software: Anderson, K. R. and Lynn, K. J. (2024), *Baydiff: Bayesian diffusion chronometry for volcanic systems*, v1.0.0, USGS software release, https://doi.org/10.5066/P1W9BY2S ([code](https://code.usgs.gov/vsc/petro/tools/baydiff)). Please cite the original when using this port.

## How it was produced

The port was written with an AI coding assistant (Claude Code, Anthropic) working from the Baydiff v1.0.0 source and user manual, and was then checked as follows:

- **Forward model** (`fodiff.m` → `baydiff/fodiff.py`): a line-by-line port, including MATLAB's `pchip` interpolation, compiled with numba. Compared against the original running in GNU Octave, it matches to 7×10⁻¹⁴ Fo (`tests/test_fodiff_parity.py`).
- **Inversion** (`baydiff.m`, `mcmcwrapper.m` → `baydiff/inversion.py`): the same priors, parameter handling and statistics. MCMC uses `emcee`, which implements the same affine-invariant (Goodman–Weare) sampler as `gwmcmc`. It recovers the synthetic profile from `DEMO_baydiff.m` (true 20 d; recovered 25.6 d, 95%: 17–42 d) (`tests/test_demo_recovery.py`).

## Additions (off by default)

| Setting (JSON) | What it does | Checked against |
|---|---|---|
| `"solver": "implicit"` | Crank–Nicolson time stepping with the original grid and stencil. It uses at most 200 time steps, whatever the duration, and is 3–20× faster. | Original solver: max difference 0.008 Fo (`tests/test_implicit_accuracy.py`). |
| `"initialCondition": "resorption"` | No overgrowth. The crystal starts homogeneous and its surface is held at the rim Fo. Parameter `resorb` (µm) lets the surface dissolve inward at a constant rate. | Synthetic recovery (`tests/test_resorption_recovery.py`). |
| `"fO2_mode": "dQFM"` | Estimates fO₂ as an offset from the QFM buffer, so fO₂ follows T and P. | — |
| `"orientation": "isotropic"` | Unknown crystal orientation: γ is estimated with prior p(γ) ∝ sin γ. | — |

In every mode, durations long enough that the profile has reached steady state stop at 3L²/D. This is exact (the output is bit-identical) and only saves time.

## Use

```
pip install -r requirements.txt
cd examples
python make_demo_data.py
python ../run_baydiff.py INPUTS_demo_fast.json     # or INPUTS_demo.json for the original solver
```

`run_baydiff.py` reads the same JSON settings and spreadsheet layout as the MATLAB `baydiff(inputfile)`, and writes the statistics and figures to the output folder.

## License

CC0 1.0 Universal (public domain dedication); see `LICENSE`. The original Baydiff is likewise in the U.S. public domain (`LICENSE_baydiff_original.md`). Provided as is, with no warranty.
