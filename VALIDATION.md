# Figure 3 reproducibility validation — arXiv:2612.39320v1

The two original training datasets were checked against the original source archive and are byte-for-byte identical. Both panels were independently regenerated from saved training parameters, without using PDF reference coordinates as fitting input. Eq. (1.21) fits the scale xi and amplitude tau independently.

| n | ell | xi computed | tau computed | R² |
|---:|---:|---:|---:|---:|
|0|1|0.131441907|7.460717489|0.969301|
|0|2|0.082985868|-7.911975849|0.962531|
|0|3|0.065585118|8.313430170|0.958655|
|1|1|0.067183678|8.481742011|0.706636|
|1|2|0.050062599|-9.018862763|0.681374|
|1|3|0.041735344|9.502439111|0.668806|

All six (xi, tau) pairs agree with the rounded values reported in the preprint. Both datasets contain 10000 x 200 parameter arrays; the two targets use identical seeded hidden features. Each panel has 40,248 selected triples and 30 fitting bins. The two original reference tables contain 92 encoded vector markers per panel (80 within the displayed window).

## Independent comparison with the public preprint

The public [arXiv PDF](https://arxiv.org/pdf/2612.39320v1) was independently calibrated using its axis coordinates. The regenerated results agree with the extracted marker centers and curve vertices within the following maximum absolute differences:

| Target | b | C_k | fitted curve |
|---|---:|---:|---:|
| h0 | 6.01e-5 | 5.72e-6 | 6.99e-6 |
| h1 | 1.67e-4 | 5.96e-6 | 4.66e-6 |

The fitting masks agree. Differences are compatible with PDF coordinate precision. To regenerate the independent public-PDF references, follow the optional instructions in [README.md](README.md). Existing reference tables are retained unchanged.

Mean final MSE: h0 1.21446319e-5; h1 1.25537917e-5. Saved versus recalculated MSE on 32 evenly spaced runs: maximum absolute differences h0 2.91e-11, h1 1.82e-11. The h0 file contains the core arrays; its target and input grid are checked using the saved coefficients and MSE.

## Supplementary diagnostics

The original bin width is approximately one (0.9999907684). Exact unit-width binning is available as a supplementary analysis. The window analysis at a0=9,10,11,12,13 shows a maximum range of fitted xi of about 12% relative to the a0=10 value. The full values, together with other diagnostic settings, are recorded in the [data repository](https://github.com/raianum/hidden-probabilistic-structures-in-depth-2-neural-networks-data) at `results/window_audit.csv`. These are distinct from the Figure 3 procedure.

## Execution

On 30 December 2026, the pinned analysis requirements were installed in a new Linux Python 3.12.16 virtual environment (NumPy 2.0.2, SciPy 1.13.1, Matplotlib 3.9.4). Both-panel regeneration, reference verification, all six original numerical tests, and the supplementary window audit passed. The original and regenerated numerical CSV files were byte-for-byte identical. A reduced-size CPU training check passed with PyTorch 2.8.0+cpu. Full training on the original MPS hardware was not performed in this environment. Figure 2 is outside the scope of this repository.

The supplied training arrays and numerical results are unchanged. The existing machine-readable CSV identifiers are retained to preserve byte-for-byte reproduction and compatibility with existing readers. For their meanings, see the [data repository documentation](https://github.com/raianum/hidden-probabilistic-structures-in-depth-2-neural-networks-data#reproduced-results).
