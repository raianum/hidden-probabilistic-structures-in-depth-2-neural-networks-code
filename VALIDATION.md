# Reproducibility audit, 22 December 2026 — manuscript v5e

Both original training datasets are present and unmodified. Both panels were regenerated from their raw parameters (no digitized fitting input). The current v5e Eq. (1.21) correctly defines independent scale xi and amplitude tau, in contrast to the preceding v5c draft.

| n | ell | xi computed | tau computed | R² |
|---:|---:|---:|---:|---:|
|0|1|0.131441907|7.460717489|0.969301|
|0|2|0.082985868|-7.911975849|0.962531|
|0|3|0.065585118|8.313430170|0.958655|
|1|1|0.067183678|8.481742011|0.706636|
|1|2|0.050062599|-9.018862763|0.681374|
|1|3|0.041735344|9.502439111|0.668806|

All six (xi,tau) pairs agree with the rounded reported pairs. Both original datasets comprise 10000 x 200 arrays with identical seeded hidden features and 40,248 positive-a selected parameters. The maximum coordinate differences comparing the corresponding 92 vector-PDF marker centers are: h0, b 7.80e-5 and C_k 5.56e-6; h1, b 3.09e-4 and C_k 3.46e-6. The maximum plotted-curve errors at PDF vertices are h0 3.52e-6 and h1 4.37e-6. Differences are compatible with PDF coordinate precision. The 30 fit-bin masks agree.

Mean final MSE: h0 1.21446319e-5; h1 1.25537917e-5. Saved MSE vs recalculated MSE on 32 evenly spaced runs: maximum absolute differences h0 2.91e-11, h1 1.82e-11. h0 has a legacy schema, lacks xs/ys/predictions/target metadata; its target is independently verified by recomputed MSE. Its original bytes and config remain unchanged.

## Remaining manuscript clarification

Page 18 still says negative-a triples were replaced by their sign-reversed counterparts. This is inconsistent with the original Figure 3 data: the positive-a restriction without folding matches both panels. Explicit folding selects 80,039 coefficients instead of 40,248 and produces tau values about twice as large (for ell=1, h0 15.00746 instead of 7.46072; h1 17.01355 instead of 8.48174). The default implementation intentionally does not fold. Suggested manuscript change: explicitly state that only original triples with 9 <= a <= 11 are selected; do not imply negative-a triples were included.

The historical bins are 100 equal-width bins between the actual minimum and maximum of selected b (width 0.9999907684, approximately one), rather than exact fixed unit-width edges. An exact-unit option is provided and yields similar results. State the actual method or use "approximately unit-width" if exact reproduction is desired.

The supplementary window audit computes fits at a0=9,10,11,12,13, using the same positive-a selection. The fitted scale remains of comparable magnitude; relative changes can reach roughly 12% across these windows. The full values are reported in the data repository's results/window_audit.csv, rather than asserting exact invariance.

## Execution

Six numerical tests passed under Linux, Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8. Tests cover formula normalization, synthetic fitting, raw metadata and fit values, PDF point/curve comparisons, symmetry-folding diagnostics, and exact bin edges. Full original MPS training was not executed (PyTorch and MPS unavailable); the training script compiles and its CLI was checked. The original pinned versions have not been installed here. Figure 2 is out of scope.

Both-panel original-data reproduction is verified. Public release still requires the remaining wording clarification and author-approved licensing.
