# Hidden Probabilistic Structures in Depth-2 Neural Networks — Figure 3 code

Companion numerical code for Raian Suzuki, Saori Morimoto, and Makoto Katori, *Hidden Probabilistic Structures in Depth-2 Neural Networks* (manuscript v5e, 22 December 2026).

This package reproduces both panels of Figure 3 from the original saved training parameters, with the scale xi and amplitude tau fitted independently as in Eq. (1.21). The data repository must be obtained separately.

## Installation and reproduction

Place this repository and the companion `hidden-probabilistic-structures-in-depth-2-neural-networks-data` repository alongside each other. The code and data are intentionally separate.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce_figure3.py
```

Alternatively, specify an explicit data-repository location:

```bash
python reproduce_figure3.py --data-dir /path/to/data-repository
```

Outputs appear under `output/`: `figure3a.pdf`, `figure3b.pdf`, `fit_results.csv`, `bins_h0.csv`, `bins_h1.csv`, and `run_metadata.json`. The default requires both original NPZ files; it never substitutes digitized reference points. Use `--order 0` or `--order 1` for only one panel.

The target basis is the Gaussian-weighted physicists' Hermite polynomial. For fixed n, ell, and a0, the fitted function is

    C(b) = tau * H_k(s*b) * exp(-(s*b)^2) / sqrt(pi * 2**k * k!)
    k = n + 2*ell + 1
    s = 1 / sqrt(a0**2 + xi**(-2))

with xi > 0 and tau real. For each trial scale s, tau is estimated analytically by ordinary least squares; the optimum scale is determined by a grid search followed by bounded scalar minimization. Neither amplitude nor scale is imposed by the theoretical representation.

### Binning and manuscript clarification

The historical procedure selects the original positive-a triples with a in [9,11] directly, without reflecting negative a. It divides the selected b minimum-to-maximum range into 100 equal-width bins (actual width 0.9999907684), keeping 30 centers in [-15,15] for least squares. This exactly reproduces the figure within PDF measurement precision. The current manuscript v5e still mentions folding negative a; that is not the procedure used for the published numerical values. Folding changes the amplitudes substantially. See VALIDATION.md.

The following options are clearly distinguished from the default historical reproduction:
- `--binning fixed`: exact bin edges -50, -49, ..., 50.
- `--fold-negative-a`: diagnostic only; reflect triples with negative a.
- `--a-center 9` through `--a-center 13`: other width-2 selection windows.
- `--output-dir`: use a different directory to prevent overwriting another analysis.

To reproduce the supplementary window and binning audit:

```bash
python audit_windows.py
```

## Verify reproducibility

```bash
python verify_release.py
python -m unittest discover -s tests -v
```

The checks compare both original raw datasets, all six rounded (xi,tau) pairs, and the vector coordinates of Figure 3 extracted from the v5e manuscript. Numerical analysis needs only NumPy/SciPy/Matplotlib; no GPU or PyTorch. The optional `extract_pdf_reference.py` uses PyMuPDF for the exact v5e PDF, which is not included.

## Regenerate training data (optional; computationally expensive)

The original mathematical training operations and standard parameters are retained: p=200, R=10000 trials per target, N=1000 evenly spaced inputs on [-1,1], beta=1, float32, up to 1000 epochs, Adam (learning rate 0.001), regularization 0.01*mean(c**2). Fixed a,b are uniform on [-50,50] using NumPy RandomState(0); c starts from Normal(0,0.01**2) using default_rng(run index). Only c is optimized. Each batch contains 64 independent runs. Loss changes are checked every 50 epochs from epoch 200, and converged coefficients are frozen. All runs are retained.

```bash
python -m pip install -r requirements-training.txt
# Quick execution check, NOT the paper's full experiment:
python train_fast_mps.py --data-dir ./output/training_check --device mps --smoke-test
# Full independent rerun into a separate directory:
python train_fast_mps.py --data-dir ./output/regenerated_data/data --device mps
python reproduce_figure3.py --data-dir ./output/regenerated_data --output-dir ./output/regenerated_fit
```

Original raw data are preserved in the companion repository. Never overwrite them with a rerun. CPU and CUDA are optional nonidentical reruns. The historical h0 file has an older metadata schema; the loader reconstructs its input grid and target from the protocol and verifies the recorded MSE against saved coefficients. No fabricated arrays are written to the original file.

## Environment and verification scope

Recommended Python 3.10–3.12. The original package pins NumPy 2.0.2, SciPy 1.13.1, Matplotlib 3.9.4 and PyTorch 2.8.0 for training. The audit ran on Linux with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8. All six numerical tests and both-panel original-data validation passed. The full original MPS retraining and an installation under the exact pinned versions were not executed. This package covers Figure 3, not Figure 2.

See VALIDATION.md for details. Citation metadata is provisional, with no asserted DOI. License selection remains pending author agreement.

## Use of Generative AI

Generative AI (ChatGPT, OpenAI) was used as an assistive tool for code organization, documentation, implementation of reproducibility checks, and numerical testing.

The original numerical datasets were preserved without modification. The reproduction scripts and automated tests were executed and verified by the first author.
