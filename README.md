# Hidden Probabilistic Structures in Depth-2 Neural Networks — Figure 3 code

Code accompanying Raian Suzuki, Saori Morimoto, and Makoto Katori, *Hidden Probabilistic Structures in Depth-2 Neural Networks* ([arXiv:2612.39320v1](https://arxiv.org/abs/2612.39320v1)). This repository reproduces **Figure 3 only**; Figure 2 is outside its scope.

Original training data are available from the [companion data repository](https://github.com/raianum/hidden-probabilistic-structures-in-depth-2-neural-networks-data).

## Installation and reproduction

Clone both repositories into the same parent directory, then enter the code directory:

```bash
git clone https://github.com/raianum/hidden-probabilistic-structures-in-depth-2-neural-networks-code.git
git clone https://github.com/raianum/hidden-probabilistic-structures-in-depth-2-neural-networks-data.git
cd hidden-probabilistic-structures-in-depth-2-neural-networks-code
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce_figure3.py
```

Alternatively, specify an explicit data-repository location:

```bash
python reproduce_figure3.py --data-dir /path/to/data-repository
```

Outputs appear under `output/`: `figure3a.pdf`, `figure3b.pdf`, `fit_results.csv`, `bins_h0.csv`, `bins_h1.csv`, and `run_metadata.json`. The default uses both original NPZ datasets; reference coordinates extracted from PDF figures are used only for verification, not fitting. Use `--order 0` or `--order 1` for a single panel.

## Numerical procedure

For each target, select the triples with a in [9, 11], divide the range of selected b values into 100 equal-width bins (approximately unit width), and sum the output coefficients c in each bin. Use the 30 bin centers in [-15, 15] for fitting. For fixed n, ell, and a0, the fitted function is Eq. (1.21) of the preprint:

```text
C(b) = tau * H_k(s*b) * exp(-(s*b)^2) / sqrt(pi * 2**k * k!)
k = n + 2*ell + 1
s = 1 / sqrt(a0**2 + xi**(-2))
```

Here xi > 0 and tau is real. For each trial scale s, tau is estimated by ordinary least squares. A grid search and bounded scalar minimization determine the scale; amplitude and scale are fitted independently.

Supplementary diagnostics, separate from Figure 3, can be run with `python audit_windows.py`. Optional analysis parameters include `--binning fixed` (exact unit-width edges), `--a-center` (9 through 13), and `--output-dir`.

## Verification

```bash
python verify_release.py
python -m unittest discover -s tests -v
```

The checks compare original data, all six rounded (xi, tau) pairs, and figure coordinates supplied in the data repository. NumPy, SciPy, and Matplotlib suffice for this analysis.

For optional independent comparison with the arXiv PDF, install PyMuPDF separately:

```bash
python -m pip install PyMuPDF==1.26.6
mkdir -p output
curl -L --fail https://arxiv.org/pdf/2612.39320v1 -o output/arxiv_2612.39320v1.pdf
python extract_pdf_reference.py output/arxiv_2612.39320v1.pdf output/arxiv_reference
python verify_release.py --reference-dir output/arxiv_reference
```

The extractor uses PDF-specific calibration and checks the input SHA-256; the supplied reference tables remain unchanged. If the PDF file differs from the verified copy, extraction requires a new calibration. See [VALIDATION.md](VALIDATION.md).

## Optional independent training rerun

The training protocol uses p=200, R=10000 trials per target, N=1000 evenly spaced inputs on [-1,1], beta=1, float32, up to 1000 epochs, Adam (learning rate 0.001), and regularization 0.01*mean(c**2). The fixed hidden parameters a and b are sampled uniformly on [-50,50] using NumPy RandomState(0); the initial c has mean zero and standard deviation 0.01 using default_rng(run index). Only c is optimized. Each batch contains 64 independent runs. Loss changes are checked every 50 epochs from epoch 200; converged coefficients are frozen, and all runs are retained.

```bash
python -m pip install -r requirements-training.txt
# Small training execution check (not the paper's full experiment):
python train_fast_mps.py --data-dir ./output/training_check --device mps --smoke-test
# Full independent rerun into a separate directory:
python train_fast_mps.py --data-dir ./output/regenerated_data/data --device mps
python reproduce_figure3.py --data-dir ./output/regenerated_data --output-dir ./output/regenerated_fit --independent-rerun
```

Apple Silicon with MPS is used for the original training protocol. CPU and CUDA can be selected as alternatives; their numerical results need not be identical. For a CPU smoke test, on a machine with a CPU-supported PyTorch installation, replace `--device mps` with `--device cpu`. Reduced-size smoke-test data are not inputs to the full Figure 3 analysis. The original datasets are kept separately and should not be overwritten. The h0 dataset contains the core parameter arrays and metadata; its grid and target are reconstructed from the protocol and checked against stored MSE values.

## Environment

Recommended Python 3.10–3.12. Figure 3 reproduction and all six tests were verified on Linux with Python 3.12.16, NumPy 2.0.2, SciPy 1.13.1, and Matplotlib 3.9.4, using the pinned analysis requirements. A reduced CPU training check was verified using PyTorch 2.8.0+cpu. Full MPS retraining has not been independently rerun in this verification environment. The code covers Figure 3, not Figure 2.

## Citation and license

Please cite the [associated preprint](https://arxiv.org/abs/2612.39320v1) when using the code. See [CITATION.cff](CITATION.cff). This repository is licensed under the [MIT License](LICENSE); the companion dataset is separately licensed under CC BY 4.0 (see the [data licensing scope](https://github.com/raianum/hidden-probabilistic-structures-in-depth-2-neural-networks-data/blob/main/LICENSING.md)).

## Use of generative AI

ChatGPT (OpenAI) was used as an auxiliary tool for organizing the companion materials, preparing documentation, implementing reproducibility checks, and numerical testing. The original numerical datasets were preserved without modification. The authors have verified the contents of these materials and take full responsibility for them. See the [AI Use Declaration in the manuscript](https://arxiv.org/html/2612.39320v1) for the use of ChatGPT in preparing the paper.
