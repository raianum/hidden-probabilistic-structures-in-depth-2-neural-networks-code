"""Shared data validation, Eq. (1.21) free-amplitude fit, and plotting."""
import argparse
import csv
import json
from pathlib import Path
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, MaxNLocator
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import eval_hermite, factorial

ROOT = Path(__file__).resolve().parent

# Stable identifiers used in the existing result tables.
CORE_H0_FORMAT_ID = "legacy_h0"
EXTENDED_FORMAT_ID = "extended"

EXPECTED = {
    "p": 200, "beta": 1.0, "n_runs": 10000, "n_train": 1000,
    "epochs": 1000, "lr": 0.001, "lambda_c": 0.01, "batch_runs": 64,
    "seed_ab": 0, "seed_c": "run index", "convergence_start": 200,
    "convergence_window": 50, "convergence_tol": 1e-6, "device": "mps",
    "regularization": "lambda_c * mean(c**2)", "stopped_runs_frozen": True,
}


def compute_c_sum_vs_b(all_a, all_b, all_c, a_min, a_max, n_bins_b=100):

    mask_a = (all_a >= a_min) & (all_a <= a_max)

    b_sel = all_b[mask_a]
    c_sel = all_c[mask_a]

    if len(b_sel) < 10:
        return None

    b_edges = np.linspace(b_sel.min(), b_sel.max(), n_bins_b + 1)
    b_centers = 0.5 * (b_edges[:-1] + b_edges[1:])

    c_sum, _ = np.histogram(b_sel, bins=b_edges, weights=c_sel)

    return b_centers, c_sum, len(b_sel)

def model(b, c1, c2, fit_order=3):
    """Normalized H_fit_order(u) exp(-u**2), with free amplitude c1."""
    u = c2 * np.asarray(b)
    coefficients = np.zeros(fit_order + 1)
    coefficients[fit_order] = 1 / np.sqrt(np.pi * 2**fit_order * math.factorial(fit_order))
    return c1 * np.polynomial.hermite.hermval(u, coefficients) * np.exp(-u**2)

def solve_alpha_from_c2(c2, a_rep, beta):

    if beta == 0:
        raise ValueError("beta must be nonzero")

    if a_rep == 0:
        return c2, "ok"

    ratio = c2 * a_rep / beta
    denom_sq = 1.0 - ratio ** 2

    if denom_sq <= 0:
        return np.nan, (
            f"|c2 * a / beta| = {abs(ratio):.4g} >= 1; "
            "No real xi exists for these parameters."
        )

    alpha = c2 / np.sqrt(denom_sq)

    return alpha, "ok"


def hermite_degree(n, ell):
    return n + 2 * ell + 1


def fit_curve(b, y, n, ell, a_rep=10):
    degree = hermite_degree(n, ell)

    def fit_at(scale):
        basis = model(b, 1.0, scale, degree)
        amplitude = np.dot(basis, y) / np.dot(basis, basis)
        return float(np.sum((y-amplitude*basis)**2)), float(amplitude)

    # Preserve the original analytic amplitude and scale search.
    grid = np.linspace(1e-6, 1.0/a_rep, 6001)
    values = np.array([fit_at(s)[0] for s in grid])
    candidates = [(values[0], grid[0]), (values[-1], grid[-1])]
    for i in range(1, len(grid)-1):
        if values[i] <= values[i-1] and values[i] <= values[i+1]:
            res = minimize_scalar(lambda s: fit_at(s)[0],
                                  bounds=(grid[i-1], grid[i+1]),
                                  method="bounded", options={"xatol": 1e-14})
            candidates.append((res.fun, res.x))
    _, scale = min(candidates)
    sse, amplitude = fit_at(scale)
    xi, status = solve_alpha_from_c2(scale, a_rep, 1)
    if status != "ok" or not 0 < scale < 1.0/a_rep:
        raise ValueError(f"Invalid xi for n={n}, ell={ell}: {status}")
    # Independently evaluate the polynomial and validate the fitted statistics.
    u = scale * b
    basis = eval_hermite(degree, u) / np.sqrt(np.pi * 2**degree * factorial(degree)) * np.exp(-u**2)
    np.testing.assert_allclose(np.dot(basis, y) / np.dot(basis, basis), amplitude, rtol=1e-6)
    np.testing.assert_allclose(np.sum((y - amplitude * basis)**2), sse, rtol=1e-6)
    np.testing.assert_allclose(xi / np.sqrt(1 + (a_rep * xi)**2), scale, rtol=1e-9)
    return dict(n=n, ell=ell, k=degree, tau=amplitude, s=float(scale),
                xi=float(xi), r2=1-sse/float(np.sum((y-y.mean())**2)),
                sse=sse, rmse=float(np.sqrt(sse/len(y))))


def load_data(directory, n, *, binning="historical", a_rep=10, fold_negative_a=False):
    config = json.loads((directory / "config.json").read_text())
    for key, value in EXPECTED.items():
        if key == "device" and config.get(key) in ("mps", "cpu", "cuda"):
            continue
        if config.get(key) != value:
            raise ValueError(f"{directory}: {key}={config.get(key)!r}, expected {value!r}")
    raw_path = directory / "raw_results.npz"
    with np.load(raw_path, allow_pickle=False) as data:
        a, b, c = (data[key] for key in ("a", "b", "c"))
        shape = (EXPECTED["n_runs"], EXPECTED["p"])
        if any(arr.shape != shape or not np.isfinite(arr).all() for arr in (a, b, c)):
            raise ValueError("Invalid parameter arrays")
        for key in ("p", "beta", "n_runs"):
            if data[key].item() != EXPECTED[key]:
                raise ValueError(f"Raw metadata mismatch: {key}")
        rng = np.random.RandomState(EXPECTED["seed_ab"])
        for arr in (a, b):
            np.testing.assert_array_equal(arr, rng.uniform(-50, 50, shape).astype(np.float32))
        # The h0 dataset contains the core metadata. Check additional values if present;
        # for the core h0 schema, independently verify the target/grid via MSE.
        basic_schema = "hermite_order" not in data.files
        if basic_schema and n != 0:
            raise ValueError("Missing target metadata for h1")
        if "hermite_order" in data.files and int(data["hermite_order"]) != n:
            raise ValueError("Incorrect raw training target")
        if "hermite_order" in config and config["hermite_order"] != n:
            raise ValueError("Incorrect configuration target")
        if not basic_schema and ("hermite_order" not in config or "xs" not in data.files or "ys" not in data.files):
            raise ValueError("Missing extended metadata")
        if (config.get("x_min", -1), config.get("x_max", 1)) != (-1, 1):
            raise ValueError("Incorrect training domain")
        xs = np.linspace(-1, 1, EXPECTED["n_train"], dtype=np.float32)
        if "xs" in data.files:
            np.testing.assert_array_equal(data["xs"], xs)
        target_coefficients = np.zeros(n + 1)
        target_coefficients[n] = 1 / np.sqrt(np.pi * 2**n * factorial(n))
        target = (np.polynomial.hermite.hermval(xs, target_coefficients) *
                  np.exp(-xs**2)).astype(np.float32)
        if "ys" in data.files:
            np.testing.assert_allclose(data["ys"], target, rtol=1e-6, atol=1e-8)
        mse = data["mse"]
        if mse.shape != (EXPECTED["n_runs"],) or not np.isfinite(mse).all() or np.any(mse < 0):
            raise ValueError("Invalid final MSE")
        if data["epoch"].shape != (EXPECTED["n_runs"],) or not np.all((data["epoch"] > 0) & (data["epoch"] <= EXPECTED["epochs"])):
            raise ValueError("Invalid stopping epochs")
        # Check the recorded training-domain/target MSE against saved coefficients.
        sample = np.linspace(0, EXPECTED["n_runs"] - 1, 32, dtype=int)
        features = np.tanh(xs[None, :, None] * a[sample, None, :] - b[sample, None, :])
        predicted = np.einsum("bnp,bp->bn", features, c[sample])
        recomputed_mse = np.mean((predicted - target)**2, axis=1)
        np.testing.assert_allclose(recomputed_mse, mse[sample], rtol=5e-3, atol=1e-9)
        mse_check_max_abs = float(np.max(np.abs(recomputed_mse - mse[sample])))
        mean_mse = float(mse.mean())
    # Default is the original positive-a selection. Folding is an explicit audit option.
    if fold_negative_a:
        sign = np.where(a < 0, np.float32(-1), np.float32(1))
        a, b, c = a * sign, b * sign, c * sign
    a_min, a_max = a_rep - 1, a_rep + 1
    select = (a >= a_min) & (a <= a_max)
    selected_b = b[select]
    width = (float(selected_b.max())-float(selected_b.min()))/100
    centers, sums, count = compute_c_sum_vs_b(a.ravel(), b.ravel(), c.ravel(), a_min, a_max, 100)
    if binning == "fixed":
        edges = np.arange(-50, 51, dtype=float)
        centers = (edges[1:] + edges[:-1]) / 2
        sums = np.histogram(b[select], bins=edges, weights=c[select])[0]
        width = 1.0
    elif binning != "historical":
        raise ValueError(f"Unknown binning: {binning}")
    mask = np.abs(centers) <= 15
    stats = dict(mean_final_mse=mean_mse, n_selected=count, bin_width=width,
                 n_fit_bins=int(mask.sum()), n_bins=100, mse_check_max_abs=mse_check_max_abs, a_min=a_min, a_max=a_max, a_rep=a_rep, metadata_format=CORE_H0_FORMAT_ID if basic_schema else EXTENDED_FORMAT_ID, fold_negative_a=fold_negative_a,
                 b_cutoff=15, b_display_min=-40, b_display_max=40, x_min=-1, x_max=1,
                 optimizer="Adam", binning=binning, **{**EXPECTED, "device":config["device"]}, source=f"data/h{n}/p_200/beta_1/raw_results.npz")
    return centers, sums, mask, stats


def plot(output, n, centers, sums, mask, rows, *, auto_y=False):
    plt.rcParams.update({"font.size": 12, "axes.labelsize": 20, "xtick.labelsize": 15,
                         "ytick.labelsize": 15, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(7.2, 4.8), layout="constrained")
    ax.axhline(0, color="0.7", lw=0.7, zorder=0)
    ax.grid(alpha=0.18)
    ax.scatter(centers[~mask], sums[~mask], s=25, color="#cbcbcb", linewidths=0, zorder=3)
    ax.scatter(centers[mask], sums[mask], s=25, color="#27649a", linewidths=0, zorder=3)
    dense = np.linspace(-40, 40, 1000)
    for row, (color, style) in zip(rows, [("#d45b30", ":"), ("#22976c", "--"), ("#8b57b1", "-.")]):
        ax.plot(dense, model(dense, row["tau"], row["s"], row["k"]),
                color=color, ls=style, lw=2, label=rf'$\ell = {row["ell"]}$')
    ax.set(xlabel=r"$b$", ylabel=r"$C_k$", xlim=(-40, 40))
    ax.xaxis.set_major_locator(MultipleLocator(10))
    if n == 0 and not auto_y:
        ax.set_ylim(-2.8, 3.0)
        ax.yaxis.set_major_locator(MultipleLocator(1))
    else:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=7))
    ax.legend(loc="lower left" if n == 0 else "upper right", frameon=False,
              fontsize=17, handlelength=1.3, labelspacing=0.25, borderaxespad=0.3)
    fig.savefig(output / f"figure3{'a' if n == 0 else 'b'}.pdf")
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit("Run reproduce_figure3.py instead.")
