"""Generate training ensembles; original mathematical operations and defaults retained."""
import math
import argparse
import json
from pathlib import Path
import os
import time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# Experiment settings
# ============================================================

version = "fast_mps"

N_epochs = 1000
lr = 1e-3
lambda_c = 1e-2

p = 200
n_runs = 10000
n_train = 1000

# ------------------------------------------------------------
# Target scale parameter beta
#
#     y(x) = 1/sqrt(pi) * exp(-beta^2 * x^2)
#
#
# ------------------------------------------------------------

beta_list = [1.0]
p_list = [200]

# ------------------------------------------------------------
# Number of training runs processed simultaneously
#
#
# ------------------------------------------------------------

batch_runs = 64

# ------------------------------------------------------------
# Convergence settings
# ------------------------------------------------------------

convergence_start = 200
convergence_window = 50
convergence_tol = 1e-6

# Number of bins for the diagnostic 2D histogram
n_bins_ab = 60


hermite_order = 0
x_radius = 1.0
minimal_plots = False


def target_function(xs, beta, order=0):
    """Hphys_n(x)/sqrt(pi * 2**n * n!) times exp(-beta**2*x**2).

    This convention preserves the original h0; it is not L2 normalization.
    beta occurs only in the Gaussian, not in the polynomial argument.
    """
    coefficients = np.zeros(order + 1)
    coefficients[order] = 1
    polynomial = np.polynomial.hermite.hermval(xs, coefficients)
    return (polynomial / np.sqrt(np.pi * 2**order * math.factorial(order))
            * np.exp(-beta**2 * xs**2)).astype(np.float32)


def train_width(output_root, device_name):
    import torch
    from torch import nn
    import torch.optim as optim
    # ============================================================
    # Output directory grouped by width and beta
    # ============================================================

    base_dir = str(output_root / f"p_{p}")
    os.makedirs(base_dir, exist_ok=True)


    # ============================================================
    # Compute device
    # ============================================================

    if device_name == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable. Use an Apple Silicon Mac, or explicitly select --device cpu/cuda for a non-identical numerical rerun.")
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable.")
    device = torch.device(device_name)

    print("=" * 70)
    print(f"[INFO] device = {device}")
    print(f"[INFO] beta_list = {beta_list}")
    print("=" * 70)


    # ============================================================
    # Training grid (shared across beta)
    # ============================================================

    xs = np.linspace(
        -x_radius,
        x_radius,
        n_train,
        dtype=np.float32
    )

    x_train = torch.from_numpy(xs).to(device)


    # ============================================================
    # Generate fixed hidden parameters for all runs
    #
    # ============================================================

    rng_ab = np.random.RandomState(0)

    all_a_cpu_base = rng_ab.uniform(
        -50,
        50,
        size=(n_runs, p)
    ).astype(np.float32)

    all_b_cpu_base = rng_ab.uniform(
        -50,
        50,
        size=(n_runs, p)
    ).astype(np.float32)


    # ============================================================
    # Training loop over beta
    # ============================================================

    grand_start_time = time.time()

    for beta in beta_list:

        beta_dir = f"{base_dir}/beta_{beta:g}"
        os.makedirs(beta_dir, exist_ok=True)
        raw_path = Path(beta_dir) / "raw_results.npz"
        if raw_path.exists():
            raise FileExistsError(f"Existing result: {raw_path}; choose a new --data-dir")
        (Path(beta_dir) / "config.json").write_text(json.dumps({
            "hermite_order": hermite_order, "x_min": -x_radius, "x_max": x_radius,
            "target_definition": "Hphys_n(x)/sqrt(pi*2**n*n!) * exp(-beta**2*x**2)",
            "p": p, "beta": beta, "n_runs": n_runs, "n_train": n_train,
            "epochs": N_epochs, "lr": lr, "lambda_c": lambda_c,
            "batch_runs": batch_runs, "seed_ab": 0, "seed_c": "run index",
            "convergence_start": convergence_start, "convergence_window": convergence_window,
            "convergence_tol": convergence_tol, "device": str(device),
            "regularization": "lambda_c * mean(c**2)", "stopped_runs_frozen": True,
        }, indent=2) + "\n")

        print()
        print("#" * 70)
        print(f"# beta = {beta}")
        print("#" * 70)

        # --------------------------------------------------------
        # Target data
        #
        #     y(x) = 1/sqrt(pi) * exp(-beta^2 x^2)
        # --------------------------------------------------------

        ys = target_function(xs, beta, hermite_order)

        y_train = torch.from_numpy(ys).to(device)

        # --------------------------------------------------------
        # Shared hidden parameters
        # --------------------------------------------------------

        all_a_cpu = all_a_cpu_base
        all_b_cpu = all_b_cpu_base

        # --------------------------------------------------------
        # Allocate result arrays
        # --------------------------------------------------------

        final_a_all = all_a_cpu.copy()
        final_b_all = all_b_cpu.copy()

        final_c_all = np.zeros((n_runs, p), dtype=np.float32)
        final_epoch_all = np.zeros(n_runs, dtype=np.int32)
        final_mse_all = np.zeros(n_runs, dtype=np.float32)

        n_plot_runs = min(100, n_runs)
        final_y_all = np.zeros((n_plot_runs, n_train), dtype=np.float32)

        # --------------------------------------------------------
        # Begin training
        # --------------------------------------------------------

        start_time = time.time()

        print()
        print("=" * 70)
        print("Training")
        print(f"beta = {beta}")
        print(f"p = {p}")
        print(f"n_runs = {n_runs}")
        print(f"N_epochs = {N_epochs}")
        print(f"batch_runs = {batch_runs}")
        print(f"total parameter points = {n_runs * p:,}")
        print("=" * 70)

        # ==========================================================
        # batch loop
        # ==========================================================

        for batch_start in range(0, n_runs, batch_runs):

            batch_end = min(batch_start + batch_runs, n_runs)
            B = batch_end - batch_start

            # ------------------------------------------------------
            # Progress
            # ------------------------------------------------------

            elapsed = time.time() - start_time
            progress = batch_end / n_runs
            eta = (elapsed / progress - elapsed) if progress > 0 else 0

            print(
                f"[beta={beta}] [{batch_end}/{n_runs}] "
                f"{progress * 100:.1f}% "
                f"| elapsed = {elapsed / 60:.1f} min "
                f"| ETA = {eta / 60:.1f} min"
            )

            # ========================================================
            # Transfer a and b to the device
            # ========================================================

            a = torch.from_numpy(all_a_cpu[batch_start:batch_end]).to(device)
            b = torch.from_numpy(all_b_cpu[batch_start:batch_end]).to(device)

            # ========================================================
            # Initialize c using a separate seed for each run
            # ========================================================

            c_init = np.zeros((B, p), dtype=np.float32)

            for local_run in range(B):

                global_run = batch_start + local_run
                rng = np.random.default_rng(global_run)

                c_init[local_run] = rng.normal(0, 0.01, size=p)

            c = nn.Parameter(torch.from_numpy(c_init).to(device))

            # ========================================================
            # Precompute the activation matrix once per batch
            # ========================================================

            H = torch.tanh(
                x_train[None, :, None]
                * a[:, None, :]
                - b[:, None, :]
            )

            # ========================================================
            # optimizer
            # ========================================================

            optimizer = optim.Adam([c], lr=lr)

            # ========================================================
            # Convergence bookkeeping
            # ========================================================

            active = torch.ones(B, dtype=torch.bool, device=device)
            converged_epoch = torch.full(
                (B,), N_epochs, dtype=torch.int32, device=device
            )

            # ========================================================
            # epoch loop
            # ========================================================

            for epoch in range(1, N_epochs + 1):

                optimizer.zero_grad(set_to_none=True)

                y_pred = torch.einsum("bnp,bp->bn", H, c)

                mse_each = torch.mean((y_pred - y_train[None, :]) ** 2, dim=1)

                reg_each = lambda_c * torch.mean(c ** 2, dim=1)

                loss_each = mse_each + reg_each

                # Sum the per-run losses so each run retains its own gradient scale.
                loss = torch.sum(loss_each * active.float())

                loss.backward()

                if c.grad is not None:
                    c.grad.mul_(active[:, None].float())

                frozen_c = c.detach().clone()
                optimizer.step()
                with torch.no_grad():
                    c[~active] = frozen_c[~active]

                # ----------------------------------------------------
                # Check convergence every 50 epochs
                # ----------------------------------------------------

                if epoch >= convergence_start and epoch % convergence_window == 0:

                    loss_cpu = loss_each.detach().cpu().numpy()

                    if epoch >= (convergence_start + convergence_window):

                        loss_change = np.abs(loss_cpu - previous_loss_cpu)

                        newly_converged = (
                            active.cpu().numpy()
                            & (loss_change < convergence_tol)
                        )

                        if np.any(newly_converged):

                            newly_converged_tensor = torch.from_numpy(
                                newly_converged
                            ).to(device)

                            converged_epoch[newly_converged_tensor] = epoch
                            active[newly_converged_tensor] = False

                    previous_loss_cpu = loss_cpu.copy()

                if not torch.any(active):
                    break

            # ========================================================
            # Finish batch
            # ========================================================

            final_epoch_batch = converged_epoch.detach().cpu().numpy()
            c_cpu = c.detach().cpu().numpy().astype(np.float32)

            final_c_all[batch_start:batch_end] = c_cpu
            final_epoch_all[batch_start:batch_end] = final_epoch_batch

            with torch.no_grad():

                y_final = torch.einsum("bnp,bp->bn", H, c)

                mse_final = torch.mean(
                    (y_final - y_train[None, :]) ** 2, dim=1
                )

            mse_cpu = mse_final.detach().cpu().numpy().astype(np.float32)
            final_mse_all[batch_start:batch_end] = mse_cpu

            plot_start = batch_start
            plot_end = min(batch_end, n_plot_runs)

            if plot_start < n_plot_runs:

                n_save = plot_end - plot_start
                y_save = y_final.detach().cpu().numpy()
                final_y_all[plot_start:plot_end] = y_save[:n_save]

            del H, a, b, c, y_pred, y_final

            if device.type == "mps":
                torch.mps.empty_cache()

        # ==========================================================
        # Finish training for this beta
        # ==========================================================

        elapsed_total = time.time() - start_time

        print()
        print("=" * 70)
        print(f"Training completed. (beta = {beta})")
        print("=" * 70)
        print(f"[INFO] total time = {elapsed_total / 60:.2f} min")
        print(f"[INFO] final_c_all shape = {final_c_all.shape}")
        print(f"[INFO] mean final epoch = {np.mean(final_epoch_all):.2f}")
        print(f"[INFO] mean final MSE = {np.mean(final_mse_all):.6e}")

        # ==========================================================
        # Save raw data
        #
        # ==========================================================

        np.savez(
            f"{beta_dir}/raw_results.npz",
            a=final_a_all,
            b=final_b_all,
            c=final_c_all,
            epoch=final_epoch_all,
            mse=final_mse_all,
            beta=np.array(beta, dtype=np.float64),
            hermite_order=np.array(hermite_order),
            xs=xs, ys=ys, predictions=final_y_all,
            p=np.array(p),
            n_runs=np.array(n_runs),
        )

        print(f"[INFO] raw results saved to {beta_dir}/raw_results.npz")

        # ==========================================================
        # Diagnostic plots for each beta
        # ==========================================================

        all_a = final_a_all.reshape(-1)
        all_b = final_b_all.reshape(-1)
        all_c = final_c_all.reshape(-1)

        # Weighted (a,b) distribution

        if not minimal_plots:
            fig, ax = plt.subplots(figsize=(6, 5))

            h = ax.hist2d(
                all_a, all_b, bins=n_bins_ab, weights=all_c,
                cmap="coolwarm", rasterized=True
            )

            cbar = fig.colorbar(h[3], ax=ax)
            cbar.set_label("c", fontsize=20)
            cbar.ax.tick_params(labelsize=14)

            ax.set_xlabel("a", fontsize=20)
            ax.set_ylabel("b", fontsize=20)
            ax.set_title(f"Weighted distribution (beta={beta})")

            plt.tight_layout()
            plt.savefig(f"{beta_dir}/ab_weighted_final.pdf", dpi=200)
            plt.close()

        # Function approximation for the first n_plot_runs

        fig, ax = plt.subplots(figsize=(6, 4.5))

        ax.plot(xs, ys, linestyle="dashed", color="black", linewidth=2,
                label="target", zorder=5)

        for y_pred_run in final_y_all:
            ax.plot(xs, y_pred_run, color="tab:blue", alpha=max(0.03, 1 / np.sqrt(n_plot_runs)))

        ax.plot([], [], color="tab:blue", alpha=0.5,
                label=f"final predictions (first {n_plot_runs} runs)")

        ax.set_title(f"h{hermite_order}: x in [-{x_radius:g}, {x_radius:g}] (beta={beta}, p={p})")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.legend()

        plt.tight_layout()
        plt.savefig(f"{beta_dir}/function_overlay_final.pdf", dpi=200)
        plt.savefig(f"{beta_dir}/function_overlay_final.png", dpi=150)
        plt.close()

        if minimal_plots:
            continue

        # Convergence epoch distribution

        plt.figure(figsize=(6, 4))
        plt.hist(final_epoch_all, bins=np.arange(0, N_epochs + 51, 50),
                 edgecolor="black")
        plt.xlabel("final / converged epoch")
        plt.ylabel("number of runs")
        plt.title(f"Distribution of convergence epochs (beta={beta})")
        plt.tight_layout()
        plt.savefig(f"{beta_dir}/convergence_epoch_distribution.pdf", dpi=200)
        plt.close()

        # Final MSE distribution

        plt.figure(figsize=(6, 4))
        plt.hist(final_mse_all, bins=50)
        plt.yscale("log")
        plt.xlabel("final MSE")
        plt.ylabel("number of runs")
        plt.title(f"Distribution of final MSE (beta={beta})")
        plt.tight_layout()
        plt.savefig(f"{beta_dir}/final_mse_distribution.pdf", dpi=200)
        plt.close()


    # ============================================================
    # Finish all beta values
    # ============================================================

    grand_elapsed = time.time() - grand_start_time

    print()
    print("=" * 70)
    print("All betas completed successfully!")
    print("=" * 70)
    print(f"[INFO] total time (all beta) = {grand_elapsed / 60:.2f} min")
    print(f"[INFO] beta_list = {beta_list}")
    print(f"[INFO] number of runs per beta = {n_runs}")
    print(f"[INFO] width p = {p}")
    print()
    print("[INFO] Saved results:")
    for beta in beta_list:
        print(f"       {base_dir}/beta_{beta:g}/raw_results.npz")
    print()
    print("[INFO] Run reproduce_figure3.py to generate Figure 3.")

def main():
    global hermite_order, minimal_plots, p, n_runs, n_train, N_epochs
    parser = argparse.ArgumentParser(description="Generate Figure 3 training data (original MPS protocol by default).")
    parser.add_argument("--data-dir", type=Path, required=True,
                        help="Destination DATA directory (e.g. ../hpsnn-data/data or ./experimental_data).")
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Tiny training run to check execution; NOT comparable to the paper.")
    parser.add_argument("--hermite-order", type=int, choices=[0, 1],
                        help="Generate only the selected target (default: both)")
    args = parser.parse_args()
    orders = (0, 1) if args.hermite_order is None else (args.hermite_order,)
    root = args.data_dir.resolve()
    if args.smoke_test:
        root = root / "smoke_test"
        p, n_runs, n_train, N_epochs = 32, 16, 64, 10
        print("SMOKE TEST: reduced training; do not publish as original paper data.")
    minimal_plots = True
    for hermite_order in orders:
        destination = root / f"h{hermite_order}"
        raw_path = destination / f"p_{p}" / "beta_1" / "raw_results.npz"
        if raw_path.exists():
            print(f"[INFO] Existing data: {raw_path}")
            continue
        train_width(destination, args.device)


if __name__ == "__main__":
    main()
