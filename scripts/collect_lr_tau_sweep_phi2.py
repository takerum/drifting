#!/usr/bin/env python3
"""Collect final losses from LR+Tau phi sweep and print summary tables."""

from pathlib import Path
import numpy as np

BASE_DIR = Path("outputs/lr_tau_sweep_phi2")

METHODS = ["entropy_phi", "entropy_nophi"]
DATASETS = ["moons", "pinwheel", "rings"]
LRS = ["1e-6", "3e-6", "1e-5", "3e-5", "1e-4", "3e-4", "1e-3", "3e-3",
       "1e-2", "3e-2", "1e-1", "3e-1", "1"]
TAUS = ["0.01", "0.03", "0.1", "0.3", "1.0"]


def get_final_loss(run_dir: Path) -> float | None:
    """Extract final loss from train.log (last loss= value)."""
    log_file = run_dir / "train.log"
    if not log_file.exists():
        return None
    last_loss = None
    for line in log_file.read_text().splitlines():
        if "loss=" in line:
            try:
                part = line.split("loss=")[1].split()[0]
                last_loss = float(part)
            except (IndexError, ValueError):
                pass
    return last_loss


def get_final_phi_loss(run_dir: Path) -> float | None:
    """Extract final phi_loss from train.log."""
    log_file = run_dir / "train.log"
    if not log_file.exists():
        return None
    last_loss = None
    for line in log_file.read_text().splitlines():
        if "phi_loss=" in line:
            try:
                part = line.split("phi_loss=")[1].split()[0]
                last_loss = float(part)
            except (IndexError, ValueError):
                pass
    return last_loss


def fmt_loss(loss):
    if loss is None:
        return "---"
    if loss > 1e6 or np.isnan(loss):
        return "DIVERGED"
    return f"{loss:.6f}"


def main():
    # Per-dataset, per-method: tau × LR grid
    for dataset in DATASETS:
        for method in METHODS:
            print(f"\n{'='*100}")
            print(f" Dataset: {dataset}  |  Method: {method}")
            print(f"{'='*100}")

            header = f"{'LR':>10s}"
            for tau in TAUS:
                header += f"  {'tau='+tau:>14s}"
            print(header)
            print("-" * len(header))

            for lr in LRS:
                row = f"{lr:>10s}"
                for tau in TAUS:
                    run_dir = BASE_DIR / method / dataset / f"tau_{tau}" / f"lr_{lr}"
                    loss = get_final_loss(run_dir)
                    row += f"  {fmt_loss(loss):>14s}"
                print(row)

    # Best (tau, LR) per method/dataset
    print(f"\n{'='*100}")
    print(f" Best (tau, LR) per method/dataset (lowest final loss)")
    print(f"{'='*100}")
    header = f"{'Method':>16s}"
    for dataset in DATASETS:
        header += f"  {'tau':>6s} {'LR':>8s} {'Loss':>12s}"
    print(header)
    print("-" * len(header))

    for method in METHODS:
        row = f"{method:>16s}"
        for dataset in DATASETS:
            best_tau, best_lr, best_loss = None, None, float("inf")
            for tau in TAUS:
                for lr in LRS:
                    run_dir = BASE_DIR / method / dataset / f"tau_{tau}" / f"lr_{lr}"
                    loss = get_final_loss(run_dir)
                    if loss is not None and not np.isnan(loss) and loss < best_loss:
                        best_loss = loss
                        best_lr = lr
                        best_tau = tau
            if best_lr is not None:
                row += f"  {best_tau:>6s} {best_lr:>8s} {best_loss:>12.6f}"
            else:
                row += f"  {'---':>6s} {'---':>8s} {'---':>12s}"
        print(row)

    # Phi loss for phi method
    print(f"\n{'='*100}")
    print(f" Phi loss at best (tau, LR) for entropy_phi")
    print(f"{'='*100}")
    method = "entropy_phi"
    for dataset in DATASETS:
        best_tau, best_lr, best_loss = None, None, float("inf")
        for tau in TAUS:
            for lr in LRS:
                run_dir = BASE_DIR / method / dataset / f"tau_{tau}" / f"lr_{lr}"
                loss = get_final_loss(run_dir)
                if loss is not None and not np.isnan(loss) and loss < best_loss:
                    best_loss = loss
                    best_lr = lr
                    best_tau = tau
        if best_lr:
            run_dir = BASE_DIR / method / dataset / f"tau_{best_tau}" / f"lr_{best_lr}"
            phi_loss = get_final_phi_loss(run_dir)
            print(f"  {dataset:>10s}: tau={best_tau}, lr={best_lr}, "
                  f"gen_loss={best_loss:.6f}, phi_loss={fmt_loss(phi_loss)}")


if __name__ == "__main__":
    main()
