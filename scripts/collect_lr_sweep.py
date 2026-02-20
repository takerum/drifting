#!/usr/bin/env python3
"""Collect final losses from LR sweep runs and print summary tables."""

import sys
from pathlib import Path
import torch
import numpy as np

BASE_DIR = Path("outputs/lr_sweep")

METHODS = ["alg2_no_unit", "entropy_tau03", "entropy_tau_inf", "entropy_tau0"]
DATASETS = ["moons", "pinwheel", "rings"]
LRS = ["1e-6", "3e-6", "1e-5", "3e-5", "1e-4", "3e-4", "1e-3", "3e-3",
       "1e-2", "3e-2", "1e-1", "3e-1", "1"]


def get_final_loss(run_dir: Path) -> float | None:
    """Extract final loss from train.log (last loss= value)."""
    log_file = run_dir / "train.log"
    if not log_file.exists():
        return None
    last_loss = None
    for line in log_file.read_text().splitlines():
        if "loss=" in line:
            try:
                # Format: [Step ...] loss=0.001234  mean|V|=...
                part = line.split("loss=")[1].split()[0]
                last_loss = float(part)
            except (IndexError, ValueError):
                pass
    return last_loss


def main():
    for dataset in DATASETS:
        print(f"\n{'='*80}")
        print(f" Dataset: {dataset}")
        print(f"{'='*80}")

        # Header
        header = f"{'LR':>10s}"
        for method in METHODS:
            header += f"  {method:>16s}"
        print(header)
        print("-" * len(header))

        for lr in LRS:
            row = f"{lr:>10s}"
            for method in METHODS:
                run_dir = BASE_DIR / method / dataset / f"lr_{lr}"
                loss = get_final_loss(run_dir)
                if loss is None:
                    row += f"  {'---':>16s}"
                elif loss > 1e6 or np.isnan(loss):
                    row += f"  {'DIVERGED':>16s}"
                else:
                    row += f"  {loss:>16.6f}"
            print(row)

    # Also print best LR per method/dataset
    print(f"\n{'='*80}")
    print(f" Best LR per method/dataset (lowest final loss)")
    print(f"{'='*80}")
    header = f"{'Method':>16s}"
    for dataset in DATASETS:
        header += f"  {'LR':>10s} {'Loss':>12s}"
    print(header)
    print("-" * len(header))

    for method in METHODS:
        row = f"{method:>16s}"
        for dataset in DATASETS:
            best_lr, best_loss = None, float("inf")
            for lr in LRS:
                run_dir = BASE_DIR / method / dataset / f"lr_{lr}"
                loss = get_final_loss(run_dir)
                if loss is not None and not np.isnan(loss) and loss < best_loss:
                    best_loss = loss
                    best_lr = lr
            if best_lr is not None:
                row += f"  {best_lr:>10s} {best_loss:>12.6f}"
            else:
                row += f"  {'---':>10s} {'---':>12s}"
        print(row)


if __name__ == "__main__":
    main()
