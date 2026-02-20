# Add Learnable Phi Feature Map and Run LR/Tau Sweeps

## Goal
Add a learnable feature map φ (PhiNet) to the drifting model that lifts all points into a higher-dimensional feature space. All drifting field computation (distances, displacements, weights) happens in φ-space, while visualization uses raw 2D generator output. Implement multiple φ training objectives and run LR×tau hyperparameter sweeps across datasets.

## Files Modified
- `train_drifting.py` — Main training script:
  - Added `PhiNet` class (MLP with optional spherical normalization)
  - Added phi loss functions: `compute_witness`, `compute_phi_loss_dv`, `compute_phi_loss_contrastive`, `compute_phi_loss_pos_witness`, `compute_phi_loss_witness`
  - Modified training loop: phi lifts x/y_pos/y_neg into φ-space, V computed in φ-space, generator loss `||φ(x) - target_φ||²`
  - Added φ-space visualization (scatter of φ(real) vs φ(gen)) in plot panel 2
  - Added CLI args: `--use_phi`, `--phi_dim`, `--phi_hidden_dim`, `--phi_n_layers`, `--phi_lr`, `--phi_iters`, `--no_phi_norm`, `--phi_loss`
- `scripts/run_lr_tau_sweep_phi{,2,3,4,5,6,7}.sh` — Sweep scripts for various phi configs
- `scripts/collect_lr_tau_sweep_phi{,2,3}.py` — Result collection scripts
- `.gitignore` — Created to exclude outputs/, __pycache__/, *.pdf, *.pt

## Key Decisions
- **Lift everything into φ-space**: Initial implementation only used φ for distance computation with displacements in original space. Revised to pass φ(x), φ(y_pos), φ(y_neg) directly to drift_fn — drifting functions stay unmodified.
- **Spherical normalization**: Added as default for PhiNet output, controllable via `--no_phi_norm`.
- **φ LR defaults to generator LR**: Changed from separate fixed phi_lr=1e-3 to inheriting `--lr` by default.
- **Multiple phi objectives**: Started with max ||V||², then added DV, contrastive, pos_witness, and full witness (E_p[Φ] - E_q[Φ]).
- **Visualization**: φ-space panel replaces quiver plot when phi is active; centers on data mean rather than origin.
- **Scripts organized into `scripts/`** directory.

## Problems Encountered
- **Initial phi implementation wrong**: First version only used φ for distance/logit computation while keeping displacements in original 2D space. User corrected: everything should be lifted to φ-space.
- **Sweep process management**: Old sweep processes not killed before relaunching caused double GPU usage. Resolved by stopping background tasks and pkill before relaunching.
- **phi_iters=3 appeared stuck**: Was actually just 3x slower due to multiple phi updates per step; Python output buffering made logs appear empty.

## Outcome
Completed 5 full LR×tau sweeps (390 runs each), 2 stopped partway:

| Sweep | phi_dim | phi_loss | iters | norm | Status |
|-------|---------|----------|-------|------|--------|
| phi   | 4  | v_norm | 1 | yes | Done |
| phi2  | 4  | v_norm | 1 | yes | Done |
| phi3  | 32 | v_norm | 1 | yes | Done |
| phi4  | 32 | v_norm | 3 | yes | Stopped |
| phi5  | 32 | v_norm | 1 | no  | Stopped |
| phi6  | 32 | pos_witness | 1 | yes | Done |
| phi7  | 32 | witness | 1 | yes | Done |

Results saved in `outputs/lr_tau_sweep_phi{1-7}/`.

## Commit
Initial commit `efaa2ed` on branch `main` — 29 files, 7735 insertions. No hook failures.
