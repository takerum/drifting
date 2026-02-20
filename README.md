# Reproducing Drifting Model Results (2D Synthetic)

## Setup

Create a conda environment with Python 3.10 and install dependencies:

```bash
conda create -n drifting python=3.10 -y
conda activate drifting
pip install torch torchvision matplotlib imageio numpy
```

That's it — the entire training script is a single file (`train_drifting.py`), no custom packages needed.

## Running Experiments

All experiments use `CUDA_VISIBLE_DEVICES` to pick a GPU, then `--gpu 0` to tell PyTorch to use device 0 (which maps to whichever physical GPU you selected). Adjust `CUDA_VISIBLE_DEVICES` for your setup.

### Baseline (entropy method with distance normalization)

```bash
DATASETS="gaussian_mixture checkerboard swiss_roll moons rings pinwheel"

for ds in $DATASETS; do
    CUDA_VISIBLE_DEVICES=4 python train_drifting.py \
        --gpu 0 \
        --method entropy --norm_dist \
        --dataset $ds \
        --steps 5000 \
        --tau 0.3 \
        --lr 1e-3 \
        --batch_size 1024 --n_pos 1024 \
        --output_dir outputs/baseline/$ds
done
```

### With learnable phi (feature map)

Phi lifts all points into a learned feature space. The drifting field is computed entirely in phi-space, while visualization uses the raw 2D generator output.

```bash
for ds in $DATASETS; do
    CUDA_VISIBLE_DEVICES=4 python train_drifting.py \
        --gpu 0 \
        --method entropy --norm_dist \
        --use_phi --phi_dim 32 --phi_loss v_norm \
        --dataset $ds \
        --steps 5000 \
        --tau 0.3 \
        --lr 1e-3 \
        --batch_size 1024 --n_pos 1024 \
        --output_dir outputs/phi_vnorm/$ds
done
```

### Phi options

| Flag | Default | Description |
|------|---------|-------------|
| `--use_phi` | off | Enable learnable phi |
| `--phi_dim` | 32 | Feature space dimension |
| `--phi_hidden_dim` | 256 | Phi MLP hidden dim |
| `--phi_n_layers` | 3 | Phi MLP layers |
| `--phi_lr` | same as `--lr` | Separate LR for phi (optional) |
| `--phi_iters` | 1 | Phi update steps per generator step |
| `--no_phi_norm` | off | Disable spherical normalization of phi output |
| `--phi_loss` | `v_norm` | Phi training objective (see below) |

### Phi loss functions

| `--phi_loss` | Description |
|--------------|-------------|
| `v_norm` | Maximize ‖V‖² — phi learns a space where the drifting field is large |
| `dv` | Donsker-Varadhan — bounded by τ·D_KL(p‖q), uses log-partition |
| `contrastive` | InfoNCE — joint softmax over data + generated candidates |
| `pos_witness` | Maximize witness Φ at data points |
| `witness` | Maximize witness gap E_p[Φ] − E_q[Φ] |

### Drifting field methods

```bash
# Algorithm 2 (double softmax, cross-weighting)
python train_drifting.py --method alg2 ...

# Entropy-regularized (single softmax, simpler)
python train_drifting.py --method entropy ...

# Sinkhorn OT coupling
python train_drifting.py --method sinkhorn --sinkhorn_iters 20 ...
```

## Outputs

Each run produces in its output directory:
- `final_result.png` — 2x2 panel: generated vs real scatter, drift field (or phi-space scatter), loss curve, density histogram
- `training_animation.gif` — animated training progression
- `loss_curve.png` — standalone loss plot
- `generator.pt` — saved model checkpoint (includes phi state_dict when `--use_phi`)

## LR/Tau Sweeps

Sweep scripts are in `scripts/`. Each sweeps over 13 LRs × 5 taus × 3 datasets (moons, pinwheel, rings), running 6 jobs in parallel:

```bash
bash scripts/run_lr_tau_sweep_phi3.sh   # phi_dim=32, v_norm
bash scripts/run_lr_tau_sweep_phi6.sh   # phi_dim=32, pos_witness
bash scripts/run_lr_tau_sweep_phi7.sh   # phi_dim=32, witness
```

Collect results:
```bash
python scripts/collect_lr_tau_sweep_phi.py
```

## Pitfalls

- **Don't run too many jobs in parallel on one GPU.** 6 concurrent processes per GPU is the tested maximum; reduce if you hit OOM.
- **tau=0.3 works well for 2D datasets.** 0.1 is too sharp (mode collapse), 0.5 too smooth.
- **Losses are stochastic.** Exact numbers vary between runs. Relative ordering and magnitude should be consistent.
