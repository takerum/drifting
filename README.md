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

### With unit-direction normalization (default)

This normalizes the displacement vectors in V to unit length before weighting. The kernel still uses the raw distance for softmax weights, but the drift direction has constant magnitude regardless of how far apart points are.

```bash
DATASETS="gaussian_mixture checkerboard swiss_roll moons rings pinwheel"

for ds in $DATASETS; do
    CUDA_VISIBLE_DEVICES=4 python train_drifting.py \
        --gpu 0 \
        --dataset $ds \
        --steps 5000 \
        --tau 0.3 \
        --lr 0.01 \
        --output_dir outputs/unit_dir_5k/$ds
done
```

### Without unit-direction normalization

This is the original formulation from the paper — V uses raw displacement vectors `(y - x)`, so nearby matches produce smaller drift than far ones.

```bash
for ds in $DATASETS; do
    CUDA_VISIBLE_DEVICES=4 python train_drifting.py \
        --gpu 0 \
        --dataset $ds \
        --steps 5000 \
        --tau 0.3 \
        --lr 0.01 \
        --no_unit_dir \
        --output_dir outputs/no_norm_5k/$ds
done
```

### Expected results (5000 steps, lr=0.01, tau=0.3)

**With unit-direction:**

| Dataset           | Final Loss | mean\|V\| |
|-------------------|-----------|-----------|
| gaussian_mixture  | ~0.009    | ~0.11     |
| moons             | ~0.014    | ~0.15     |
| swiss_roll        | ~0.015    | ~0.15     |
| checkerboard      | ~0.019    | ~0.17     |
| pinwheel          | ~0.022    | ~0.18     |
| rings             | ~0.028    | ~0.20     |

**Without unit-direction (`--no_unit_dir`):**

| Dataset           | Final Loss | mean\|V\| |
|-------------------|-----------|-----------|
| gaussian_mixture  | ~0.0004   | ~0.02     |
| moons             | ~0.001    | ~0.04     |
| checkerboard      | ~0.001    | ~0.05     |
| pinwheel          | ~0.003    | ~0.07     |
| rings             | ~0.003    | ~0.06     |
| swiss_roll        | ~0.004    | ~0.08     |

Without unit-direction normalization achieves 5-50x lower loss. The unit-direction variant hits a floor because V never shrinks as samples approach their targets.

## Outputs

Each run produces in its output directory:
- `final_result.png` — 2x2 panel: generated vs real scatter, drift field quiver, loss curve, distance histogram
- `training_animation.gif` — animated training progression
- `loss_curve.png` — standalone loss plot
- `generator.pt` — saved model checkpoint

## Other options worth knowing

```bash
# EMA target network (experimental, helps for modal distributions)
python train_drifting.py --use_ema --ema_decay 0.9 ...

# Available datasets
python train_drifting.py --dataset {checkerboard,swiss_roll,moons,rings,gaussian_mixture,pinwheel}
```

## Pitfalls

- **Don't run too many jobs in parallel on one GPU.** Running 6 training processes simultaneously on a single GPU can cause CUDA OOM. Stick to 2-3 at a time, or run sequentially with the loop above.
- **tau=0.3 is tuned for these 2D datasets.** The paper doesn't specify tau for toy experiments. We found 0.1 is too sharp (mode collapse), 0.5 is too smooth. 0.3 works well across all 6 datasets.
- **lr=0.01 with cosine schedule.** The default lr in the script is 0.001, but 0.01 converges faster for these toy datasets. The cosine annealing schedule decays it to 0 by the final step.
- **Losses are stochastic.** Exact numbers will vary between runs due to random data generation and initialization. The relative ordering and order of magnitude should be consistent.
