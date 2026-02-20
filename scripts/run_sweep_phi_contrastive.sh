#!/bin/bash
# Sweep: phi_loss=contrastive (Direction 5) — GPU 8
# 3 datasets × 5 taus × 6 LRs = 90 runs

set -e

export CUDA_VISIBLE_DEVICES=8
MAX_PARALLEL=6
STEPS=5000
BASE_DIR="outputs/lr_tau_sweep_phi_loss/contrastive"

DATASETS=(moons pinwheel rings)
LRS=(1e-4 3e-4 1e-3 3e-3 1e-2 3e-2)
TAUS=(0.01 0.03 0.1 0.3 1.0)

running=0
total=0

for dataset in "${DATASETS[@]}"; do
    for tau in "${TAUS[@]}"; do
        for lr in "${LRS[@]}"; do
            out_dir="${BASE_DIR}/${dataset}/tau_${tau}/lr_${lr}"

            if [ -f "${out_dir}/generator.pt" ]; then
                echo "SKIP (already done): contrastive/${dataset}/tau_${tau}/lr_${lr}"
                continue
            fi

            total=$((total + 1))
            echo "[$total] Launching: contrastive/${dataset}/tau_${tau}/lr_${lr}"
            mkdir -p "${out_dir}"

            python train_drifting.py \
                --method entropy --norm_dist --use_phi --phi_dim 32 \
                --no_phi_norm --phi_loss contrastive \
                --tau "${tau}" \
                --dataset "${dataset}" \
                --lr "${lr}" \
                --steps ${STEPS} \
                --gpu 0 \
                --batch_size 1024 \
                --n_pos 1024 \
                --n_vis_frames 10 \
                --output_dir "${out_dir}" \
                > "${out_dir}/train.log" 2>&1 &

            running=$((running + 1))

            if [ "$running" -ge "$MAX_PARALLEL" ]; then
                wait -n 2>/dev/null || true
                running=$((running - 1))
            fi
        done
    done
done

wait

echo ""
echo "========================================="
echo "Sweep complete: phi_loss=contrastive"
echo "Total launched: ${total}"
echo "========================================="
