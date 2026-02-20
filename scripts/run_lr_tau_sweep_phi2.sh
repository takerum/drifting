#!/bin/bash
# LR+Tau Sweep with phi (shared LR): 2 configs × 5 taus × 13 LRs × 3 datasets = 390 runs

set -e

export CUDA_VISIBLE_DEVICES=6
MAX_PARALLEL=6
STEPS=5000
BASE_DIR="outputs/lr_tau_sweep_phi2"

DATASETS=(moons pinwheel rings)
LRS=(1e-6 3e-6 1e-5 3e-5 1e-4 3e-4 1e-3 3e-3 1e-2 3e-2 1e-1 3e-1 1)
TAUS=(0.01 0.03 0.1 0.3 1.0)

# Compare phi vs no-phi, both using entropy + norm_dist
# phi_lr defaults to same as --lr (no --phi_lr flag)
declare -A METHOD_FLAGS
METHOD_FLAGS[entropy_phi]="--method entropy --norm_dist --use_phi --phi_dim 4"
METHOD_FLAGS[entropy_nophi]="--method entropy --norm_dist"

running=0
total=0

for method in entropy_phi entropy_nophi; do
    flags="${METHOD_FLAGS[$method]}"
    for dataset in "${DATASETS[@]}"; do
        for tau in "${TAUS[@]}"; do
            for lr in "${LRS[@]}"; do
                out_dir="${BASE_DIR}/${method}/${dataset}/tau_${tau}/lr_${lr}"

                if [ -f "${out_dir}/generator.pt" ]; then
                    echo "SKIP (already done): ${method}/${dataset}/tau_${tau}/lr_${lr}"
                    continue
                fi

                total=$((total + 1))
                echo "[$total] Launching: ${method}/${dataset}/tau_${tau}/lr_${lr}"
                mkdir -p "${out_dir}"

                python train_drifting.py \
                    ${flags} \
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
done

wait

echo ""
echo "========================================="
echo "LR+Tau phi2 sweep complete!"
echo "Total launched: ${total}"
echo "========================================="
