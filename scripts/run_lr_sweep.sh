#!/bin/bash
# LR Sweep: 4 methods × 3 datasets × 13 learning rates = 156 runs
# Runs 6 jobs in parallel on GPU 4

set -e

export CUDA_VISIBLE_DEVICES=4
MAX_PARALLEL=6
STEPS=5000
BASE_DIR="outputs/lr_sweep"

# Methods: name and flags
declare -A METHOD_FLAGS
METHOD_FLAGS[alg2_no_unit]="--method alg2 --no_unit_dir --tau 0.3"
METHOD_FLAGS[entropy_tau03]="--method entropy --no_unit_dir --tau 0.3"
METHOD_FLAGS[entropy_tau_inf]="--method entropy --no_unit_dir --tau 10000"
METHOD_FLAGS[entropy_tau0]="--method entropy --no_unit_dir --tau 0.001"

DATASETS=(moons pinwheel rings)
LRS=(1e-6 3e-6 1e-5 3e-5 1e-4 3e-4 1e-3 3e-3 1e-2 3e-2 1e-1 3e-1 1)

running=0
total=0
failed=0

for method in alg2_no_unit entropy_tau03 entropy_tau_inf entropy_tau0; do
    flags="${METHOD_FLAGS[$method]}"
    for dataset in "${DATASETS[@]}"; do
        for lr in "${LRS[@]}"; do
            out_dir="${BASE_DIR}/${method}/${dataset}/lr_${lr}"

            # Skip if already completed
            if [ -f "${out_dir}/generator.pt" ]; then
                echo "SKIP (already done): ${method}/${dataset}/lr_${lr}"
                continue
            fi

            total=$((total + 1))
            echo "[$total] Launching: ${method}/${dataset}/lr_${lr}"
            mkdir -p "${out_dir}"

            python train_drifting.py \
                ${flags} \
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

            # Wait if we've hit the parallel limit
            if [ "$running" -ge "$MAX_PARALLEL" ]; then
                wait -n 2>/dev/null || failed=$((failed + 1))
                running=$((running - 1))
            fi
        done
    done
done

# Wait for remaining jobs
wait

echo ""
echo "========================================="
echo "LR sweep complete!"
echo "Total launched: ${total}"
echo "Check ${BASE_DIR}/ for results."
echo "========================================="
