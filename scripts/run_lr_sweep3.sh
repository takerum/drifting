#!/bin/bash
# LR Sweep: entropy with --no_unit_dir (now actually respected in entropy method)

set -e

export CUDA_VISIBLE_DEVICES=4
MAX_PARALLEL=6
STEPS=5000
BASE_DIR="outputs/lr_sweep"

DATASETS=(moons pinwheel rings)
LRS=(1e-6 3e-6 1e-5 3e-5 1e-4 3e-4 1e-3 3e-3 1e-2 3e-2 1e-1 3e-1 1)

running=0
total=0
method="entropy_no_unit"
flags="--method entropy --no_unit_dir --tau 0.3"

for dataset in "${DATASETS[@]}"; do
    for lr in "${LRS[@]}"; do
        out_dir="${BASE_DIR}/${method}/${dataset}/lr_${lr}"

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

        if [ "$running" -ge "$MAX_PARALLEL" ]; then
            wait -n 2>/dev/null || true
            running=$((running - 1))
        fi
    done
done

wait

echo ""
echo "========================================="
echo "LR sweep part 3 complete!"
echo "Total launched: ${total}"
echo "========================================="
