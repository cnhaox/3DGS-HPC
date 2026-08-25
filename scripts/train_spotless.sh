#!/bin/bash
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=4

SCENE_DIR="/path/to/spotless_dataset"
SCENE_LIST="statue android yoda crab2 mountain fountain corner patio spot patio_high"

RESULT_DIR="outputs/spotless"
MODEL_TYPE="dinov2_vits14_reg" # "vgg16", "resnet18"

for SCENE in $SCENE_LIST; do
    if [ "$SCENE" = "patio" ]; then
        DOWN_FACTOR=4
    else
        DOWN_FACTOR=8
    fi

    echo "Running $RESULT_DIR/$MODEL_TYPE/$SCENE"
    COMMON_ARGS="\
        --scene_type colmap \
        --scene_path ${SCENE_DIR}/${SCENE} \
        --output_path ${RESULT_DIR}/${MODEL_TYPE}/${SCENE} \
        --downscale_factor ${DOWN_FACTOR} \
        --train_split_key clutter \
        --test_split_key extra \
        --model_num 1 \
        --max_step 30000 \
        --refine_stop_step 15000 \
        --reset_start_step 3000 \
        --reset_every 3000 \
        --train_mask all \
        --train_mask_update_intervals 100 \
        --train_mask_update_milestones 30000 \
        --train_mask_after_reset 200 \
        --train_mask_errors \
            color l1 gmm -1 True \
            ${MODEL_TYPE} cosine quantile -1 True \
        --train_mask_patch patch 16 \
        --train_mask_refine patch 1 \
        --train_mask_enlarge_size 0 \
        --train_mask_warmup 500 \
    "

    python train.py ${COMMON_ARGS}
    python train.py ${COMMON_ARGS} --no_preload_data --test_steps -1 --test_data_split test
done
