#!/bin/bash

set -e

echo "=== Downloading COCO dataset ==="
python src/download_coco.py

echo ""
echo "=== Training baseline DETR model ==="
python src/train.py \
    --data_root data/coco \
    --ann_train data/coco/annotations/instances_train2017.json \
    --ann_val data/coco/annotations/instances_val2017.json \
    --epochs 10 \
    --batch_size 4 \
    --lr 1e-5 \
    --device cuda

echo ""
echo "=== Generating synthetic data ==="
python src/generate_synthetic.py \
    --prompt "a photo of a car" \
    --num_images 50 \
    --output_dir data/synthetic/car

python src/generate_synthetic.py \
    --prompt "a photo of a person" \
    --num_images 50 \
    --output_dir data/synthetic/person

echo ""
echo "=== Training with synthetic data ==="
python src/train_with_synthetic.py \
    --data_root data/coco \
    --synthetic_dir data/synthetic \
    --epochs 5 \
    --batch_size 4

echo ""
echo "=== Experiments completed! ==="
echo "View results:"
echo "  tensorboard --logdir logs"

