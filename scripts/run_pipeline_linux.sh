#!/usr/bin/env bash
set -e

echo "[1/6] Preparing metadata..."
python src/prepare_metadata.py --data-root data/raw/LivDet2017 --out-dir data/metadata

echo "[2/6] Checking dataset..."
python src/check_dataset.py --metadata data/metadata/metadata_all.csv --sample-images 200

echo "[3/6] Splitting train/val/test..."
python src/split_train_val.py --metadata data/metadata/metadata_all.csv --out-dir data/metadata --val-size 0.15

echo "[4/6] Training model..."
python src/train.py --model efficientnet_b0 --epochs 40 --batch-size 32 --lr 0.0001 --image-size 224 --pretrained

echo "[5/6] Evaluating model..."
python src/evaluate.py --model-path models/best_model.pth --csv data/metadata/test.csv --out-dir outputs

echo "[6/6] Visualizing errors..."
python src/visualize_errors.py --pred outputs/predictions.csv --out-dir outputs/errors --max-images 32

echo "Done. Check outputs/ and models/."
