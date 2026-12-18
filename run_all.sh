#!/usr/bin/env bash
# Runs every experiment of the project, in order. About 30-60 min on a free Colab T4 GPU.
# Run it from the repository folder:   bash run_all.sh
set -e

# 0. The test set must be frozen (manifest committed) and unchanged.
python src/test_manifest.py --check

# 1. Splits and leakage check
python src/make_splits.py
python src/check_leakage.py

# 2. Main comparison: 3 seeds each, with augmentation
for seed in 0 1 2; do
  python src/train.py --model scratch  --seed $seed
  python src/train.py --model finetune --seed $seed
done

# 3. Frozen feature extractor (1 seed)
python src/train.py --model frozen --seed 0

# 4. Regularization test: augmentation OFF (1 seed), compare with scratch_aug_seed0
python src/train.py --model scratch --seed 0 --no-augment

# 5. Final check on the test set, ONCE, for every run
for run in scratch_aug_seed0 scratch_aug_seed1 scratch_aug_seed2 \
           finetune_aug_seed0 finetune_aug_seed1 finetune_aug_seed2 \
           frozen_aug_seed0 scratch_noaug_seed0; do
  python src/evaluate.py --run $run
done

# 6. Tables, curves, errors, versions
python src/summarize.py
python src/plot_curves.py
python src/error_analysis.py results/predictions/finetune_aug_seed0_test.csv
python src/error_analysis.py results/predictions/scratch_aug_seed0_test.csv
python src/save_env.py
echo "ALL DONE. Now fill in results/errors/*_errors.csv (cause column)."
