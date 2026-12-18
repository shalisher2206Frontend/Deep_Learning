#!/bin/bash
# Every result in the report comes from these commands (CPU is fine, about 2 hours).
set -e
export HF_HUB_DISABLE_XET=1
# 0) training data (needs the two public datasets cloned next to this repo, see README)
python data/build_train.py ../kazsandra ../rureviews data data/test/raw_reviews.csv
# 1) test set = raw reviews + YOUR confirmed labels
python data/test/make_test_set.py
# 2) main comparison, 3 seeds each
for s in 0 1 2; do python src/train_lstm.py --seed $s; done
for s in 0 1 2; do python src/train_transformer.py --seed $s; done
# 3) the tested choice: shorter max length (1 seed)
python src/train_transformer.py --seed 0 --max_len 32
# 4) recompute all numbers + plots from saved predictions
python src/evaluate.py --summary
