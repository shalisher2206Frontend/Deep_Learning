# Kazakh banknote classifier: does transfer learning work on real phone photos?

CSCI1409 Final Project, Option A. Author: [FILL: your name]

**Question.** How much better is a pretrained CNN (ResNet18, fine-tuned) than a small CNN
trained from scratch, when both are tested on real photos I took myself with my phone?

**Task.** Look at a photo of one Kazakhstani banknote and say which one it is.
6 classes: `200`, `500`, `1000`, `2000`, `5000`, `10000` tenge.

**Main metric.** Macro-F1 on my own test set (all 6 classes count equally).

## Results (test set, filled after the final run)

| Experiment | Seeds | Macro-F1 (mean ± std) | Accuracy (mean ± std) |
|---|---|---|---|
| Small CNN from scratch, with augmentation (baseline) | 3 | [FILL] ± [FILL] | [FILL] ± [FILL] |
| ResNet18 fine-tuned, with augmentation (main model) | 3 | [FILL] ± [FILL] | [FILL] ± [FILL] |
| ResNet18 frozen feature extractor | 1 | [FILL] | [FILL] |
| Small CNN from scratch, **no** augmentation | 1 | [FILL] | [FILL] |

All numbers come from `results/summary.csv`, which is computed from the saved predictions
in `results/predictions/`. Recompute any of them without the model:

```bash
python src/metrics.py results/predictions/finetune_aug_seed0_test.csv
```

Trained weights: [FILL: Google Drive link to the runs/ folder with best.pt files]

## Data

| Split | Where it comes from | Photos |
|---|---|---|
| train + val | public images (see `data/SOURCES.md`) and my own photos of **other** banknotes | [FILL] |
| test | **only** my own phone photos, taken [FILL: dates], labeled by me | [FILL] (≥150) |

Per-class counts: `splits/split_counts.csv`.

- The test set was committed and pushed **before any training** (commit [FILL: hash]) and
  never changed. `data/test_manifest.csv` holds the SHA-256 of every test photo;
  `python src/test_manifest.py --check` proves they are unchanged.
- **No leakage.** Each physical banknote is one *group* (file name prefix, e.g. `noteA_03.jpg`).
  A group is never split between train and val. The banknotes in the test set are different
  physical banknotes from the ones in training. `python src/check_leakage.py` searches for
  near-duplicate photos across splits (result: [FILL] pairs between test and train/val).
- **Privacy.** No faces, names or documents in the photos. GPS location is removed from the
  photo metadata by `src/import_photos.py`.

### Labeling rules

1. The label is the **denomination printed on the note**, whatever the series (old 2006 design
   or new design) and whatever the side (front or back).
2. Exactly one banknote must be clearly the main object. Its whole value must be readable by a
   person looking at the photo.
3. Unclear cases:
   - two or more different notes in one photo → **not used** (deleted);
   - the note is less than about half visible → **not used**;
   - too blurry for me to read the value → **not used**;
   - folded or creased, but the value is readable → **kept**, label = its value;
   - a coin, a foreign note or a fake/souvenir note → **not used**.
4. Examples: `data/test/1000/[FILL]_01.jpg` (front, normal light), `data/test/5000/[FILL]_04.jpg`
   (back side, still labeled 5000), `data/test/2000/[FILL]_07.jpg` (folded, value readable, kept).

## Models

| Name | What it is | Trainable parameters |
|---|---|---|
| `scratch` | 4 × (conv 3×3 → batch norm → ReLU → max pool), global average pool, dropout 0.3, linear | about 0.39 M |
| `finetune` | ResNet18 pretrained on ImageNet, new last layer, all layers trained | about 11.2 M |
| `frozen` | ResNet18 pretrained on ImageNet, only the new last layer trained | 3 078 |

Loss: cross-entropy. Optimizer: Adam (weight decay 1e-4), batch 32, input 224×224.
Learning rate / epochs: scratch 1e-3 / 40, finetune 1e-4 / 15, frozen 1e-3 / 15.
The best epoch is picked by **validation** macro-F1; the test set is used once, at the end.
Augmentation (train only): resize to 256, random rotation ±15°, random crop 224, colour jitter.
No horizontal flip, because a mirrored banknote never appears in real life.

## How to reproduce

```bash
pip install -r requirements.txt
python src/test_manifest.py --check   # test set unchanged
bash run_all.sh                       # every experiment, in order
```

Exact command of every run: column `command` in `experiments/log.csv` and `runs/<run>/config.json`.
Hardware and versions: `results/environment.txt` ([FILL: e.g. Google Colab, Tesla T4, torch x.y]).

| Result | Command |
|---|---|
| baseline, seed s | `python src/train.py --model scratch --seed s` then `python src/evaluate.py --run scratch_aug_seed{s}` |
| main model, seed s | `python src/train.py --model finetune --seed s` then `python src/evaluate.py --run finetune_aug_seed{s}` |
| frozen | `python src/train.py --model frozen --seed 0` then `python src/evaluate.py --run frozen_aug_seed0` |
| no augmentation | `python src/train.py --model scratch --seed 0 --no-augment` then `python src/evaluate.py --run scratch_noaug_seed0` |

## Demo

Open `demo.ipynb`, set `IMAGE` to any new photo, run the one cell. Or:

```bash
python src/predict.py --weights runs/finetune_aug_seed0/best.pt --threshold 0.8 photo.jpg
```

## Repository map

```
data/test/<class>/        my own phone test photos (frozen before training)
data/train_raw/<class>/   training + validation photos
data/test_manifest.csv    SHA-256 of every test photo
data/SOURCES.md           where every training photo comes from
splits/                   train.csv, val.csv, test.csv, split_counts.csv
src/                      all code (start with common.py)
experiments/log.csv       every run, including failed ones
results/                  predictions, metrics, confusion matrices, curves, errors
demo.ipynb                one-cell demo
run_all.sh                runs everything
```

## AI use

I used Claude (Anthropic) to [FILL: see the AI-use statement in the report]. I collected and
labeled all photos, ran all experiments and checked every line of code myself.
