# Step-by-step guide (do it in this order)

Every step is short. Do not skip the order: the test set must be on GitHub **before** you train.

---

## Step 0. Protect yourself (5 minutes)

1. Take a screenshot of the teacher's Teams message that allows AI use. Save it with the date.
2. The assignment PDF says coding agents like Claude Code are not allowed and that undisclosed AI
   use is misconduct. So the AI-use statement at the end of the report must say honestly what the
   AI made (code skeleton, report and slide templates) and what you did yourself. Keep it true.
3. Read every file in `src/` once, slowly, with `docs/DEFENSE.md` open. You must be able to explain
   any line. If a line is unclear, ask about it until it is clear.

## Step 1. Get the banknotes (1 day)

You need real notes of all 6 values: 200, 500, 1000, 2000, 5000, 10000 tenge.
Borrow from family and friends for one evening if needed.

**Two piles of notes for each value:**
- **Test pile:** 2 or 3 physical notes per value. Only these go into the test set.
- **Train pile:** other physical notes (as many as you can, even 2 is OK). Only these go into training.

Never photograph a test-pile note for training. This is how you avoid leakage.

**Phone settings before you shoot:**
- Turn **location OFF** for the camera.
- iPhone: Settings → Camera → Formats → **Most Compatible** (saves JPG, not HEIC).

## Step 2. Take the test photos (2–3 hours)

Goal: **at least 26 photos per value** → at least 156 photos (the minimum is 150).

For each test-pile note, take about 10–13 photos and change something every time:
- light: daylight by the window, lamp at night, dark room, flash
- background: table, hand, bed sheet, wooden floor, notebook
- angle: straight from above, tilted, rotated, close, far
- side: front and back
- a few folded or creased (value still readable)

Rules (also in the README): one note per photo, value readable by a human, no faces, no
documents, no names in the photo.

Copy the photos to your laptop in this layout (one folder per physical note):

```
raw/test/200/noteA/IMG_....jpg
raw/test/200/noteB/IMG_....jpg
raw/test/500/noteC/...
...
```

## Step 3. Make the GitHub repository (30 minutes)

1. Install **Python 3.11+** and **Git** on your laptop.
2. On github.com create a new **public** repository, e.g. `kz-banknote-classifier`.
3. Clone it, copy all files of this project into it.
4. In a terminal inside the folder:

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate      Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Step 4. Freeze the test set (15 minutes) ← THE MOST IMPORTANT STEP

```bash
python src/import_photos.py raw/test data/test
```

Now open `data/test/` and look at every photo. Delete the ones that break the labeling rules.
**This is the last time you may touch the test set.** Then:

```bash
python src/test_manifest.py --write
git add data/test data/test_manifest.csv README.md
git commit -m "Freeze test set: my own phone photos, before any training"
git push
```

Take a screenshot of this commit on GitHub (date and time). From now on: never add, delete or
edit a file in `data/test/`. Fill the commit hash into the README.

## Step 5. Training photos (1 day)

Aim for **40–80 photos per value** (more is better).

1. **Your own photos of the train-pile notes**, same layout:
   `raw/train_raw/1000/noteK/...` then `python src/import_photos.py raw/train_raw data/train_raw`
2. **Public images**: banknote pictures from the National Bank of Kazakhstan website,
   Wikimedia Commons and similar sites. Check the terms of use. Save them into
   `data/train_raw/<value>/` with names **without "_"**, like `web-nbk-01.jpg`, `wiki-05.jpg`
   (each such picture is then its own group).
3. Write every source into `data/SOURCES.md`.
4. Run:

```bash
python src/make_splits.py      # shows how many photos per class and split
python src/check_leakage.py    # "Pairs between TEST and train/val" must be 0
```

If it finds a test photo that looks like a training photo, **delete the training photo**
(never the test photo) and run both commands again.

```bash
git add data/train_raw data/SOURCES.md splits
git commit -m "Add training data and splits"
git push
```

## Step 6. Train on Google Colab (1–2 hours, mostly waiting)

1. Open https://colab.research.google.com → New notebook.
2. Runtime → Change runtime type → **T4 GPU**.
3. Run these cells one by one:

```python
!git clone https://github.com/<your-username>/<your-repo>.git
%cd <your-repo>
!pip install -q scikit-learn
!nvidia-smi
```

```python
!bash run_all.sh
```

This trains 8 models (3 + 3 + 1 + 1), tests each one **once** on the test set, and makes all
tables and plots. If something crashes, write a row in `experiments/log.csv` with
`status=failed` and what went wrong. Failed runs are part of the grade, not a shame.

4. Save the results. Weights go to Google Drive (too big for GitHub), the rest to your laptop:

```python
from google.colab import drive
drive.mount('/content/drive')
!mkdir -p /content/drive/MyDrive/banknote_weights
!cp -r runs /content/drive/MyDrive/banknote_weights/
!zip -qr results.zip results experiments splits requirements.txt runs -x "*.pt"
from google.colab import files
files.download("results.zip")
```

5. On your laptop: unzip `results.zip` into the repository folder (it replaces `results/`,
   `experiments/`, `splits/`, `requirements.txt` and adds `runs/*/history.csv` and `config.json`).
6. In Google Drive, share the `banknote_weights` folder ("anyone with the link can view")
   and put the link in the README.
7. Download `runs/` from Drive into your laptop repo too, so the demo works offline.

```bash
git add results experiments splits requirements.txt runs README.md
git commit -m "Results of all runs"
git push
```

## Step 7. Error analysis (1 hour)

`run_all.sh` made `results/errors/finetune_aug_seed0_test_errors.csv` and the same for the
scratch model, plus a `.png` grid of the wrong photos.

1. Open the CSV and the photos. For each row write one **cause**:
   `light`, `angle`, `background`, `look-alike`, `label-error`.
2. You need **at least 10 errors**. If the fine-tuned model makes fewer than 10, use the scratch
   model's errors as well (say so in the report).
3. Count them:

```bash
python src/error_analysis.py results/predictions/finetune_aug_seed0_test.csv --count
python src/error_analysis.py results/predictions/scratch_aug_seed0_test.csv --count
```

4. If you find a test photo with a wrong label (label-error): **do not fix it**. Report it.

## Step 8. Fill the report and slides (2–3 hours)

Open `report_template.docx` and `slides_template.pptx`. Replace every yellow **[FILL]** with
your real numbers from:
- `results/summary.csv` → table of mean ± std
- `results/curves/*.png` → loss curves
- `results/confusion/finetune_aug_seed0_test.png` → confusion matrix
- `results/errors/*.png` and `*_errors.csv` → error examples and counts
- `splits/split_counts.csv` → data table

Write the **negative result** from what really happened. Possible ones: the frozen model was
much worse than fine-tuning; augmentation did not help or even hurt; one seed was much worse.
If nothing went worse than expected, the frozen extractor vs fine-tuning is usually the honest
"did not work as well" result. Explain *why* in your own words. Export the report as PDF.

## Step 9. Practice the defense (2 evenings)

1. Read `docs/DEFENSE.md` twice. Say the answers out loud without reading.
2. Practice these live:
   - `python src/metrics.py results/predictions/finetune_aug_seed0_test.csv` (recompute a number)
   - open one row of that CSV, find the photo, run `python src/predict.py --weights runs/finetune_aug_seed0/best.pt <photo>`
   - run the demo with `THRESHOLD = 0.9` and guess first how many answers become "not sure"
   - show the test-set commit in GitHub history and `python src/test_manifest.py --check`
3. On the day: laptop charged, repo cloned, `.venv` installed, weights in `runs/`, demo opens in
   under one minute. Bring the phone with the original test photos (the teacher checks metadata).

## Checklist before you submit

- [ ] test set ≥ 150 own photos, committed before training, unchanged (`--check` says OK)
- [ ] repository is public, no passwords/tokens, no faces
- [ ] README: labeling rules with examples, sources, weights link, results table filled
- [ ] `experiments/log.csv` has all runs, including failed ones
- [ ] `results/predictions/` has a CSV for every number in the report
- [ ] report PDF 1–2 pages with AI-use statement; slides ≤ 5
- [ ] submitted on Teams before 23:59 of the day before the exam
