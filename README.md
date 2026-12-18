# Kazakh / Russian review classifier (CSCI1409 final, Option C)

**Question:** does a fine-tuned pretrained Transformer sort real product reviews better than an LSTM trained from zero?

Input: one review (Kazakh, Russian or mixed). Output: one of 4 categories.

## The 4 categories (written before labeling)

| label | meaning | example |
|---|---|---|
| `positive` | the writer is happy overall; a tiny remark is OK | "Өте жақсы, ұнады!" |
| `quality` | the product itself is bad: broken, stopped working, weak, noisy, poor material, "did not like it" | "Сгорел мотор через 2 года" |
| `wrong_item` | the buyer did not get what was promised: fake / not original, wrong model, wrong size or colour, missing parts, not like the photo | "Оригинал емес." |
| `delivery_service` | the problem is the shop, not the product: late, damaged box, no packing, rude courier, no receipt, refused return, bonuses, cancelling | "Уақытында жеткізген жоқ." |

**Unclear cases (rules):**
1. Label the **words**, not the stars. ("Барлығы жақсы, қызыма ұнады" with 1 star is `positive`.)
2. Two problems → the one the writer complains about most.
3. Happy writer with a small remark ("шумит, но стоит своих денег") → `positive`.
4. Only "a bit expensive" → `positive` (price is not one of our categories).
5. Missing part (no cable, no key) → `wrong_item`. Dirty or scratched **box** → `delivery_service`. Scratched **product** → `quality`.

Language tag: `kk` Kazakh (also in Latin letters), `ru` Russian, `mixed` = whole Russian words or phrases inside Kazakh (or the reverse). Loan words with Kazakh endings ("пылесосқа") still count as `kk`.

## Data

### Training + validation (public datasets, weak labels)
* **KazSAnDRA** (Kazakh reviews, CC BY 4.0) – https://github.com/IS2AI/KazSAnDRA – only the `market` (online shop) domain.
* **RuReviews** (Russian clothing reviews, Apache-2.0) – https://github.com/sismetanin/rureviews

These datasets only have stars, not our categories. `data/build_train.py` gives categories with simple **word rules** (weak labels): 5 stars → `positive`; 1–3 stars → the problem whose key words appear most (`quality`, `wrong_item`, `delivery_service`); 1–2 stars with no key word → `quality`; anything else is dropped. Duplicates are removed, phone numbers are hidden, and any training text identical to a test review is removed (leakage guard). Then a random 85 % / 15 % train / validation split. These labels are noisy: word rules make mistakes that a person would not. All choices (best epoch, settings) are made on validation only.

```
git clone https://github.com/IS2AI/KazSAnDRA ../kazsandra
git clone https://github.com/sismetanin/rureviews ../rureviews
python data/build_train.py ../kazsandra ../rureviews data data/test/raw_reviews.csv
```

### Test set (own, real, hand-checked) – `data/test/`
* `raw_reviews.csv` – 116 real reviews copied from public product pages of **halykmarket.kz** and **technodom.kz** (robots.txt allows these pages), with the source URL of every review. Collected 18 Dec 2026. No names were copied; one shop address was replaced by `[ADDRESS]`. These sites are **not** our training sources.
* `labels_to_check.xlsx/.csv` – suggested label + language, and the **final** label + language confirmed by hand.
* `make_test_set.py` → `test_set.csv` (what the models are scored on; the site's field names "Достоинства/Недостатки/Комментарий" are removed from the model input).
* The test set was committed **before** any training run. It must never change after that.

## Models
* **Baseline – LSTM from zero** (`src/train_lstm.py`): words → embedding (128) → bidirectional LSTM (128 per direction) → max over words → dropout 0.3 → linear → 4 scores. Adam, lr 1e-3, 10 epochs, batch 64, max 128 words.
* **Transformer** (`src/train_transformer.py`): `distilbert-base-multilingual-cased` (pretrained on 104 languages incl. Kazakh and Russian) + a classification head, all layers fine-tuned. AdamW, lr 3e-5, 3 epochs, batch 16, max 128 tokens.
* Loss for both: cross-entropy. The epoch with the best validation macro-F1 is kept.
* **Tested choice:** maximum sequence length 128 vs 32 tokens (Transformer, seed 0).

## Run everything
```
pip install -r requirements.txt
./run_all.sh          # ~2 h on a 4-core CPU, no GPU needed
python src/evaluate.py results/predictions/bert_len128_seed0.csv   # recompute one number
python src/predict.py "Тауар уақытында келмеді"                     # try a new review
```
Results: `results/experiments.csv` (every run), `results/summary.csv` (mean ± std), `results/predictions/*.csv` (saved test predictions), `results/figures/` (loss curves, confusion matrices). Demo: `demo.ipynb` (one cell).

Seeds 0, 1, 2. Hardware: 4-core CPU, 16 GB RAM, no GPU. Python 3.13, versions pinned in `requirements.txt`.

## Results (filled after training, CPU, seeds 0/1/2)
| run | test macro-F1 |
|---|---|
| LSTM from zero (3 seeds) | 0.435 ± 0.038 |
| Transformer fine-tuned (3 seeds) | 0.524 ± 0.032 |
| Transformer, max length 32 (seed 0) | 0.485 |

Trained weights: LSTM weights are in `weights/`. Transformer weights (seed 0, ~520 MB): **<add your Google Drive / Hugging Face link here>** — unzip into `models/bert_len128_seed0/` to use `src/predict.py` and `demo.ipynb`.
