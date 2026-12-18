# DEFENSE.md — super simple answers

## The project in one breath
I read a shop review and put it in one of 4 boxes: **happy**, **bad product** (quality), **wrong thing** (fake, wrong model, missing part), **shop/delivery problem**. I compare a small brain that learns from zero (**LSTM**) with a big brain that has already read a lot of text in 104 languages (**DistilBERT multilingual**) and I teach it a little more (fine-tuning).

## Numbers to remember
- LSTM: test macro-F1 **0.435 ± 0.038** (3 seeds)
- Transformer: test macro-F1 **0.524 ± 0.032** (3 seeds)
- Transformer with only 32 tokens: **0.485** (1 seed) → worse, so I keep 128
- Test set: 116 reviews · 71 Russian · 39 Kazakh · 6 mixed · positive 46, quality 34, delivery_service 24, wrong_item 12

## The 3 questions every student gets
**1. How did you split the data, and how do you know there is no leakage?**
Training and validation come from two public datasets (KazSAnDRA, RuReviews). The test set comes from different websites (Halyk Market, Technodom). I removed every training review whose text was the same as a test review (5 short ones like "ұнады"). The test set was committed and hashed (SHA256SUMS) **before** training: see the first commit. I chose the best epoch on validation, never on test.

**2. What does the main result show?**
On real reviews the pretrained Transformer is better than the LSTM: 0.524 ± 0.032 vs 0.435 ± 0.038 macro-F1. It already "knows" Kazakh and Russian words from pretraining; the LSTM only knows the ~4,000 training reviews. But both are far from perfect because my training labels came from word rules, not people.

**3. Where does the model fail and why?**
Mostly it mixes up "the shop was bad" and "the product was bad" ("Уақытында жеткізген жоқ" → quality). Reason: my training data had very few shop-service complaints (only 68 Kazakh delivery examples). It also misses fakes ("Неоригинал.") because the clothing data has no fakes, and it calls "сапасы жақсы" a complaint because my word rule treated "сапа" as a complaint word.

## Words, like for a 5-year-old
- **Macro-F1**: give each of the 4 boxes its own score (F1), then take the average. Small boxes (wrong_item, 12 reviews) count as much as big ones. Accuracy alone would look good by just saying "positive" a lot.
- **F1** = mix of precision ("when I say box X, am I right?") and recall ("of all real box X, how many did I find?"). F1 = 2·P·R/(P+R).
- **Cross-entropy loss**: −log(probability the model gave to the right box). Sure and right → small loss. Sure and wrong → big loss.
- **Backpropagation**: go backwards from the loss and work out how much each weight was to blame (chain rule), then nudge each weight a little (gradient descent).
- **Adam / AdamW**: gradient descent that remembers recent steps (momentum) and gives each weight its own step size. AdamW also shrinks weights a little (weight decay).
- **LSTM**: reads words one by one, keeps a memory. Gates: *forget gate* (what to throw away), *input gate* (what new thing to write), *output gate* (what to show now). Mine reads both directions and takes the max over all words.
- **Attention (Transformer)**: every word looks at every other word and decides who matters ("жеткізген" + "жоқ" together mean "not delivered").
- **Tokenization**: LSTM cuts by words; unknown words become `<unk>`. DistilBERT cuts into small pieces (WordPiece), so new words like "технадомға" are still understood in parts.
- **Seed**: the starting dice roll. 3 seeds show the result is not luck. I report mean ± standard deviation.
- **Weak labels**: labels made by a computer rule, not by a person. Cheap, but noisy.

## Data questions
- Where are the raw reviews? `data/test/raw_reviews.csv` (with source URL for each).
- Who collected and labeled? Honest answer: the AI assistant copied the reviews from the web pages and suggested labels; I checked and accepted all of them unchanged. Written in the report.
- Privacy: names were never copied; one shop address replaced with `[ADDRESS]`; phone numbers in training data replaced with `[NUM]`.
- robots.txt: Halyk Market and Technodom allow product pages (they block /api, /cart, /search).
- Why 4 classes? The brief asks for 4–6; the shops' complaints fall into these 4; price-only complaints were rare, so "a bit expensive" counts as positive.

## Recompute a number live
```
python src/evaluate.py results/predictions/bert_len128_seed0.csv
```
It reads the saved predictions (columns `label` = true, `pred` = model) and prints accuracy, macro-F1, per-language scores and the confusion matrix. No model needed.

Trace one example: `python src/predict.py "Уақытында жеткізген жоқ."` → tokenizer cuts it into pieces → DistilBERT gives 4 scores → softmax → biggest = predicted box.

## Live-change predictions (say BEFORE you run)
- **Lower max length to 16**: long reviews lose their end → more mistakes on long complaints; short ones stay the same.
- **Higher learning rate (e.g. 1e-3) for BERT**: training becomes unstable, the pretrained knowledge gets destroyed → worse score.
- **Freeze all BERT layers**: only the last layer learns → faster but usually worse.
- **Add "Неоригинал" examples to training**: wrong_item recall goes up.
- **Change one word in a review** (e.g. "жақсы" → "нашар"): prediction should move from positive to quality.

## Negative result
Validation macro-F1 was about 0.82 but test only 0.524 ± 0.032. Validation has the same rule-made labels as training, so it measures "how well did you copy my rules", not "how well do you understand real reviews". Also my first LSTM run dropped all delivery_service reviews because of a label-name bug; it is in `results/experiments.csv (row lstm_len128_seed0_BUG)`.

## System design
Every night the shop runs the model on new reviews → each review goes to a team (logistics, supplier, anti-fake, happy dashboard). If the model is unsure (low probability) a person checks it. Checked reviews become new training data. Retrain monthly; only switch to the new model if macro-F1 on a fixed hand-labeled set (per language) is not worse. Watch for drift: new products, new slang.

## An alternative I did not choose
- TF-IDF + logistic regression (simpler, but no word order).
- XLM-RoBERTa (bigger, probably better, but too slow on my CPU).
- Labeling training data by hand (best, but no time) — this is my main improvement idea.
