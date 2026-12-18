# Defense notes: every part, explained very simply

Each part has **"Simple"** (how you would explain it to a child) and **"Say it like this"**
(what you say to the teacher). Learn the second one. Replace [X] with your real numbers.

---

## The whole project in 4 sentences

I taught a computer to look at a phone photo of a Kazakh banknote and say which one it is
(200, 500, 1000, 2000, 5000 or 10000 tenge). I compared two solutions: a small network that
learned from zero, and ResNet18, which had already learned to see from 1.2 million ImageNet
photos and was then fine-tuned on my banknotes. I tested both on [X] photos that I took myself
and froze on GitHub before training. The fine-tuned ResNet18 reached macro-F1 [X] ± [X], the
small CNN [X] ± [X], over 3 seeds.

---

## 1. Data

**Simple.** I have a box of training pictures for studying and a separate, locked box of
exam pictures. The model never sees the exam pictures while it studies.

**Say it like this.**
- Train/val: public images plus my own photos of *other* physical banknotes. Test: [X] of my
  own phone photos of 2–3 *different* physical notes per class.
- Each physical note is a group (file name prefix). A group stays in one split. Test notes are
  never photographed for training. `check_leakage.py` compares 64-bit image fingerprints
  (difference hash) across splits; it found [X] test-train pairs.
- Val is 20% of train groups, chosen with a fixed seed (42). I chose the best epoch and all
  settings on val. The test set was used once, at the end.
- The test set was pushed in commit [hash] on [date], before training. `test_manifest.csv` has the
  SHA-256 of each test photo; `test_manifest.py --check` proves nothing changed.

## 2. Turning a photo into numbers (`common.py`)

**Simple.** A photo is a big grid of tiny coloured dots. Each dot is 3 numbers (red, green, blue).

**Say it like this.** `load_image` opens the file, applies the EXIF rotation (phones store
"rotate me" in metadata), converts to RGB. Then: resize to 224×224, `ToTensor` turns 0–255 into
0–1, `Normalize` subtracts the ImageNet mean and divides by the std per channel, because ResNet18
was trained on inputs normalized like that. Result: a tensor of shape 3×224×224.
Alternative I did not choose: keep the aspect ratio with padding (resize squashes the note a bit,
but all photos are squashed the same way, so the model learns it).

## 3. Augmentation

**Simple.** Showing the same picture a bit turned, a bit zoomed, a bit darker, so the model
learns "this is a 1000" and not "this exact picture is a 1000".

**Say it like this.** Only on training: random rotation ±15°, random crop 224 from 256, colour
jitter (brightness, contrast, saturation 0.3). New random changes every epoch. It is a
regularizer: it makes memorising harder and simulates real phone conditions.
No horizontal flip: a mirrored banknote does not exist in real life, and its text would be mirrored.

## 4. The small CNN from scratch (`models.py`, `SmallCNN`) – the baseline

**Simple.** A stack of little magnifying glasses. The first ones find lines and colours, the
next ones find shapes, the last ones find "big number 5000" and "this portrait".

**Say it like this.** 4 blocks of conv 3×3 → batch norm → ReLU → max pool 2×2.
Channels 3→32→64→128→256, size 224→112→56→28→14. Then global average pooling (one number per
channel, 256), dropout 0.3, a linear layer 256→6. 390 918 parameters. It starts from random weights.
- **Convolution:** a small 3×3 filter slides over the picture and multiplies and sums. The same
  filter is used everywhere (weight sharing), so it finds a pattern wherever it is.
- **Batch norm:** rescales each channel to mean 0, std 1 within the batch, then learns a scale and
  shift. Training becomes faster and more stable.
- **ReLU:** max(0, x). Makes the network non-linear; without it, all layers would collapse into one linear function.
- **Max pool:** keeps the biggest value in each 2×2 square; halves the size, keeps the strong signals.
- **Dropout:** during training, sets 30% of values to 0 at random, so the network cannot rely on one feature. Off at test time (`model.eval()`).

## 5. ResNet18 (fine-tuned and frozen) – the main model

**Simple.** Instead of a baby who never saw anything, I hire someone who has already seen a
million photos, and teach them only about banknotes.

**Say it like this.** ResNet18: 18 layers with residual (skip) connections, output = F(x) + x,
so gradients flow back easily through a deep network. Pretrained on ImageNet (1000 classes). I replace
the last layer (512→1000) with a new one (512→6).
- **Fine-tuned:** all 11.2 M weights train, with a small learning rate 1e-4 so the good
  pretrained features are not destroyed.
- **Frozen feature extractor:** `requires_grad=False` on all old weights; only the new layer
  (3 078 weights) trains. Faster, cannot overfit much, but the features stay "ImageNet features"
  and cannot adapt to banknote details.
- Why the comparison is "two complete solutions": they differ in architecture **and** in
  pretraining, so I cannot say which one of the two caused the difference.

## 6. Training (`train.py`)

**Simple.** The model guesses, we tell it how wrong it was, it changes itself a tiny bit, and
we repeat thousands of times.

**Say it like this.** For each batch of 32: forward pass → 6 scores (logits) → cross-entropy
loss → `loss.backward()` computes the gradient of the loss for every weight (backpropagation) →
`optimizer.step()` changes the weights → `zero_grad()` clears gradients before the next batch.
After each epoch I measure val loss and val macro-F1 and save the weights if val macro-F1 is the best so far.

- **Softmax:** turns 6 scores into probabilities that sum to 1: p_i = e^{z_i} / Σ e^{z_j}.
- **Cross-entropy:** loss = −log(probability of the correct class). Correct class at 0.9 → loss 0.105;
  at 0.1 → loss 2.30. It punishes confident wrong answers strongly. `nn.CrossEntropyLoss` does
  softmax + log inside, so the model outputs raw logits.
- **Backpropagation:** the chain rule from calculus, applied from the loss back to every weight:
  how much does the loss change if this weight changes a little?
- **Adam:** gradient descent where every weight gets its own step size, using a running average of
  the gradient (momentum) and of the squared gradient. Weight decay 1e-4 pulls weights slightly
  toward 0 (another regularizer). Alternative: SGD with momentum.
- **Learning rate:** the size of each step. Too big: loss jumps or explodes. Too small: learns very slowly.
- **Epoch:** one pass over all training photos.
- **Seed:** fixes the random start weights, the shuffling and the augmentation. 3 seeds show how
  much the result depends on luck. I report mean ± std (sample std, ddof=1).

## 7. Evaluation (`evaluate.py`, `metrics.py`)

**Simple.** The exam. For each exam photo we write down the right answer and the model's
answer, then count.

**Say it like this.** For each test photo, the CSV in `results/predictions/` stores the path, true
label, predicted label, confidence and all 6 probabilities. `metrics.py` recomputes everything from that file.
- **Accuracy** = correct / all.
- **Precision** of class c = of the photos predicted as c, how many really are c.
- **Recall** of class c = of the real c photos, how many were found.
- **F1** = 2·P·R / (P + R).
- **Macro-F1** = average of the 6 per-class F1 scores, each class weighted equally. I use it because
  a model that is bad on one class cannot hide behind the other classes.
- **Confusion matrix:** row = true class, column = predicted class. The diagonal is correct.

**Recompute F1 by hand from the confusion matrix:** for class c: TP = diagonal cell, FP = column
sum − TP, FN = row sum − TP. P = TP/(TP+FP), R = TP/(TP+FN), F1 = 2PR/(P+R). Do it for all 6 classes, then average.

## 8. Errors (`error_analysis.py`)

**Simple.** We look at every wrong answer and ask "why did it get confused?"

**Say it like this.** [X] errors in total. By cause: light [X], angle [X], background [X],
look-alike [X], label error [X]. The most common confusion was [X] → [X], because [your reason,
e.g. similar colours, or old and new designs of the same note look very different].

## 9. The three standard questions (fill in your numbers and practise)

**Q1. How did you split your data, and how do you know there is no leakage?**
"The test set is only my own phone photos of 2–3 physical notes per class, which I never used
for training. I pushed it to GitHub on [date] before any training, commit [hash], and the
manifest of SHA-256 hashes shows it never changed. Training and validation come from public
images and my photos of other notes, split 80/20 by group, so all photos of one physical note are
in the same split. I also compared image fingerprints across splits: 0 near-duplicates between test and
train/val. All choices were made on validation; the test set was used once."

**Q2. What exactly does your main result show?**
"On my [X] own test photos, the fine-tuned ResNet18 reached macro-F1 [X] ± [X] over 3 seeds, the
scratch CNN [X] ± [X]. So for this task, with few training images, a pretrained model is
[X] points better. It shows the two complete solutions differ; it does not show whether the
gain comes from the architecture or from pretraining, because both changed. The frozen version
reached [X], which shows that [adapting the features matters / ImageNet features alone are enough]."

**Q3. Where does your model fail, and why?**
"It fails most on [class → class], mainly in [cause] photos. For example [file]: [what is in the
photo], the model said [X] with [X]% confidence. I think the reason is [reason]. My training data
has few photos with [condition], so a fix would be to add such photos to training."

## 10. Live tasks: predict first, then run

| Change | What will happen, and why |
|---|---|
| Threshold 0 → 0.9 in the demo | Some photos get "not sure"; the wrong ones are usually low-confidence, so the answers that remain are more often correct, but fewer photos get an answer. Check: count rows in the CSV with confidence < 0.9. |
| Photo rotated 90° | May go wrong: augmentation only had ±15°. |
| Very dark photo | Confidence drops, more mistakes; colour jitter covered only moderate changes. |
| A photo that is not a banknote | It still picks one of the 6 classes: softmax always sums to 1. There is no "other" class. A threshold helps a bit. |
| Learning rate ×10 (needs retraining) | Fine-tuning: big steps destroy pretrained features, val loss jumps, F1 drops. Scratch: may be unstable. |
| Learning rate ÷10 | Learns slower; with the same epochs the result is probably a bit lower. |
| No augmentation | Train loss goes down faster, the gap to val loss grows (overfitting), test F1 usually lower. My real result: [X]. |
| More epochs | Scratch might improve a little; fine-tune likely overfits, but best-epoch selection on val protects it. |
| Dropout off | Slightly more overfitting in the scratch CNN. |
| Grayscale input | Worse, because colour is one of the best clues for which note it is. |

## 11. System design (for 40 points)

**Simple.** How would a real app use this?

**Say it like this.** Example: an app that tells blind or visually impaired people which banknote they hold,
or a cash-counting kiosk.
- Phone camera → resize and normalize → model on the phone (export to TorchScript/ONNX, or
  MobileNetV2 for speed) → if confidence ≥ threshold say the value out loud, else "please hold
  the note closer". On the phone: no internet, private, fast (ResNet18 ≈ 1.8 GFLOPs, tens of ms).
- Threshold chosen on validation to balance "wrong answer" against "not sure".
- Monitoring: log confidence (with permission), count "not sure" answers. If they grow
  (for example when the National Bank releases a new design), collect new photos, label them,
  retrain, test on a fresh own test set, release a new version only if macro-F1 is not worse.
- Needed: an "unknown / not a banknote" class, and fake-note detection is a different problem (out of scope).

## 12. Other course theory, short

- **Overfitting:** train loss keeps falling while val loss rises. Fixes: more data, augmentation,
  dropout, weight decay, early stopping (I keep the best val epoch).
- **Vanishing gradients:** in deep nets gradients get tiny going back; ResNet skip connections and ReLU help.
- **LSTM:** a recurrent network for sequences. A cell state carries memory; gates (forget, input,
  output, each a sigmoid 0–1) decide what to erase, what to write and what to output.
- **Attention:** each element makes a query, compares it with every key (dot product, softmax),
  and takes the weighted average of the values. Transformers are built from this.
- **Why CNNs for images:** local patterns, weight sharing (far fewer parameters than a dense layer),
  and pooling gives some shift tolerance.

## 13. Every file in one line

| File | What it does |
|---|---|
| `src/common.py` | class list, seed, photo loading, transforms, dataset |
| `src/import_photos.py` | copies phone photos into `data/`, smaller, GPS removed, names by note |
| `src/test_manifest.py` | writes / checks SHA-256 hashes of the test photos |
| `src/make_splits.py` | train/val split by group, test list, counts |
| `src/check_leakage.py` | near-duplicate search across splits |
| `src/models.py` | SmallCNN, ResNet18 fine-tune and frozen |
| `src/train.py` | training loop, best epoch on val, log row |
| `src/predict.py` | load weights, probabilities for one photo, threshold |
| `src/evaluate.py` | predictions CSV, metrics, confusion matrix |
| `src/metrics.py` | accuracy, macro-F1, confusion matrix from a CSV |
| `src/summarize.py` | mean ± std over seeds |
| `src/plot_curves.py` | train and val loss curves |
| `src/error_analysis.py` | list and grid of mistakes, count causes |
| `src/save_env.py` | pinned versions and hardware |
| `run_all.sh` | every step, in order |
| `demo.ipynb` | one-cell demo |

## 14. Trace one photo from file to answer (practise this)

1. Pick a row in `results/predictions/finetune_aug_seed0_test.csv`, e.g. `data/test/5000/noteB_04.jpg`.
2. `load_image` → EXIF rotation → RGB.
3. `get_transforms(train=False)` → resize 224×224 → tensor 3×224×224 → normalize.
4. `unsqueeze(0)` → 1×3×224×224 (a batch of one).
5. ResNet18 → 6 logits → softmax → 6 probabilities.
6. `argmax` → the predicted class; its probability is the confidence in the CSV.
7. Run `python src/predict.py --weights runs/finetune_aug_seed0/best.pt data/test/5000/noteB_04.jpg`
   and show it prints the same class and confidence as the CSV.
