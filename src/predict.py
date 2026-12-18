"""Predict the category of any new review with the trained Transformer.

python src/predict.py "Тауар уақытында келмеді"
"""
import sys, torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from common import LABELS, ROOT

def load(path=f"{ROOT}/models/bert_len128_seed0"):
    return AutoTokenizer.from_pretrained(path), AutoModelForSequenceClassification.from_pretrained(path).eval()

def predict(texts, tok, model, max_len=128):
    enc = tok(texts, truncation=True, max_length=max_len, padding=True, return_tensors="pt")
    with torch.no_grad():
        prob = model(**enc).logits.softmax(-1)
    return [(LABELS[p.argmax()], round(p.max().item(), 3)) for p in prob]

if __name__ == "__main__":
    tok, model = load()
    for t, (lab, conf) in zip(sys.argv[1:], predict(sys.argv[1:], tok, model)):
        print(f"{lab:17s} {conf:.2f}  {t}")
