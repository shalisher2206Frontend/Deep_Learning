"""Join the raw reviews with YOUR confirmed labels -> data/test/test_set.csv

Run after you filled label_final and language_final in labels_to_check.csv:
    python data/test/make_test_set.py
"""
import os, re, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
LABELS = {"positive", "quality", "wrong_item", "delivery_service"}
LANGS = {"kk", "ru", "mixed"}

raw = pd.read_csv(f"{HERE}/raw_reviews.csv")
xlsx = f"{HERE}/labels_to_check.xlsx"
if os.path.exists(xlsx):   # the Excel file you filled in
    lab = pd.read_excel(xlsx, sheet_name="check_me", dtype=str).fillna("")
else:
    lab = pd.read_csv(f"{HERE}/labels_to_check.csv", dtype=str).fillna("")
lab["label_final"] = lab.label_final.str.strip(); lab["language_final"] = lab.language_final.str.strip()
lab.to_csv(f"{HERE}/labels_to_check.csv", index=False)   # keep a plain-text copy for git
bad = lab[~lab.label_final.isin(LABELS) | ~lab.language_final.isin(LANGS)]
if len(bad):
    sys.exit(f"STOP: {len(bad)} rows have no valid label_final / language_final, e.g. {bad.review_id.tolist()[:10]}")
df = raw.merge(lab[["review_id", "label_final", "language_final"]], on="review_id")
# the model reads only the buyer's words: remove the site's field names
df["raw_text"] = df.text
df["text"] = df.text.str.replace(r"(Достоинства|Недостатки|Комментарий):\s*", "", regex=True).str.strip()
df = df.rename(columns={"language_final": "lang"})
df[["review_id", "site", "source_url", "lang", "label_final", "text", "raw_text"]].to_csv(f"{HERE}/test_set.csv", index=False)
print(len(df), "test reviews saved")
print(pd.crosstab(df.lang, df.label_final, margins=True))
