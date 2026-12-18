"""Build the TRAINING + VALIDATION data from two public datasets.

Sources (both downloaded with git clone, see README):
  * KazSAnDRA (Kazakh reviews, CC BY 4.0)  https://github.com/IS2AI/KazSAnDRA
  * RuReviews (Russian clothing reviews, Apache-2.0) https://github.com/sismetanin/rureviews

The datasets only have stars / sentiment, not our 4 categories.
So we give each review a category with simple WORD RULES (weak labels).
The test set is NOT made here: it is labeled by hand (data/test/).
"""
import re, sys, zipfile, io
import pandas as pd

LABELS = ["positive", "quality", "wrong_item", "delivery_service"]

# word pieces that point to each problem (Russian + Kazakh). Lowercase.
RULES = {
    "delivery_service": [
        "продавец", "магазин", "чек", "возврат", "сотрудник", "обслуж", "оператор",
        "дүкен", "сатушы", "қайтар",
        "не приш", "не дош", "не получ", "не доставил", "доставк", "посылк", "трек", "спор",
        "деньги не верн", "вернули деньги", "курьер", "шла долго", "шел долго", "шёл долго",
        "долго шл", "долго ид", "месяц", "задерж", "почт", "упаков",
        "кеш жеткіз", "жеткізбеді", "ұзақ жеткіз", "келмеді", "кешік", "қаптама",
        "уақытында келмеді", "әкелмеді", "кеш келді", "сынып келді", "жыртылып келді",
    ],
    "wrong_item": [
        "размер", "маломер", "большемер", "мал ", "велик", "не тот", "не та ", "не те ",
        "не соответств", "на фото", "на картинке", "картинк", "фото", "цвет", "вместо",
        "другой", "другую", "не подош", "длин", "коротк", "узк", "широк",
        "малы", "маловат", "велико", "другая", "другое",
        "өлшем", "размері", "түсі", "суретте", "суреттегі", "басқа тауар", "басқа зат",
        "кіші екен", "үлкен екен", "кішкентай екен", "сәйкес емес", "сай емес", "басқа түс",
    ],
    "quality": [
        "качеств", "ткан", "нитк", "порвал", "рвет", "сломал", "слома", "брак", "дешев",
        "запах", "воня", "синтет", "шв", "дыр", "линя", "катышк", "тонк", "не работа",
        "фигн", "ужас",
        "сапа", "нашар", "сынд", "сынып", "жыртыл", "істемейді", "жұмыс жасамайды",
        "иіс", "жұқа", "бұзыл", "жарамсыз", "ақау", "тез бітеді", "ұнамады", "ұнаған жоқ",
        "жаман",
    ],
}
STRONG_SERVICE = ["не приш", "не дош", "не получ", "деньги не верн", "келмеді", "әкелмеді"]


def rule_label(text):
    """Return the problem category with the most matching word pieces, or None."""
    t = " " + str(text).lower() + " "
    if any(w in t for w in STRONG_SERVICE):
        return "delivery_service"
    scores = {c: sum(t.count(w) for w in ws) for c, ws in RULES.items()}
    best = max(scores.values())
    if best == 0:
        return None
    for c in ["wrong_item", "quality", "delivery_service"]:  # tie -> this order
        if scores[c] == best:
            return c


def language(text):
    """Very simple language guess: letters that exist only in Kazakh."""
    t = str(text).lower()
    kz = len(re.findall(r"[әғқңөұүһі]", t))
    ru_words = len(re.findall(r"\b(и|не|очень|что|это|но|на|в|я|как|все|всё)\b", t))
    if kz >= 1 and ru_words >= 2:
        return "mixed"
    if kz >= 1:
        return "kk"
    return "ru"


def norm(t):
    t = re.sub(r"(Достоинства|Недостатки|Комментарий):", " ", str(t))
    return re.sub(r"\W+", " ", t.lower()).strip()


def main(kazsandra_dir, rureviews_dir, out_dir, test_csv=None, per_class=1500, seed=0):
    rows = []
    # Kazakh: only the "market" domain (online shop reviews). label = stars-1 (0..4)
    for f in ["06_sc_train_ib", "09_sc_valid", "10_sc_test"]:
        with zipfile.ZipFile(f"{kazsandra_dir}/dataset/{f}.zip") as z:
            d = pd.read_csv(io.BytesIO(z.read(f + ".csv")))
        d = d[d.domain == "market"]
        for text, stars in zip(d.text, d.label + 1):
            rows.append(("kazsandra", text, stars))
    r = pd.read_csv(f"{rureviews_dir}/women-clothing-accessories.3-class.balanced.csv", sep="\t")
    star = {"positive": 5, "neautral": 3, "negative": 1}  # dataset spells it "neautral"
    for text, s in zip(r.review, r.sentiment):
        rows.append(("rureviews", text, star[s]))
    df = pd.DataFrame(rows, columns=["source", "text", "stars"])
    df["text"] = df.text.astype(str).str.strip()
    # privacy: hide phone numbers / long digit runs (some public reviews contain them)
    df["text"] = df.text.str.replace(r"\+?\d[\d\- ]{6,}\d", "[NUM]", regex=True)
    df = df[df.text.str.len() >= 3].drop_duplicates("text")  # remove duplicates

    # leakage guard: drop any training review whose text equals a test review
    if test_csv:
        test_texts = set(pd.read_csv(test_csv).text.map(norm))
        before = len(df)
        df = df[~df.text.map(norm).isin(test_texts)]
        print("removed", before - len(df), "training reviews identical to test reviews")

    labels = []
    for text, stars in zip(df.text, df.stars):
        problem = rule_label(text)
        if stars == 5:
            labels.append("positive")  # happy writer -> positive, even with a small remark
        elif stars <= 3 and problem is not None:
            labels.append(problem)
        elif stars <= 2 and problem is None:
            labels.append("quality")  # "I did not like it" -> the thing itself is bad
        else:
            labels.append(None)       # unclear (e.g. 5 stars but complains) -> not used
    df["label"] = labels
    df = df.dropna(subset=["label"])
    df["lang"] = df.text.map(language)

    # balance: at most per_class reviews per (category, source)
    parts = []
    for (lab, src), g in df.groupby(["label", "source"]):
        parts.append(g.sample(min(len(g), per_class // 2), random_state=seed))
    df = pd.concat(parts).sample(frac=1, random_state=seed).reset_index(drop=True)
    n_val = int(0.15 * len(df))
    df.iloc[n_val:].to_csv(f"{out_dir}/train.csv", index=False)
    df.iloc[:n_val].to_csv(f"{out_dir}/val.csv", index=False)
    print(pd.crosstab(df.label, df.source), "\nlanguages:\n", df.lang.value_counts())
    print("train", len(df) - n_val, "val", n_val)


if __name__ == "__main__":
    main(*sys.argv[1:5])
