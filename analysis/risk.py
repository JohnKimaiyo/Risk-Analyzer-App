import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from analysis.insights import clean, columns
from machine_learning.models import features

# Edit these to match your organisation's risk appetite
OVERRUN_LIMIT = 1.10
EXPIRY_DAYS = 90
HIGH, MEDIUM = 50, 25

def score(raw):
    df = clean(raw)
    num, _, date = columns(df)
    total = pd.Series(0, index=df.index)
    reasons = pd.Series("", index=df.index)
    counts = {}

    def flag(mask, points, text):
        nonlocal total, reasons
        mask = mask.fillna(False).astype(bool)
        if mask.any():
            total = total + mask * points
            reasons.loc[mask] += text + "; "
            counts[text] = int(mask.sum())

    def find(word, cols):
        return next((c for c in cols if word in c.lower()), None)

    flag(raw.duplicated(keep=False).loc[df.index], 25, "Duplicate record")
    flag(df.isna().any(axis=1), 10, "Missing information")

    for c in num:
        if c.lower() == "id" or c.lower().endswith("_id"):
            continue
        median = df[c].median()
        mad = (df[c] - median).abs().median()
        if mad > 0:
            flag(0.6745 * (df[c] - median).abs() / mad > 3.5, 30, f"Extreme {c}")

    budget, actual = find("budget", num), find("actual", num)
    if budget and actual:
        flag(df[actual] > df[budget] * OVERRUN_LIMIT, 25, "Over budget")
    revenue, expense = find("revenue", num), find("expense", num)
    if revenue and expense:
        flag(df[expense] > df[revenue], 30, "Expenses exceed revenue")
    expiry = find("expir", date)
    if expiry:
        days = (df[expiry] - pd.Timestamp.today().normalize()).dt.days
        flag(days < 0, 30, "Expired")
        flag(days.between(0, EXPIRY_DAYS), 20, "Expiring soon")

    try:
        X, prep = features(df)
        model = make_pipeline(prep, IsolationForest(contamination=0.05, random_state=42))
        flag(pd.Series(model.fit_predict(X) == -1, index=df.index), 15, "Unusual combination")
    except ValueError:
        pass

    total = total.clip(upper=100)
    level = pd.Series("Low", index=df.index)
    level[total >= MEDIUM] = "Medium"
    level[total >= HIGH] = "High"
    out = df.copy()
    out.insert(0, "risk_score", total)
    out.insert(1, "risk_level", level)
    out.insert(2, "reasons", reasons.str.rstrip("; "))
    return out.sort_values("risk_score", ascending=False), counts