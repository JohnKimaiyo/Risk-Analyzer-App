from analysis.insights import clean, columns

def ask(raw, q):
    df, q = clean(raw), q.lower()
    num, cat, date = columns(df)
    named = lambda cols: [c for c in cols if c.lower().replace("_", " ") in q]
    n, c = named(num), named(cat)
    value = n[0] if n else (num[0] if num else None)
    if "unusual" in q and value:
        z = (df[value] - df[value].mean()) / df[value].std()
        return df[z.abs() > 3]
    if "expir" in q:
        d = [x for x in date if "expir" in x.lower()]
        if d:
            import pandas as pd
            today = pd.Timestamp.today().normalize()
            return df[df[d[0]].between(today, today + pd.Timedelta(days=90))].sort_values(d[0])
    if "budget" in q:
        cols = [x for x in num if "budget" in x.lower() or "actual" in x.lower()]
        if len(cols) >= 2:
            return df.groupby(c[0])[cols].sum().reset_index() if c else df[cols].sum().to_frame("total")
    if ("month" in q or "trend" in q) and date and value:
        return df.dropna(subset=[date[0]]).set_index(date[0])[value].resample("MS").sum().reset_index()
    if c and value:
        how = "mean" if "average" in q else "sum"
        out = df.groupby(c[0])[value].agg(how).sort_values(ascending="lowest" in q)
        return out.head(1 if "highest" in q or "lowest" in q else 50).reset_index()
    raise ValueError("Try naming columns, e.g. 'total <number column> by <category column>'.")