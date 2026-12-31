import pandas as pd
import plotly.express as px

def clean(raw):
    df = raw.drop_duplicates().dropna(how="all").copy()
    df.columns = [str(c).strip() for c in df.columns]
    for c in df.select_dtypes("object"):
        s = df[c].map(lambda v: v.strip() if isinstance(v, str) else v).replace("", None)
        n = s.notna().sum()
        num = pd.to_numeric(s.astype(str).str.replace(",", ""), errors="coerce")
        if n and num.notna().sum() >= 0.9 * n:
            df[c] = num
            continue
        if "date" in c.lower():
            d = pd.to_datetime(s, errors="coerce", format="mixed")
            if d.notna().sum() >= 0.9 * n:
                df[c] = d
                continue
        df[c] = s
    return df

def columns(df):
    num = list(df.select_dtypes("number").columns)
    date = list(df.select_dtypes("datetime").columns)
    cat = [c for c in df if c not in num + date]
    return num, cat, date

def quality(raw):
    df = clean(raw)
    return pd.DataFrame({"column": df.columns, "type": df.dtypes.astype(str).values,
        "missing": df.isna().sum().values,
        "missing %": (df.isna().mean() * 100).round(1).values,
        "unique": df.nunique().values})

def kpis(raw):
    df = clean(raw)
    return {"Records": len(df), "Columns": df.shape[1],
        "Missing %": round(float(df.isna().mean().mean() * 100), 1) if len(df) else 0,
        "Duplicates removed": int(raw.duplicated().sum())}

def findings(raw):
    df = clean(raw)
    num, cat, date = columns(df)
    k = kpis(raw)
    out = [f"{k['Records']:,} records and {k['Columns']} columns after cleaning.",
           f"{k['Duplicates removed']} duplicate rows and {k['Missing %']}% missing values."]
    for c in num[:4]:
        out.append(f"{c}: total {df[c].sum():,.2f}, average {df[c].mean():,.2f}, "
                   f"range {df[c].min():,.2f} to {df[c].max():,.2f}.")
    usable = [c for c in cat if 1 < df[c].nunique() <= 30]
    if usable and num:
        g = df.groupby(usable[0])[num[0]].sum()
        out.append(f"{g.idxmax()} has the highest total {num[0]} ({g.max():,.2f}) by {usable[0]}.")
    return out

def html(fig):
    return fig.to_html(full_html=False, include_plotlyjs=False)

def dashboard_charts(raw):
    df = clean(raw)
    num, cat, date = columns(df)
    figs = []
    if num and date:
        t = df.dropna(subset=[date[0]]).set_index(date[0])[num[0]].resample("MS").sum().reset_index()
        figs.append(px.line(t, x=date[0], y=num[0], title=f"Monthly {num[0]}"))
    for c in [c for c in cat if 1 < df[c].nunique() <= 30][:3]:
        y = num[0] if num else None
        g = df.groupby(c)[y].sum().reset_index() if y else df[c].value_counts().reset_index()
        figs.append(px.bar(g, x=c, y=y or "count", title=f"{y or 'Count'} by {c}"))
    return [html(f) for f in figs]

def eda_charts(raw):
    df = clean(raw)
    num = columns(df)[0]
    figs = []
    for c in num[:6]:
        figs.append(px.histogram(df, x=c, marginal="box", title=f"Distribution of {c}"))
    if len(num) > 1:
        figs.append(px.imshow(df[num].corr().round(2), text_auto=True, zmin=-1, zmax=1,
                              color_continuous_scale="RdBu_r", title="Correlation"))
    return [html(f) for f in figs]