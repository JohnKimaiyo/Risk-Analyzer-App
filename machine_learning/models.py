import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from analysis.insights import clean, columns

def features(df, target=None):
    num, cat, _ = columns(df)
    num = [c for c in num if c != target and c.lower() != "id" and not c.lower().endswith("_id")]
    cat = [c for c in cat if c != target and df[c].nunique() <= 50]
    if not num + cat:
        raise ValueError("No usable feature columns found.")
    X = df[num + cat].copy()
    X[cat] = X[cat].astype(object)
    prep = ColumnTransformer([
        ("n", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
        ("c", make_pipeline(SimpleImputer(strategy="most_frequent"),
                            OneHotEncoder(handle_unknown="ignore")), cat)])
    return X, prep

def train(raw, task, target=None):
    df = clean(raw)
    if task in ("cluster", "anomaly"):
        X, prep = features(df)
        model = (KMeans(3, n_init=10, random_state=42) if task == "cluster"
                 else IsolationForest(contamination=0.05, random_state=42))
        labels = make_pipeline(prep, model).fit_predict(X)
        out = df.assign(result=labels)
        notes = ([f"Cluster {k}: {v} records" for k, v in out.result.value_counts().items()]
                 if task == "cluster" else
                 [f"{(labels == -1).sum()} rows flagged (result = -1). The 5% rate is a setting, not a finding."])
        return notes, out
    if target not in df:
        raise ValueError("Choose a target column.")
    df = df.dropna(subset=[target])
    X, prep = features(df, target)
    y = df[target]
    classify = not pd.api.types.is_numeric_dtype(y) or y.nunique() <= 10
    if classify:
        y = y.astype(str)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42,
                                          stratify=y if classify else None)
    models = ([LogisticRegression(max_iter=2000), RandomForestClassifier(random_state=42)]
              if classify else [LinearRegression(), RandomForestRegressor(random_state=42)])
    pipes = [make_pipeline(prep, m) for m in models]
    # pick the model on training folds only, so the test score stays honest
    best = max(pipes, key=lambda p: cross_val_score(p, Xtr, ytr, cv=3).mean()).fit(Xtr, ytr)
    pred = best.predict(Xte)
    notes = [f"Recommended model: {best.steps[-1][1].__class__.__name__}"]
    if classify:
        labels = sorted(y.unique())
        notes += [f"Accuracy: {accuracy_score(yte, pred):.3f}",
                  f"Weighted F1: {f1_score(yte, pred, average='weighted'):.3f}",
                  f"Confusion matrix {labels}: {confusion_matrix(yte, pred, labels=labels).tolist()}"]
    else:
        notes += [f"R²: {r2_score(yte, pred):.3f}", f"MAE: {mean_absolute_error(yte, pred):,.2f}"]
    imp = permutation_importance(best, Xte, yte, n_repeats=5, random_state=42).importances_mean
    top = sorted(zip(X.columns, imp), key=lambda t: -t[1])[:5]
    notes.append("Top features: " + ", ".join(f"{n} ({v:.3f})" for n, v in top))
    notes.append("Check for columns that reveal the target (data leakage) before trusting scores.")
    return notes, Xte.assign(actual=yte, predicted=pred)