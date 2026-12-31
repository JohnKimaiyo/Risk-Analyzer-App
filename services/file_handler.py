import uuid
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent / "uploads"

def save_upload(files, sheet=""):
    frames = []
    for f in files:
        name = f.filename.lower()
        if name.endswith(".csv"):
            frames.append(pd.read_csv(f))
        elif name.endswith(".xlsx"):
            frames.append(pd.read_excel(f, sheet_name=sheet or 0))
        else:
            raise ValueError("Only .csv and .xlsx files are supported.")
    if len({frozenset(map(str, d.columns)) for d in frames}) != 1:
        raise ValueError("Files can only be combined when their columns match.")
    key = uuid.uuid4().hex
    ROOT.mkdir(exist_ok=True)
    pd.concat(frames, ignore_index=True).to_pickle(ROOT / f"{key}.pkl")
    return key

def load(key):
    return pd.read_pickle(ROOT / f"{key}.pkl")