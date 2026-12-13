"""Download and clean the labelled news articles (FAKE / REAL)."""
from pathlib import Path

import pandas as pd

URL = "https://raw.githubusercontent.com/lutzhamel/fake-news/master/data/fake_or_real_news.csv"
CACHE = Path(__file__).resolve().parents[1] / "data" / "news.csv"


def load_raw() -> pd.DataFrame:
    if not CACHE.exists():
        CACHE.parent.mkdir(exist_ok=True)
        pd.read_csv(URL).to_csv(CACHE, index=False)
    return pd.read_csv(CACHE)


def load_clean() -> pd.DataFrame:
    """Join title and body, drop empty bodies and repeated articles."""
    df = load_raw().fillna({"title": "", "text": ""})
    df = df[df["text"].str.strip() != ""].drop_duplicates(subset="text")
    content = df["title"] + " " + df["text"]
    return pd.DataFrame({"content": content, "label": df["label"]}).reset_index(drop=True)
