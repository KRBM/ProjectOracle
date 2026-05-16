import pandas as pd
import numpy as np
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent.parent / "saxo"

PAIRS = [
    "EURUSD", "GBPUSD", "AUDUSD", "USDJPY", "USDCAD",
    "NZDUSD", "EURGBP", "USDCHF", "EURJPY", "GBPJPY",
]


def load_pair(pair: str) -> pd.DataFrame:
    path = DATA_DIR / f"{pair}_5m_raw.parquet"
    df = pd.read_parquet(path)
    df["Time"] = pd.to_datetime(df["Time"], utc=True)
    df = df.sort_values("Time").reset_index(drop=True)

    df["open"]   = (df["OpenBid"]  + df["OpenAsk"])  / 2
    df["high"]   = (df["HighBid"]  + df["HighAsk"])  / 2
    df["low"]    = (df["LowBid"]   + df["LowAsk"])   / 2
    df["close"]  = (df["CloseBid"] + df["CloseAsk"]) / 2
    df["spread"] = df["CloseAsk"]  - df["CloseBid"]

    # Keep raw bid/ask for realistic trade simulation
    keep = ["Time", "open", "high", "low", "close", "spread",
            "OpenBid", "OpenAsk", "HighBid", "HighAsk",
            "LowBid",  "LowAsk",  "CloseBid", "CloseAsk"]
    return df[keep].copy()
