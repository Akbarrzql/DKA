from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


TARGET = "default payment next month"
PAY_COLUMNS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILL_COLUMNS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAY_AMT_COLUMNS = [f"PAY_AMT{i}" for i in range(1, 7)]
MODEL_FEATURES = [
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "AVG_PAY_STATUS",
    "MAX_PAY_STATUS",
    "AVG_BILL_AMT",
    "AVG_PAY_AMT",
    "CREDIT_UTILIZATION",
    "PAYMENT_RATIO",
]


def find_dataset(data_dir: str | Path = "data") -> Path:
    data_dir = Path(data_dir)
    candidates = [
        data_dir / "default_of_credit_card_clients.xls",
        data_dir / "default of credit card clients.xls",
        data_dir / "default_of_credit_card_clients.xlsx",
        data_dir / "credit_card_featured.csv",
    ]
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(
        "Dataset tidak ditemukan. Letakkan file UCI .xls di folder data/ "
        "atau jalankan: python download_data.py"
    )


def load_raw_data(path: str | Path | None = None) -> pd.DataFrame:
    path = Path(path) if path else find_dataset()
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    else:
        df = pd.read_excel(path, header=1)

    target_aliases = {
        "Y": TARGET,
        "default.payment.next.month": TARGET,
        "default_payment_next_month": TARGET,
    }
    df = df.rename(columns=target_aliases)
    if TARGET not in df.columns:
        raise ValueError(f"Kolom target '{TARGET}' tidak ditemukan pada dataset.")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    clean = df.copy()
    clean = clean.drop(columns=["ID"], errors="ignore")
    clean["EDUCATION"] = clean["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    clean["MARRIAGE"] = clean["MARRIAGE"].replace({0: 3})
    return clean.drop_duplicates().reset_index(drop=True)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    featured = clean_data(df)
    featured["AVG_PAY_STATUS"] = featured[PAY_COLUMNS].mean(axis=1)
    featured["MAX_PAY_STATUS"] = featured[PAY_COLUMNS].max(axis=1)
    featured["AVG_BILL_AMT"] = featured[BILL_COLUMNS].mean(axis=1)
    featured["AVG_PAY_AMT"] = featured[PAY_AMT_COLUMNS].mean(axis=1)
    featured["CREDIT_UTILIZATION"] = (
        featured["AVG_BILL_AMT"].clip(lower=0)
        / featured["LIMIT_BAL"].replace(0, np.nan)
    ).fillna(0).clip(0, 2)
    featured["PAYMENT_RATIO"] = (
        featured["AVG_PAY_AMT"].clip(lower=0)
        / featured["AVG_BILL_AMT"].clip(lower=1)
    ).fillna(0).clip(0, 2)
    return featured


def get_model_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    featured = engineer_features(df)
    return featured[MODEL_FEATURES], featured[TARGET].astype(int)

