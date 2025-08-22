
from __future__ import annotations
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src.utils.config import NUMERIC_COLS, CATEGORICAL_COLS, TARGET_COL

def get_preprocessor() -> ColumnTransformer:
    numeric_tf = StandardScaler(with_mean=True, with_std=True)
    categorical_tf = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    pre = ColumnTransformer(
        transformers=[
            ("num", numeric_tf, NUMERIC_COLS),
            ("cat", categorical_tf, CATEGORICAL_COLS),
        ]
    )
    return pre

def split_xy(df: pd.DataFrame):
    X = df[NUMERIC_COLS + CATEGORICAL_COLS].copy()
    y = df[TARGET_COL].astype(int).values
    return X, y
