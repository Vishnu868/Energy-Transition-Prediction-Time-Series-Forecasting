"""Shared data preparation for training / evaluating the EnergyTripAI models on UCI data."""
import os
import sys

import numpy as np
import pandas as pd

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND)

import config  # noqa: E402
from services.feature_engineer import engineer, valid_ends  # noqa: E402
from services.label_generator import make_labels, p_limits  # noqa: E402


def load_minutes(path=None) -> pd.DataFrame:
    df = pd.read_pickle(path or config.MINUTES_PKL)
    df = df.dropna(subset=["power"])
    return df


def split_positions(df: pd.DataFrame, ends: np.ndarray):
    t = df.index[ends]
    tr = ends[t <= pd.Timestamp(config.TRAIN_END)]
    va = ends[(t > pd.Timestamp(config.TRAIN_END)) & (t <= pd.Timestamp(config.VAL_END))]
    te = ends[t > pd.Timestamp(config.VAL_END)]
    return tr, va, te


def classification_data(voltage=config.DEFAULT_VOLTAGE, breaker=config.DEFAULT_BREAKER, warn_ratio=0.8,
                        seq_len=config.CLASSIFIER_SEQ_LEN, horizon=config.LABEL_HORIZON, df=None):
    df = load_minutes() if df is None else df
    p_max, p_warn = p_limits(voltage, breaker, warn_ratio)
    feats = engineer(df, p_max, warn_ratio).values
    labels = make_labels(df["power"].values, p_max, p_warn, horizon)
    ends = valid_ends(df, max(seq_len, 60), horizon)
    ends = ends[~np.isnan(labels[ends])]
    return df, feats, labels, ends, p_max, p_warn


def class_counts(labels, ends):
    v, c = np.unique(labels[ends].astype(int), return_counts=True)
    return {config.CLASSES[int(i)]: int(n) for i, n in zip(v, c)}
