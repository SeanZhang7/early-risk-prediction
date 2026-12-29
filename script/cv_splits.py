"""Shared helpers for the repeated cross-validation over every labelled user (train and test pooled).

Repeat r, fold k is entry r * N_SPLITS + k of `outer_splits`; the splits are stratified by label and identical for
every configuration, so that configurations can be compared pairwise. Increasing the number of repeats keeps the
earlier repeats unchanged.
"""
from numbers import Integral, Real

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold

import data_prep as dp

N_SPLITS = 5
SEED = 2025


def all_users(P):
    """Label (0/1) of every labelled user, indexed by user_id and sorted."""
    frames = [dp.read_table(P.split_csv(s), usecols=["user_id", "Depression"]) for s in ("train", "test")]
    return pd.concat(frames).groupby("user_id")["Depression"].max().sort_index()


def outer_splits(labels, n_repeats, n_splits=N_SPLITS, seed=SEED):
    """[(train_users, test_users)] for every repeat and fold, user ids as numpy arrays."""
    users = labels.index.to_numpy()
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    return [(users[tr], users[te]) for tr, te in rskf.split(np.zeros(len(users)), labels.to_numpy())]


def cvft_path(P, repeat, outer):
    return P.work / "parts" / f"cvft_r{repeat}_k{outer}.pkl"


def result_path(P, config, repeat, outer):
    return P.models_dir / "cv_all" / config / f"r{repeat}_k{outer}.pkl"


def validate_result(res, users, labels, lengths):
    """Check a saved held-out fold against its split and full user-indexed label and length Series.

    The order in res may differ from users. The caller must align by res["users"].
    Stored results contain no post identifiers, so this cannot detect a change in
    post order or text that leaves each user's history length unchanged.
    """
    if not isinstance(res, dict) or not {"users", "labels", "probs", "th", "k"} <= res.keys():
        raise ValueError("incomplete CV result")
    ids = np.asarray(res["users"])
    if ids.ndim != 1 or len(ids) != len(users) or not pd.Index(ids).is_unique or not pd.Index(ids).isin(users).all():
        raise ValueError("held-out users do not match the expected fold")
    y = labels.reindex(ids)
    size = lengths.reindex(ids)
    if y.isna().any() or size.isna().any() or not np.array_equal(res["labels"], y.to_numpy()):
        raise ValueError("held-out labels or users disagree with the cleaned data")
    th, k = res["th"], res["k"]
    if (not isinstance(th, Real) or isinstance(th, bool) or not 0 <= th <= 1
            or not isinstance(k, Integral) or isinstance(k, bool) or k < 1):
        raise ValueError("invalid fold alarm rule")
    probs = res["probs"]
    if not isinstance(probs, (list, tuple, np.ndarray)) or getattr(probs, "ndim", 1) == 0 or len(probs) != len(ids):
        raise ValueError("missing probability sequences")
    for values, n in zip(probs, size):
        p = np.asarray(values)
        if n < 1 or p.shape != (n,):
            raise ValueError("probability sequence length differs from the cleaned data")
        if p.dtype.kind not in "fiu" or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
            raise ValueError("invalid per-post probability")
