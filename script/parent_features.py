"""Build the LSM negative controls from existing split tables and LIWC caches.

All row references from parent_permutation are positions in one time-ordered
frame. Only the LIWC vector of the parent is replaced. Posts, labels, context
and any features of the user's own text retain their original positions.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.feature_extraction.text import TfidfVectorizer

import cv_all
import data_prep as dp
import features_history as fh
import post_features as pf
from feature_cols import EXPERIMENTS_V2, FEATURE_GROUPS_V2, LSM_BASE_FEATURES, LSMX_COLS, LSMX_CUMMEAN_COLS
from paths import SPLITS

CONFIGS = ("only_LSM", "only_LSMX_no_par", "only_LSM_content", "only_LSM_function",
           "only_LSM_pronoun", "only_LSMX_function", "lean_without_RE", "lean2_without_RE")
MATCHING = set(FEATURE_GROUPS_V2["LSM"] + LSMX_COLS + LSMX_CUMMEAN_COLS)
IDENTIFIERS = ["submission_id", "comment_id", "parent_id"]
COUNTS = ["num_tokens"] + pf._ALL_LIWC


@dataclass
class Inputs:
    posts: pd.DataFrame
    body: pd.DataFrame
    parent: pd.DataFrame
    original: pd.DataFrame


def model_columns(configs):
    """Only features actually recomputed or independent of the parent text are allowed."""
    allowed = MATCHING.union(*(FEATURE_GROUPS_V2[g] for g in ("CONTEXT", "PHQ", "OWN_LIWC")))
    if not configs or not set(configs) <= set(CONFIGS):
        raise ValueError("choose a supported LSM configuration")
    cols = list(dict.fromkeys(c for name in configs for c in EXPERIMENTS_V2[name]))
    if not set(cols) <= allowed or not MATCHING.intersection(cols):
        raise ValueError("unsupported inputs for a parent shuffle")
    return cols


def _align(frame, posts, path):
    indexed = frame.set_index("row_id", verify_integrity=True)
    if len(indexed) != len(posts) or not posts.row_id.isin(indexed.index).all():
        raise ValueError(f"{path}: row IDs differ from split table")
    aligned = indexed.loc[posts.row_id].reset_index(drop=True)
    if not np.array_equal(aligned.user_id, posts.user_id):
        raise ValueError(f"{path}: user alignment mismatch")
    return aligned


def _counts(path, posts):
    # Full LIWC pickles can contain text and token lists. Drop them before reindexing.
    frame = pd.read_pickle(path)[["row_id", "user_id"] + COUNTS]
    counts = _align(frame, posts, path)[COUNTS]
    if not np.isfinite(counts.to_numpy()).all() or (counts < 0).any().any():
        raise ValueError(f"{path}: invalid LIWC counts")
    return counts


def load_inputs(P, configs):
    cols = model_columns(configs)
    slots, bodies, parents, originals = [], [], [], []
    for split in SPLITS:
        path = P.split_csv(split)
        rows = dp.read_table(path, usecols=["row_id", "user_id", "type", "created_utc", "Depression", "parent",
                                           *IDENTIFIERS], dtype={key: str for key in IDENTIFIERS})
        if rows.row_id.duplicated().any() or rows.row_id.isna().any():
            raise ValueError(f"{path}: invalid row IDs")
        rows["created_utc"] = pd.to_datetime(rows.created_utc, utc=True)
        rows = fh.sort_posts(rows)
        rows["has_parent"] = pf.has_parent(rows)
        feat_path = P.features(split)
        base = _align(pd.read_pickle(feat_path)[["row_id", "user_id", "Depression", "created_utc", *cols]],
                      rows, feat_path)
        for key, expected in [("Depression", rows.Depression), ("created_utc", rows.created_utc),
                              ("post_index", rows.groupby("user_id").cumcount()),
                              ("is_comment", rows.type.eq("comment")), ("has_parent", rows.has_parent)]:
            if not np.array_equal(base[key], expected):
                raise ValueError(f"{feat_path}: {key} disagrees with chronological split table")
        if slots and rows.user_id.isin(slots[0].user_id).any():
            raise ValueError("split tables share a user")
        slots.append(rows)
        bodies.append(_counts(P.liwc(split, "body"), rows))
        parents.append(_counts(P.liwc(split, "parent"), rows))
        originals.append(base[cols])
    return Inputs(*(pd.concat(parts, ignore_index=True) for parts in (slots, bodies, parents, originals)))


def partitions(posts, labels, tr_users, te_users, seed, cfg):
    """One independent pool per inner held-out block and one for outer test."""
    by_user = pd.Series(-1, index=labels.index, dtype=int)
    for j, (_, held) in enumerate(cv_all.inner_splits(labels.loc[tr_users].to_numpy(), seed, cfg)):
        by_user.loc[tr_users[held]] = j
    if (by_user.loc[te_users] != -1).any():
        raise ValueError("outer train and test users overlap")
    by_user.loc[te_users] = cfg.n_folds
    part = posts.user_id.map(by_user)
    if part.isna().any() or (part < 0).any():
        raise ValueError("unassigned user in parent shuffle")
    return part.to_numpy(dtype=int)


def topic_groups(posts, partition, seed):
    """Offline proxy for parent topic. Cluster each donor pool independently, without user labels."""
    topic = np.full(len(posts), -1, dtype=int)
    for group in np.unique(partition):
        idx = np.flatnonzero((partition == group) & posts.has_parent.to_numpy(dtype=bool))
        if not len(idx):
            continue
        codes, texts = pd.factorize(posts.parent.iloc[idx])
        if (codes < 0).any():
            raise ValueError("eligible comment has no parent text")
        # Give duplicated parent texts the same cluster. Do not fit on the recipient's body.
        vec = TfidfVectorizer(max_features=8192, stop_words="english", sublinear_tf=True, dtype=np.float32)
        try:
            X = vec.fit_transform(texts)
        except ValueError as exc:
            if "empty vocabulary" not in str(exc):
                raise
            topic[idx] = 0
            continue
        nonempty = X.getnnz(axis=1) > 0
        clusters = min(32, int(nonempty.sum()) // 20)
        assignments = np.zeros(len(texts), dtype=int)  # no usable terms
        if clusters >= 2:
            km = MiniBatchKMeans(n_clusters=clusters, random_state=seed, n_init=3, batch_size=512, max_iter=40)
            assignments[nonempty] = km.fit_predict(X[nonempty]) + 1
        else:
            assignments[nonempty] = 1
        topic[idx] = assignments[codes]
    return topic


def rebuild(inputs, donors):
    """Recompute every matching feature, including deltas and carried histories."""
    rows, original = inputs.posts, inputs.original
    eligible = np.flatnonzero(rows.has_parent.to_numpy(dtype=bool))
    if not len(eligible):
        raise ValueError("no comments with known parents")
    donors = np.asarray(donors)
    if donors.shape != (len(rows),) or not np.array_equal(np.sort(donors[eligible]), eligible):
        raise ValueError("donors must permute eligible rows")
    body = inputs.body.iloc[eligible].reset_index(drop=True)
    parent = inputs.parent.iloc[donors[eligible]].reset_index(drop=True)
    # compute_lsm checks the row IDs and pandas aligns operands by index.
    body["row_id"] = parent["row_id"] = eligible
    needed = MATCHING.intersection(original.columns)
    counts = [c for c in LSM_BASE_FEATURES if c in needed]
    rates = [c for c in LSMX_COLS if c in needed]
    pieces = []
    if counts:
        pieces.append(pf.compute_lsm(body, parent).set_index("row_id")[counts])
    if rates:
        pieces.append(pf.compute_lsmx(body, parent).set_index("row_id")[rates])
    raw = rows[["user_id", "has_parent"]].join(pd.concat(pieces, axis=1))
    history = pd.DataFrame(fh.parent_history(raw, counts, rates), index=rows.index)
    unchanged = original.drop(columns=list(needed))
    frame = pd.concat([rows[["user_id", "Depression"]], unchanged, history], axis=1)
    if not np.isfinite(frame[original.columns].to_numpy()).all():
        raise ValueError("non-finite values in rebuilt features")
    return frame


def check_identity(inputs):
    """Abort before fitting if the unshuffled reconstruction disagrees with the cached input."""
    frame = rebuild(inputs, np.arange(len(inputs.posts)))
    for col in inputs.original:
        if not np.allclose(frame[col], inputs.original[col], rtol=1e-6, atol=1e-8):
            raise ValueError(f"identity reconstruction differs for {col}, check LIWC and feature caches")
    return frame
