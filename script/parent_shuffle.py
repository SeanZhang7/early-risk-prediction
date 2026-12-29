"""Label-free parent permutations for the offline LSM negative controls.

Only the *parent* side of a pair is permuted. Recipients retain their user, timestamp,
comment, and parent-availability flag. The donor pool must be a CV partition whose
members always travel together when held out. Each eligible slot supplies exactly
one parent within that pool. This is an offline intervention on parent links:
donor comments from other users need not precede the recipient in calendar time.
"""

from collections import deque

import numpy as np
import pandas as pd

MODES = ("real", "random", "length", "topic")


def _parent_authors(posts, users, eligible):
    """Look up authors of observed target posts using the thread-local parent IDs."""
    thread = posts["submission_id"]
    post_id = posts["comment_id"].where(posts["type"].eq("comment"), thread)
    known = thread.notna() & post_id.notna()
    keys = pd.MultiIndex.from_arrays([thread[known], post_id[known]])
    if keys.has_duplicates:
        raise ValueError("ambiguous target post IDs within a thread")
    authors = pd.Series(users[known.to_numpy()], index=keys)
    lookup = pd.MultiIndex.from_arrays([thread.iloc[eligible], posts["parent_id"].iloc[eligible]])
    return authors.reindex(lookup, fill_value=-1).to_numpy(dtype=int)


def _repair(i, pool, donor, allowed, bad, lengths, rng):
    """Repair invalid assignment i by a swap or a longer cycle in the given pool."""
    # Edge a -> b means recipient a can take the donor currently assigned to b.
    incoming = allowed(pool, donor[i])
    outgoing = allowed(i, donor[pool])
    if not incoming.any() or not outgoing.any():
        return False
    swaps = pool[incoming & outgoing]
    if len(swaps):
        # Pair two conflicts if possible. When a length stratum cannot be satisfied,
        # prefer the closest available exchange by total absolute token difference.
        if bad[swaps].any():
            swaps = swaps[bad[swaps]]
        if lengths is not None and len(swaps) > 1:
            cost = (np.abs(lengths[i] - lengths[donor[swaps]])
                    + np.abs(lengths[swaps] - lengths[donor[i]]))
            swaps = swaps[cost == cost.min()]
        j = rng.choice(swaps)
        donor[i], donor[j] = donor[j], donor[i]
        bad[i] = bad[j] = False
        return True

    # A feasible full permutation decomposes into cycles relative to the current
    # one. Search the implicit graph only when a two-way exchange is impossible.
    # An adjacency matrix for tens of thousands of comments would be too large.
    queue = deque([i])
    previous = {}
    pending = pool[pool != i]
    while queue:
        node = queue.popleft()
        if allowed(node, donor[i]):
            cycle = [node]
            while cycle[-1] != i:
                cycle.append(previous[cycle[-1]])
            donor[cycle] = np.roll(donor[cycle], 1)
            bad[cycle] = False
            return True
        if len(pending):
            reachable = allowed(node, donor[pending])
            for nxt in pending[reachable]:
                previous[nxt] = node
                queue.append(nxt)
            pending = pending[~reachable]
    return False


def _shuffle(users, parent_ids, authors, strata, lengths, rng):
    """Return donor positions local to a single partition and its singleton count."""
    def allowed(a, b):
        return ((users[a] != users[b]) & (parent_ids[a] != parent_ids[b])
                & (users[a] != authors[b]))

    n = len(users)
    if max(np.unique(arr, return_counts=True)[1].max() for arr in (users, parent_ids)) * 2 > n:
        raise ValueError("no valid parent permutation: one user or parent occupies over half a partition")
    order = np.lexsort((rng.random(n), strata))
    groups = np.split(order, np.flatnonzero(np.diff(strata[order])) + 1)
    donor = np.arange(n)
    for group in groups:
        donor[group] = rng.permutation(group)
    bad = ~allowed(np.arange(n), donor)
    for group in groups:
        if len(group) > 1:
            for i in group[bad[group]]:
                if bad[i]:
                    _repair(i, group, donor, allowed, bad, None, rng)

    # Leave a stratum only if its strict constraints could not be met. This also
    # handles singleton strata. Never leave the partition or restore a real pair.
    for i in order[bad[order]]:
        if bad[i] and not _repair(i, order, donor, allowed, bad, lengths, rng):
            raise ValueError("no valid parent permutation in a partition under user and parent constraints")
    return donor, sum(len(group) == 1 for group in groups)


def parent_permutation(posts, parent_tokens, partition, *, mode, seed):
    """Return full positional donor indices for .iloc and aggregate diagnostics.

    `posts` is the complete aligned post table, including submissions and unknown
    parents. `partition` contains one integer code per row, constant within user.
    Provide LIWC parent token counts positionally in `parent_tokens`. For topic
    matching, supply integer topic labels in posts['topic']. Only eligible rows
    need token counts and topics. Ineligible positions always map to themselves.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    n = len(posts)
    partition, tokens = np.asarray(partition), np.asarray(parent_tokens)
    if partition.shape != (n,) or partition.dtype.kind not in "iu" or tokens.shape != (n,):
        raise ValueError("expected an integer partition and token counts aligned to all post rows")
    users = pd.factorize(posts["user_id"])[0]
    if (users < 0).any() or (pd.Series(partition).groupby(users).nunique() > 1).any():
        raise ValueError("each post must have one user and each user must belong to one partition")
    if not posts["has_parent"].isin([0, 1]).all():
        raise ValueError("has_parent must be boolean or binary")
    eligible = np.flatnonzero(posts["has_parent"].to_numpy(dtype=bool))
    active = posts.iloc[eligible]
    if not active["type"].eq("comment").all() or active["parent_id"].isna().any() or active["parent_id"].eq("").any():
        raise ValueError("eligible rows must be comments with parent IDs")
    counts = tokens[eligible].astype(float)
    if not (np.isfinite(counts) & (counts >= 0) & (counts == np.floor(counts))).all():
        raise ValueError("each eligible parent requires a nonnegative token count")
    counts = counts.astype(np.int64)
    strata = np.zeros_like(counts)
    if mode == "length":
        strata = counts
    elif mode == "topic":
        if "topic" not in active or active["topic"].isna().any():
            raise ValueError("topic matching requires topic labels on all eligible parents")
        # Keep numeric labels as-is: a global factorization could change one
        # partition's shuffle when a different partition's cluster order changes.
        strata = active["topic"].to_numpy(dtype=np.int64)
        if (strata < 0).any() or not np.array_equal(strata, active["topic"].to_numpy()):
            raise ValueError("expected nonnegative integer topic labels for eligible rows")

    parents = pd.factorize(active["parent_id"])[0]
    owner = _parent_authors(posts, users, eligible)
    child = users[eligible]
    split = partition[eligible]
    pair = np.arange(len(eligible))
    singletons = 0
    if mode != "real":
        for key in np.unique(split):
            ix = np.flatnonzero(split == key)
            # Separate streams so changes to one partition cannot rerandomize another.
            rng = np.random.default_rng([seed, int(key) % (2**32)])
            local, count = _shuffle(child[ix], parents[ix], owner[ix], strata[ix],
                                    counts[ix] if mode == "length" else None, rng)
            pair[ix] = ix[local]
            singletons += count

    donor = np.arange(n)
    donor[eligible] = eligible[pair]
    owner_split = np.empty(users.max(initial=-1) + 1, dtype=partition.dtype)
    owner_split[users] = partition
    known = owner >= 0
    gap = np.abs(counts - counts[pair])
    fallback = strata != strata[pair]
    diag = {
        "n_eligible": len(eligible), "n_moved": int(np.sum(pair != np.arange(len(pair)))),
        "n_singletons": singletons, "n_fallback": int(fallback.sum()),
        "fallback_rate": float(fallback.mean()) if len(pair) else None,
        "exact_length_rate": float(np.mean(gap == 0)) if len(pair) else None,
        "p95_abs_token_gap": float(np.percentile(gap, 95)) if len(pair) else None,
        "topic_match_rate": float(np.mean(~fallback)) if mode == "topic" and len(pair) else None,
        "n_same_parent_id": int(np.sum(parents == parents[pair])),
        "n_same_child_user": int(np.sum(child == child[pair])),
        "n_known_parent_author": int(known.sum()), "n_own_parent": int(np.sum(child == owner[pair])),
        "n_cross_partition_parent_author": int(np.sum(owner_split[owner[known]] != split[known])),
    }
    if "parent" in active:
        text = pd.factorize(active["parent"])[0]
        diag["n_same_parent_text"] = int(np.sum((text >= 0) & (text == text[pair])))
    if mode == "topic":
        diag["n_single_topic_pools"] = sum(len(np.unique(strata[split == k])) == 1 for k in np.unique(split))
        diag["n_empty_topic"] = int(np.sum(strata == 0))  # no usable terms in parent_features.topic_groups
    return donor, diag
