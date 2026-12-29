"""Synthetic checks for parent_shuffle. Run with python -B tests/test_parent_shuffle.py."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "script"))
from parent_shuffle import MODES, parent_permutation


def posts(n):
    return pd.DataFrame({
        "user_id": [f"u{i}" for i in range(n)], "type": "comment", "has_parent": True,
        "submission_id": [f"t{i}" for i in range(n)], "comment_id": [f"c{i}" for i in range(n)],
        "parent_id": [f"p{i}" for i in range(n)], "parent": [f"text {i}" for i in range(n)],
        "topic": np.arange(n) % 2,
    })


def test_all_modes_preserve_availability_and_partitions():
    data = posts(52)
    data.loc[48:, "has_parent"] = False
    data.loc[48:, ["parent", "parent_id"]] = None
    data.loc[49, "type"] = "submission"
    data.loc[49, "comment_id"] = None
    data.loc[48:, "topic"] = np.nan
    data.index = np.arange(len(data))[::-1] + 30
    original = data.copy()
    counts = np.r_[np.arange(48) % 3, np.full(4, np.nan)]
    part = np.repeat([1, -1], [24, 28])
    for mode in MODES:
        donor, stats = parent_permutation(data, counts, part, mode=mode, seed=13)
        json.dumps(stats, allow_nan=False)
        assert stats["n_eligible"] == 48
        np.testing.assert_array_equal(np.sort(donor), np.arange(52))
        np.testing.assert_array_equal(donor[48:], np.arange(48, 52))
        np.testing.assert_array_equal(part[donor], part)
        np.testing.assert_array_equal(donor, parent_permutation(data, counts, part, mode=mode, seed=13)[0])
        if mode == "real":
            np.testing.assert_array_equal(donor, np.arange(len(data)))
        else:
            assert stats["n_same_parent_id"] == stats["n_same_child_user"] == 0
            assert stats["n_moved"] == 48
            assert stats["n_fallback"] == 0
        if mode == "length":
            np.testing.assert_array_equal(counts[donor], counts)
            assert stats["exact_length_rate"] == 1
        if mode == "topic":
            np.testing.assert_array_equal(data.topic.to_numpy()[donor], data.topic.to_numpy())
            assert stats["topic_match_rate"] == 1
    pd.testing.assert_frame_equal(data, original)


def test_random_seed_label_and_partition_independence():
    data = posts(120)
    data["user_id"] = [f"u{i // 4}" for i in range(120)]
    data["parent_id"] = [f"p{i // 3}" for i in range(120)]
    data["parent"] = "identical contents"
    part = np.arange(120) // 60

    def shuffled(seed, mode="random"):
        return parent_permutation(data, np.ones(120), part, mode=mode, seed=seed)

    first, diag = shuffled(77)
    assert not np.array_equal(first, shuffled(78)[0])
    assert (data.user_id.to_numpy() != data.iloc[first].user_id.to_numpy()).all()
    assert (data.parent_id.to_numpy() != data.iloc[first].parent_id.to_numpy()).all()
    assert diag["n_same_parent_text"] == 120
    data["Depression"] = 1
    np.testing.assert_array_equal(first, shuffled(77)[0])
    data.loc[:12, "has_parent"] = False
    np.testing.assert_array_equal(first[60:], shuffled(77)[0][60:])
    topic = shuffled(77, "topic")[0]
    data.loc[:59, "topic"] = 0
    shuffled_again, topic_diag = shuffled(77, "topic")
    assert topic_diag["n_single_topic_pools"] == 1
    np.testing.assert_array_equal(topic[60:], shuffled_again[60:])


def test_cross_user_parent_authors_and_forced_three_cycle():
    # Each slot's parent was written by a different observed user. Of the two
    # possible three-cycles only one avoids borrowing a recipient's own text.
    data = posts(6)
    data.loc[3:, ["has_parent", "type"]] = [False, "submission"]
    data.loc[3:, ["comment_id", "parent_id", "parent"]] = None
    data.loc[3:, "user_id"] = ["u1", "u2", "u0"]
    data.loc[3:, "submission_id"] = ["t0", "t1", "t2"]
    data.loc[:2, "parent_id"] = ["t0", "t1", "t2"]
    data.loc[3, ["type", "comment_id"]] = ["comment", "pc"]
    data.loc[0, "parent_id"] = "pc"
    for mode in ("random", "topic", "length"):
        for seed in range(8):
            donor, diag = parent_permutation(data, np.ones(6), np.zeros(6, int), mode=mode, seed=seed)
            np.testing.assert_array_equal(donor, [1, 2, 0, 3, 4, 5])
            assert diag["n_known_parent_author"] == 3
            assert diag["n_own_parent"] == 0
    # The original parent text can be authored by an observed user outside
    # the child's partition. Report this pre-existing overlap, even for real.
    _, diag = parent_permutation(data, np.ones(6), [0, 1, 2, 1, 2, 0], mode="real", seed=3)
    assert diag["n_cross_partition_parent_author"] == 3


def test_singletons_and_unmatchable_strata_have_visible_fallback():
    data = posts(6)
    data["topic"] = [0, 0, 0, 1, 1, 2]
    counts = [10, 10, 10, 11, 11, 12]
    for mode in ("topic", "length"):
        donor, diag = parent_permutation(data, counts, np.ones(6, int), mode=mode, seed=123)
        assert diag["n_singletons"] == 1 and diag["n_fallback"] == 2
        assert diag["fallback_rate"] == 2 / 6
        assert diag["n_moved"] == 6
        if mode == "length":
            assert diag["p95_abs_token_gap"] == 1
        else:
            assert diag["topic_match_rate"] == 4 / 6

    data["topic"] = [0, 0, 0, 1, 1, 1]
    data["parent_id"] = ["a", "a", "a", "b", "c", "d"]
    donor, diag = parent_permutation(data, counts, np.ones(6, int), mode="topic", seed=1)
    assert diag["n_fallback"] == 6
    assert (donor[:3] >= 3).all()


def test_empty_eligible_set_and_failure_paths():
    data = posts(5)
    data["has_parent"] = False
    donor, diag = parent_permutation(data, np.zeros(5), np.zeros(5, int), mode="random", seed=0)
    np.testing.assert_array_equal(donor, np.arange(5))
    assert diag["n_eligible"] == 0 and diag["fallback_rate"] is None
    json.dumps(diag, allow_nan=False)
    data = posts(5)
    for frame, part, mode in [
        (data, [0, 1, 1, 1, 1], "random"),
        (data.assign(user_id="one"), [0] * 5, "length"),
        (data.assign(parent_id="one"), [0] * 5, "topic"),
        (data.assign(user_id="one"), [1, 1, 0, 0, 0], "real"),
        (data.assign(type="submission"), [0] * 5, "random"),
        (data.assign(parent_id=None), [0] * 5, "random"),
        (data.drop(columns="topic"), [0] * 5, "topic"),
        (data, [0] * 4, "length"),
        (data, [0] * 5, "wrong"),
    ]:
        with np.testing.assert_raises(ValueError):
            parent_permutation(frame, np.ones(5), part, mode=mode, seed=7)


if __name__ == "__main__":
    for name, check in sorted(globals().copy().items()):
        if name.startswith("test_"):
            check()
            print("ok", name)
