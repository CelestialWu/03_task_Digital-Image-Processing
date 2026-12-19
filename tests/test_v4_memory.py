import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from src.v4_memory import ComponentMemory


def proto():
    return np.zeros((1, 9, 384), dtype=float)


def test_unseen_present_component_is_not_a_good_match():
    t = proto(); t[0, 0, 0] = 1
    q = proto(); q[0, 1, 0] = 1
    score, unknown = ComponentMemory().fit(t).score(q)
    assert score[0] == 1 and unknown[0] == 1


def test_missing_query_label_ignored_and_identical_zero():
    t = proto(); t[0, 0, 0] = 1; t[0, 1, 1] = 1
    q = proto(); q[0, 0, 0] = 3
    score, unknown = ComponentMemory().fit(t).score(q)
    assert score[0] == 0 and unknown[0] == 0


def test_reference_permutation_does_not_change_score():
    t = np.concatenate([proto(), proto()])
    t[0, 0, 0] = 1; t[1, 0, 1] = 1
    q = proto(); q[0, 0, :2] = [1, 1]
    a = ComponentMemory().fit(t).score(q)[0]
    b = ComponentMemory().fit(t[::-1]).score(q)[0]
    np.testing.assert_allclose(a, b)


def test_unknown_flag_is_per_image():
    q = np.concatenate([proto(), proto()]); q[1, 3, 0] = 1
    score, unknown = ComponentMemory().fit(proto()).score(q)
    assert score.tolist() == [0, 1] and unknown.tolist() == [0, 1]
