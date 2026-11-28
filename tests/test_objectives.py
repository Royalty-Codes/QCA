import numpy as np
import pytest

from src.objectives import (ObjectiveData, majority_vote, score_masks,
                            surrogate_objectives, true_objectives)


@pytest.fixture
def toy():
    P = np.array([[0, 0, 1], [1, 0, 1], [1, 1, 0], [0, 1, 1]])
    return ObjectiveData.from_predictions(P, np.array([0, 1, 1, 0]))


def test_hand_computed(toy):
    np.testing.assert_allclose(toy.err, [0, 0.5, 0.75])
    np.testing.assert_allclose(toy.red, [[1, 0.5, 0.25], [0.5, 1, 0.25], [0.25, 0.25, 1]])
    mask = np.ones(3, dtype=bool)
    np.testing.assert_allclose(true_objectives(mask, toy), [0.25, 1 / 3, 1])
    np.testing.assert_allclose(surrogate_objectives(mask, toy.err, toy.red), [5 / 12, 1 / 3, 1])
    np.testing.assert_array_equal(majority_vote(toy.P, [True, True, False]), [0, 0, 1, 0])
    np.testing.assert_allclose(true_objectives([True, False, False], toy), [0, 0, 1 / 3])
    np.testing.assert_array_equal(true_objectives(np.zeros(3, bool), toy), [1, 1, 1])
    with pytest.raises(ValueError, match="empty"):
        majority_vote(toy.P, np.zeros(3, bool))


@pytest.mark.parametrize("mode", ["true", "surrogate"])
def test_batch_matches_scalar(toy, mode):
    masks = ((np.arange(8)[:, None] >> np.arange(3)) & 1).astype(bool)
    expected = [true_objectives(m, toy) if mode == "true" else
                surrogate_objectives(m, toy.err, toy.red) for m in masks]
    np.testing.assert_allclose(score_masks(masks, toy, mode, batch_size=3), expected)
