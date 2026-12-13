# Tests for arm.py. Run them with:   python -m pytest
# pytest finds this file because its name starts with "test_", and runs
# every function in it whose name starts with "test_".

import numpy as np
import pytest

from arm import L1, L2, fk, ik

# A spread of reachable targets: all four quadrants, close to the base,
# close to the maximum reach, and exactly on the outer edge.
REACHABLE_TARGETS = [
    (1.0, 0.8),
    (1.2, 0.3),
    (-0.5, 1.1),
    (-1.0, -0.6),
    (0.4, -1.3),
    (0.25, 0.0),       # near the inner limit |L1 - L2| = 0.2
    (1.79, 0.0),       # near the outer limit L1 + L2 = 1.8
    (L1 + L2, 0.0),    # exactly on the outer edge (arm fully stretched)
]


# parametrize runs this test once for every target in the list.
@pytest.mark.parametrize("x, y", REACHABLE_TARGETS)
def test_fk_of_ik_returns_target(x, y):
    """For every IK solution, FK must bring the hand back to (x, y)."""
    solutions = ik(x, y)
    assert len(solutions) == 2
    for theta1, theta2 in solutions:
        hand_x, hand_y = fk(theta1, theta2)
        # Floats are never exactly equal, so compare with a tolerance.
        assert np.isclose(hand_x, x)
        assert np.isclose(hand_y, y)


def test_two_different_solutions():
    """Inside the workspace, elbow up and elbow down are different poses."""
    (t1_up, t2_up), (t1_down, t2_down) = ik(1.0, 0.8)
    assert t2_up > 0
    assert t2_down < 0
    assert not np.isclose(t1_up, t1_down)


def test_known_solution():
    """fk(0, 90 deg) = (1.0, 0.8), so ik(1.0, 0.8) must contain (0, 90 deg)."""
    theta1, theta2 = ik(1.0, 0.8)[0]  # elbow-up solution
    assert np.isclose(theta1, 0.0)
    assert np.isclose(theta2, np.radians(90))


@pytest.mark.parametrize("x, y", [
    (2.0, 0.0),    # too far: beyond L1 + L2
    (0.0, -5.0),   # far too far
    (0.1, 0.0),    # too close: inside |L1 - L2|
    (0.0, 0.0),    # the base itself
])
def test_unreachable_raises(x, y):
    """Targets outside the workspace must raise a ValueError."""
    with pytest.raises(ValueError):
        ik(x, y)
