import numpy as np
import pytest

from bhop_env.actions import (
    ACT_JUMP,
    ACT_STRAFE,
    ACT_YAW,
    ACTION_SPACE,
    N_ACT,
    decode_action,
    encode_action,
    shortest_angle_delta,
)
from bhop_env.config import MAX_YAW_RATE_DEG, STRAFE_DEADZONE


def test_decode_action_yaw_scales_to_max_rate():
    action = np.zeros(N_ACT, dtype=np.float32)
    action[ACT_YAW] = 1.0
    assert decode_action(action).yaw_delta_deg == pytest.approx(MAX_YAW_RATE_DEG)

    action[ACT_YAW] = -1.0
    assert decode_action(action).yaw_delta_deg == pytest.approx(-MAX_YAW_RATE_DEG)


def test_decode_action_strafe_deadzone():
    action = np.zeros(N_ACT, dtype=np.float32)

    action[ACT_STRAFE] = STRAFE_DEADZONE / 2
    gi = decode_action(action)
    assert not gi.move_left and not gi.move_right

    action[ACT_STRAFE] = STRAFE_DEADZONE + 0.01
    gi = decode_action(action)
    assert gi.move_right and not gi.move_left

    action[ACT_STRAFE] = -(STRAFE_DEADZONE + 0.01)
    gi = decode_action(action)
    assert gi.move_left and not gi.move_right


def test_decode_action_jump_threshold():
    action = np.zeros(N_ACT, dtype=np.float32)
    action[ACT_JUMP] = 0.01
    assert decode_action(action).jump

    action[ACT_JUMP] = -0.01
    assert not decode_action(action).jump


@pytest.mark.parametrize(
    "yaw_delta_deg,in_left,in_right,in_jump",
    [
        (0.0, False, False, False),
        (MAX_YAW_RATE_DEG, False, False, True),
        (-MAX_YAW_RATE_DEG, True, False, False),
        (MAX_YAW_RATE_DEG / 2, False, True, True),
    ],
)
def test_encode_decode_round_trip(yaw_delta_deg, in_left, in_right, in_jump):
    encoded = encode_action(yaw_delta_deg, in_left, in_right, in_jump)
    assert ACTION_SPACE.contains(encoded)

    decoded = decode_action(encoded)
    assert decoded.yaw_delta_deg == pytest.approx(yaw_delta_deg, abs=1e-4)
    assert decoded.move_left == in_left
    assert decoded.move_right == in_right
    assert decoded.jump == in_jump


@pytest.mark.parametrize(
    "a_deg,b_deg,expected",
    [
        (0.0, 90.0, 90.0),
        (90.0, 0.0, -90.0),
        (350.0, 10.0, 20.0),
        (10.0, 350.0, -20.0),
        (0.0, 180.0, -180.0),
        (0.0, 0.0, 0.0),
    ],
)
def test_shortest_angle_delta_wraps_correctly(a_deg, b_deg, expected):
    assert shortest_angle_delta(a_deg, b_deg) == pytest.approx(expected)


def test_shortest_angle_delta_range():
    for a, b in [(0.0, 720.0), (-450.0, 30.0), (1000.0, -1000.0)]:
        d = shortest_angle_delta(a, b)
        assert -180.0 <= d < 180.0
