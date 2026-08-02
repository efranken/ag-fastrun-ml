import numpy as np
import pytest

from bhop_env.config import TRACK_FINISH, TRACK_START
from bhop_env.state import N_OBS, OBSERVATION_SPACE, PlayerState, encode_observation, progress


def _neutral_state(**overrides) -> PlayerState:
    base = dict(
        pos_x=0.0, pos_y=0.0, pos_z=0.0,
        vel_x=0.0, vel_y=0.0, vel_z=0.0,
        yaw_deg=0.0, pitch_deg=0.0, on_ground=True,
    )
    base.update(overrides)
    return PlayerState(**base)


def test_encode_observation_shape_and_space():
    obs = encode_observation(_neutral_state())
    assert obs.shape == (N_OBS,)
    assert obs.dtype == np.float32
    assert OBSERVATION_SPACE.contains(obs)


def test_progress_zero_at_start_and_one_at_finish():
    start_state = _neutral_state(pos_x=TRACK_START[0], pos_y=TRACK_START[1], pos_z=TRACK_START[2])
    finish_state = _neutral_state(pos_x=TRACK_FINISH[0], pos_y=TRACK_FINISH[1], pos_z=TRACK_FINISH[2])

    assert progress(start_state) == pytest.approx(0.0, abs=1e-6)
    assert progress(finish_state) == pytest.approx(1.0, abs=1e-6)


def test_progress_clamped_outside_track_bounds():
    axis = TRACK_FINISH - TRACK_START
    past_finish = TRACK_FINISH + axis  # one full track-length past the finish
    state = _neutral_state(pos_x=past_finish[0], pos_y=past_finish[1], pos_z=past_finish[2])
    assert progress(state) == pytest.approx(1.0)


def test_on_ground_flag_reflected_in_observation():
    grounded = encode_observation(_neutral_state(on_ground=True))
    airborne = encode_observation(_neutral_state(on_ground=False))
    on_ground_dim = 4
    assert grounded[on_ground_dim] == 1.0
    assert airborne[on_ground_dim] == 0.0


def test_yaw_encoded_wrap_safe_via_sin_cos():
    obs_0 = encode_observation(_neutral_state(yaw_deg=0.0))
    obs_360 = encode_observation(_neutral_state(yaw_deg=360.0))
    sin_yaw_dim, cos_yaw_dim = 5, 6
    assert obs_0[sin_yaw_dim] == pytest.approx(obs_360[sin_yaw_dim], abs=1e-5)
    assert obs_0[cos_yaw_dim] == pytest.approx(obs_360[cos_yaw_dim], abs=1e-5)
