import math

import numpy as np
import pytest

import bhop_env.demo_to_transitions as d2t
from bhop_env.actions import ACTION_SPACE
from bhop_env.config import IN_JUMP, IN_MOVELEFT, IN_MOVERIGHT
from bhop_env.state import OBSERVATION_SPACE, PlayerState


def _synthetic_frames(_path):
    for i in range(120):
        speed = 300 + i * 12
        yaw = (i * 4.0) % 360
        vx = speed * math.cos(math.radians(yaw))
        vy = speed * math.sin(math.radians(yaw))
        on_ground = (i % 6 == 0)
        state = PlayerState(
            pos_x=i * 20, pos_y=math.sin(i / 5) * 30, pos_z=0,
            vel_x=vx, vel_y=vy, vel_z=(200 if on_ground else -50),
            yaw_deg=yaw, pitch_deg=0, on_ground=on_ground,
        )
        buttons = IN_JUMP if on_ground else 0
        buttons |= IN_MOVELEFT if (i // 6) % 2 == 0 else IN_MOVERIGHT
        yield d2t.DemoFrame(state=state, yaw_deg=yaw, buttons=buttons)


@pytest.fixture
def synthetic_trajectory(monkeypatch):
    monkeypatch.setattr(d2t, "iter_demo_frames", _synthetic_frames)
    return d2t.demo_to_trajectory("synthetic.dem")


def test_trajectory_length_invariant(synthetic_trajectory):
    assert len(synthetic_trajectory.obs) == len(synthetic_trajectory.acts) + 1


def test_trajectory_has_no_nan(synthetic_trajectory):
    obs = np.asarray(synthetic_trajectory.obs)
    acts = np.asarray(synthetic_trajectory.acts)
    assert not np.isnan(obs).any()
    assert not np.isnan(acts).any()


def test_trajectory_obs_and_acts_in_space(synthetic_trajectory):
    obs = np.asarray(synthetic_trajectory.obs, dtype=np.float32)
    acts = np.asarray(synthetic_trajectory.acts, dtype=np.float32)

    # Dims 7-8 (track progress, lateral offset) project onto the REAL
    # TRACK_START/TRACK_FINISH line; this fixture's positions aren't meant
    # to model that track, so only dims 0-6 are checked here.
    position_independent = obs[:, :7]
    low, high = OBSERVATION_SPACE.low[:7], OBSERVATION_SPACE.high[:7]
    assert np.all(position_independent >= low) and np.all(position_independent <= high)

    assert all(ACTION_SPACE.contains(a) for a in acts)


def test_demo_to_trajectory_rejects_too_few_frames(monkeypatch):
    monkeypatch.setattr(d2t, "iter_demo_frames", lambda _path: iter(()))
    with pytest.raises(ValueError):
        d2t.demo_to_trajectory("too_short.dem")
