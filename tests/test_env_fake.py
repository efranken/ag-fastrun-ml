import numpy as np
import pytest

from bhop_env.env import BhopEnv
from bhop_env.memory import FakeReader


@pytest.fixture
def env():
    e = BhopEnv(reader=FakeReader())
    yield e
    e.close()


def test_reset_returns_in_space_obs(env):
    obs, info = env.reset()
    assert env.observation_space.contains(obs)


def test_steps_return_in_space_obs_and_finite_reward(env):
    env.reset()
    for _ in range(8):
        action = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        assert env.observation_space.contains(obs)
        assert np.isfinite(reward)
        if terminated or truncated:
            env.reset()
