"""``[env] workers``: the games step in worker processes (``SubprocVecEnv``) and give exactly what ``SyncVecEnv`` gives."""

import dataclasses
import functools

import numpy as np
import pytest

from attentive_snake.config import EnvConfig, ExperimentConfig
from attentive_snake.env.subproc_vec_env import SubprocVecEnv, worker_blocks
from attentive_snake.env.vec_env import SyncVecEnv
from attentive_snake.factory import close_vec_env, make_env, make_vec_env
from attentive_snake.games.atari.config import AtariRules
from attentive_snake.games.lunar_lander.config import LanderRules
from attentive_snake.games.minatar.config import MinAtarRules
from attentive_snake.games.snake.config import SnakeConfig
from attentive_snake.models.config import ModelConfig
from attentive_snake.training import TrainConfig

# Small boards and short limits, so episodes end (and truncate) many times in a few hundred steps.
SNAKE = ExperimentConfig(
    game_name="snake",
    game=SnakeConfig(width=5, height=5, max_steps_without_food=12),
    train=TrainConfig(seed=7),
    env=EnvConfig(num_envs=5, history_length=2, history_actions=True),
)
MINATAR = ExperimentConfig(
    game_name="minatar",
    game=MinAtarRules(max_episode_steps=40),
    model=ModelConfig(kind="cnn"),
    train=TrainConfig(seed=3),
    env=EnvConfig(num_envs=4, history_length=2),
)
ATARI = ExperimentConfig(
    game_name="atari",
    game=AtariRules(max_episode_steps=30),  # sticky actions on: each env's own random stream must travel with it
    model=ModelConfig(kind="cnn"),
    train=TrainConfig(seed=5),
    env=EnvConfig(num_envs=3, history_length=2),
)
LANDER = ExperimentConfig(
    game_name="lunar_lander",
    game=LanderRules(max_episode_steps=25, continuous=True),
    train=TrainConfig(seed=11),
    env=EnvConfig(num_envs=3),
)


def with_workers(config: ExperimentConfig, workers: int) -> ExperimentConfig:
    return dataclasses.replace(config, env=dataclasses.replace(config.env, workers=workers))


def random_actions(env, rng: np.random.Generator) -> np.ndarray:
    if env.action_space.continuous:
        return rng.uniform(-1.5, 1.5, size=(env.num_envs, env.num_actions)).astype(np.float32)  # beyond the bounds: clipped
    return rng.integers(0, env.num_actions, size=env.num_envs)


def assert_same_step(expected, actual) -> None:
    np.testing.assert_array_equal(actual.observations, expected.observations)
    assert actual.observations.dtype == expected.observations.dtype
    np.testing.assert_array_equal(actual.rewards, expected.rewards)
    np.testing.assert_array_equal(actual.terminated, expected.terminated)
    np.testing.assert_array_equal(actual.truncated, expected.truncated)
    assert actual.finished_episodes == expected.finished_episodes
    assert set(actual.final_observations) == set(expected.final_observations)
    for i, observation in expected.final_observations.items():
        np.testing.assert_array_equal(actual.final_observations[i], observation)


def run_both(config: ExperimentConfig, workers: int, steps: int) -> tuple[int, int]:
    """Step ``SyncVecEnv`` and ``SubprocVecEnv`` of ``config`` with the same seeded actions; (episodes ended, truncated)."""
    sync = make_vec_env(config)
    subproc = make_vec_env(with_workers(config, workers))
    assert isinstance(sync, SyncVecEnv) and isinstance(subproc, SubprocVecEnv)
    try:
        for attribute in ("num_envs", "observation_shape", "num_actions", "action_space", "history_length", "frame_channels", "action_channels"):
            assert getattr(subproc, attribute) == getattr(sync, attribute), attribute
        rng = np.random.default_rng(0)
        ended = truncated = 0
        for seed in (config.train.seed, config.train.seed + 1):  # a second reset mid-way, with another seed
            np.testing.assert_array_equal(subproc.reset(seed), sync.reset(seed))
            for _ in range(steps):
                actions = random_actions(sync, rng)
                expected, actual = sync.step(actions.copy()), subproc.step(actions.copy())
                assert_same_step(expected, actual)
                ended += len(expected.finished_episodes)
                truncated += int(expected.truncated.sum())
        return ended, truncated
    finally:
        close_vec_env(subproc)


# --------------------------------------------------------------------------- same trajectories as SyncVecEnv


@pytest.mark.parametrize("workers", [1, 2, 5])
def test_snake_trajectories_equal_the_single_process_ones(workers):
    ended, _ = run_both(SNAKE, workers, steps=150)
    assert ended > 20  # many auto-resets and final observations were compared


def test_minatar_trajectories_equal_the_single_process_ones():
    ended, _ = run_both(MINATAR, workers=2, steps=60)
    assert ended > 0


def test_atari_trajectories_equal_the_single_process_ones():
    ended, truncated = run_both(ATARI, workers=2, steps=40)
    assert ended > 0 and truncated > 0  # 30-step games: every one is cut short, so the truncation path is compared


def test_continuous_lunar_lander_trajectories_equal_the_single_process_ones():
    ended, _ = run_both(LANDER, workers=2, steps=40)
    assert ended > 0


# --------------------------------------------------------------------------- the setting


def test_workers_zero_is_the_default_and_keeps_the_single_process_env():
    assert EnvConfig().workers == 0
    assert isinstance(make_vec_env(SNAKE), SyncVecEnv)


def test_workers_must_be_between_zero_and_num_envs():
    EnvConfig(num_envs=4, workers=4)
    for workers in (-1, 5):
        with pytest.raises(ValueError, match="workers must be between 0 and num_envs"):
            EnvConfig(num_envs=4, workers=workers)


def test_self_play_refuses_workers():
    versus = functools.partial(ExperimentConfig, game_name="atari_versus", model=ModelConfig(kind="cnn"))
    versus(env=EnvConfig(num_envs=2, workers=0))
    with pytest.raises(ValueError, match="self-play.*env.workers must be 0"):
        versus(env=EnvConfig(num_envs=2, workers=1))


def test_worker_blocks_are_contiguous_and_even():
    assert worker_blocks(5, 2) == [range(0, 3), range(3, 5)]
    assert worker_blocks(8, 4) == [range(0, 2), range(2, 4), range(4, 6), range(6, 8)]
    assert worker_blocks(3, 3) == [range(0, 1), range(1, 2), range(2, 3)]
    with pytest.raises(ValueError):
        worker_blocks(3, 4)


# --------------------------------------------------------------------------- the worker processes


def test_close_ends_the_workers_once():
    env = make_vec_env(with_workers(SNAKE, 2))
    processes = list(env._processes)
    assert all(process.is_alive() for process in processes)
    env.close()
    env.close()
    assert not any(process.is_alive() for process in processes)
    with pytest.raises(RuntimeError, match="gone"):
        env.reset(0)


def test_a_failing_builder_is_reported_with_its_traceback():
    with pytest.raises(RuntimeError, match="(?s)failed.*ValueError"):
        SubprocVecEnv([functools.partial(int, "not a number")] * 2, workers=2)


def test_envs_that_disagree_on_the_observation_are_refused():
    other = ExperimentConfig(game_name="snake", game=SnakeConfig(width=6, height=5))
    with pytest.raises(ValueError, match="same observation shape"):
        SubprocVecEnv([functools.partial(make_env, SNAKE, 1), functools.partial(make_env, other, 2)], workers=2)
