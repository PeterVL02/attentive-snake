"""Building environments, the policy and the trainer from an ``ExperimentConfig``, for any game and algorithm.

The game (``config.game_name``) provides one ``GameEnv``; history, action channels and
vectorisation are added here generically. A game with several seats trains by self-play on
its matches instead (``GameSpec.make_match``, ``MatchVecEnv``); evaluating and watching use its
``GameEnv`` (the model against the game's fixed opponent) like every other game's. The
policy's input layout and action count come from the environment, so build the environment
first and pass it to ``make_policy``.
"""

import functools
from collections.abc import Sequence
from typing import Protocol

from torch import nn

from attentive_snake.config import ExperimentConfig
from attentive_snake.env.action_space import action_space_of
from attentive_snake.env.history_env import HistoryEnv
from attentive_snake.env.match_vec_env import MatchVecEnv
from attentive_snake.env.subproc_vec_env import SubprocVecEnv
from attentive_snake.env.types import GameEnv, VecEnv
from attentive_snake.env.vec_env import SyncVecEnv, env_seed
from attentive_snake.games.registry import get_game
from attentive_snake.models.registry import build_policy
from attentive_snake.observation_spec import ObservationSpec
from attentive_snake.training.algorithms import get_algorithm
from attentive_snake.training.build import build_trainer
from attentive_snake.training.hooks import UpdateHook
from attentive_snake.training.metrics import MetricsLogger
from attentive_snake.training.trainer import Trainer


class EnvSpec(Protocol):
    """What the policy needs to know about an environment (``HistoryEnv`` and ``SyncVecEnv`` both qualify;
    ``action_space`` may be missing, meaning ``DiscreteActions(num_actions)``)."""

    observation_shape: tuple[int, ...]
    num_actions: int
    history_length: int
    action_channels: int


def make_game_env(config: ExperimentConfig, seed: int | None = None) -> GameEnv:
    """The game's own environment (one frame per observation) with the experiment's rules and reward."""
    return get_game(config.game_name).make_env(config.game, config.reward, seed)


def make_env(config: ExperimentConfig, seed: int | None = None) -> HistoryEnv:
    """A single environment as the policy sees it (history and action channels per ``[env]``), e.g. for watching."""
    return HistoryEnv(make_game_env(config, seed), config.env.history_length, config.env.history_actions)


def make_vec_env(config: ExperimentConfig) -> VecEnv:
    """The training environments, ``config.env.num_envs`` of them, seeded from ``config.train.seed``
    (self-play matches for a game with several seats: ``make_self_play_env``).

    ``config.env.workers`` 0 steps them in this process (``SyncVecEnv``); N >= 1 in N worker processes
    (``SubprocVecEnv``, same results; close it when done: ``close_vec_env``).
    """
    if get_game(config.game_name).make_match is not None:
        return make_self_play_env(config)
    seed = config.train.seed
    builders = [functools.partial(make_env, config, env_seed(seed, i)) for i in range(config.env.num_envs)]
    if config.env.workers == 0:
        return SyncVecEnv([build() for build in builders])
    return SubprocVecEnv(builders, config.env.workers)


def close_vec_env(env: VecEnv) -> None:
    """End what ``env`` started (the worker processes of a ``SubprocVecEnv``); nothing for the others."""
    close = getattr(env, "close", None)
    if close is not None:
        close()


def make_self_play_env(config: ExperimentConfig) -> MatchVecEnv:
    """``config.env.num_envs / seats`` matches of the game, one slot per seat, seeded from ``config.train.seed``."""
    game, seed = get_game(config.game_name), config.train.seed
    matches = [game.make_match(config.game, config.reward, env_seed(seed, i)) for i in range(config.env.num_envs // game.seats)]
    return MatchVecEnv(matches, config.env.history_length, config.env.history_actions)


def observation_spec(config: ExperimentConfig, env: EnvSpec) -> ObservationSpec:
    """The input layout of ``env`` for an experiment of ``config``'s game."""
    return ObservationSpec(
        kind=get_game(config.game_name).observation_kind,
        shape=tuple(env.observation_shape),
        history_length=env.history_length,
        action_channels=env.action_channels,
    )


def make_policy(config: ExperimentConfig, env: EnvSpec) -> nn.Module:
    """The policy of ``[model]`` with the head its algorithm trains with these settings on ``env``'s actions (``Algorithm.head_for``), reading observations as those settings say."""
    algorithm = get_algorithm(config.train.algorithm)
    head = algorithm.head_for(config.algorithm_settings, action_space_of(env).continuous)
    policy = build_policy(config.model, observation_spec(config, env), env.num_actions, head)
    if algorithm.normalizes_observations(config.algorithm_settings):
        policy.normalize_observations()
    return policy


def make_trainer(
    config: ExperimentConfig,
    policy: nn.Module,
    env: VecEnv,
    logger: MetricsLogger | None = None,
    hooks: Sequence[UpdateHook] = (),
) -> Trainer:
    """The trainer of ``config.train.algorithm`` with the algorithm's section (see ``training.build.build_trainer``)."""
    return build_trainer(policy, env, config.train, config.algorithm_settings, logger, hooks)
