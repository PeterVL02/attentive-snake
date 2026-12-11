"""What a game with several players (seats) needs from ``[env]``, checked from the config alone (no env is built).

Self-play training (``GameSpec.make_match``) fills the parallel environments with whole
matches, one slot per seat, so ``env.num_envs`` must be a multiple of the game's ``seats``.
Those matches also step in the training process only, so ``env.workers`` must be 0 for such a game.
``ExperimentConfig`` refuses anything else when it is built, so the app answers 422 and the
CLI stops before training starts.
"""

from attentive_snake.games.registry import get_game


def seat_problems(game_name: str, num_envs: int) -> list[str]:
    """Plain-language reasons why ``num_envs`` cannot hold whole matches of the game (empty if it can)."""
    game = get_game(game_name)
    if num_envs % game.seats == 0:
        return []
    return [
        f"{game.title} is played by {game.seats} players and trains by self-play: every match fills {game.seats} of the "
        f"parallel games (one per player), so env.num_envs must be a multiple of {game.seats}, not {num_envs}."
    ]


def require_whole_matches(game_name: str, num_envs: int) -> None:
    """``ValueError`` naming every problem of ``seat_problems``."""
    problems = seat_problems(game_name, num_envs)
    if problems:
        raise ValueError(" ".join(problems))


def worker_problems(game_name: str, workers: int) -> list[str]:
    """Plain-language reasons why the game cannot step in worker processes (``env.workers``; empty if it can).

    Self-play matches step in the training process only (``MatchVecEnv``); ``SubprocVecEnv`` holds single-player games.
    """
    game = get_game(game_name)
    if workers == 0 or game.make_match is None:
        return []
    return [
        f"{game.title} trains by self-play, whose matches step in the training process only: env.workers must be 0, "
        f"not {workers}."
    ]


def require_in_process_matches(game_name: str, workers: int) -> None:
    """``ValueError`` naming every problem of ``worker_problems``."""
    problems = worker_problems(game_name, workers)
    if problems:
        raise ValueError(" ".join(problems))
