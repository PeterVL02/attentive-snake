"""A vector env whose environments step in worker processes, at the same time; it gives exactly what ``SyncVecEnv`` gives.

``[env] workers`` (``factory.make_vec_env``) picks it: 0 keeps ``SyncVecEnv``, N >= 1 splits the
``num_envs`` environments into N contiguous blocks (``worker_blocks``), one block per worker process.
Each step the main process sends every worker its block's actions, then reads the answers in env
order. Each worker steps its environments one after another and resets those that finished, as
``SyncVecEnv`` does. Episode bookkeeping (``EpisodeTracker``) stays in the main process and runs in
env order, so with the same builders and seeds the observations, rewards, flags, finished episodes and
final observations equal ``SyncVecEnv``'s bit for bit (``tests/test_subproc_vec_env.py``).

Workers are started with ``spawn``: a fresh interpreter, nothing inherited from a process that may
already run threads (torch, the ALE). So each builder must be picklable, e.g. a
``functools.partial`` of a module-level function; the worker calls it to build its environment.

Stopping: workers ignore SIGINT and SIGTERM. The app stops a run by signalling its whole process
group (``app.jobs``), and the training process must still be able to finish its update and save. A
worker ends when it is told to (``close``), or when the main process is gone (its pipe closes). ``close``
also runs when the interpreter exits; a worker that does not end within ``CLOSE_TIMEOUT`` seconds is killed.
"""

import multiprocessing
import signal
import traceback
import weakref
from collections.abc import Callable, Sequence
from multiprocessing.connection import Connection
from multiprocessing.process import BaseProcess
from typing import Any

import numpy as np

from attentive_snake.env.action_space import action_space_of
from attentive_snake.env.episodes import EpisodeTracker
from attentive_snake.env.types import EnvStep, EpisodeSummary, SingleEnv, VecEnvStep
from attentive_snake.env.vec_env import env_seed

EnvBuilder = Callable[[], SingleEnv]  # must be picklable: the worker process builds the environment
START_METHOD = "spawn"
CLOSE_TIMEOUT = 5.0  # seconds a worker gets to end after ``close`` before it is killed

_OK, _ERROR = "ok", "error"
_RESET, _STEP, _CLOSE = "reset", "step", "close"


def worker_blocks(num_envs: int, workers: int) -> list[range]:
    """The env indices of each worker: contiguous blocks in env order; the first ``num_envs % workers`` hold one more."""
    if not 1 <= workers <= num_envs:
        raise ValueError(f"workers must be between 1 and the number of environments ({num_envs}), not {workers}.")
    size, extra = divmod(num_envs, workers)
    blocks, start = [], 0
    for w in range(workers):
        stop = start + size + (1 if w < extra else 0)
        blocks.append(range(start, stop))
        start = stop
    return blocks


def _layout(env: SingleEnv) -> tuple[Any, ...]:
    """What every environment of one vector env must agree on, and what the vector env reports of it."""
    return (
        tuple(env.observation_shape),
        env.num_actions,
        action_space_of(env),
        env.history_length,
        env.frame_channels,
        env.action_channels,
    )


def _work(connection: Connection, builders: Sequence[EnvBuilder]) -> None:
    """A worker process: build the environments, then answer ``reset`` and ``step`` until told to close."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the main process decides when to stop (module docstring)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        envs = [build() for build in builders]
        connection.send((_OK, [_layout(env) for env in envs]))
        while True:
            try:
                command, payload = connection.recv()
            except EOFError:  # the main process is gone
                return
            if command == _CLOSE:
                return
            if command == _RESET:
                connection.send((_OK, [env.reset(seed) for env, seed in zip(envs, payload, strict=True)]))
            elif command == _STEP:
                answers: list[tuple[EnvStep, np.ndarray | None]] = []
                for env, action in zip(envs, payload, strict=True):
                    result = env.step(action)
                    following = env.reset() if result.terminated or result.truncated else None
                    answers.append((result, following))
                connection.send((_OK, answers))
            else:
                raise ValueError(f"unknown command {command!r}")
    except Exception:
        try:
            connection.send((_ERROR, traceback.format_exc()))
        except OSError:
            pass
    finally:
        connection.close()


def _shut_down(connections: list[Connection], processes: list[BaseProcess]) -> None:
    """Tell every worker to end, wait for it, kill what is left. Safe to call more than once (``weakref.finalize`` calls it once)."""
    for connection in connections:
        try:
            connection.send((_CLOSE, None))
        except OSError:
            pass
    for process in processes:
        process.join(CLOSE_TIMEOUT)
        if process.is_alive():
            process.kill()
            process.join()
    for connection in connections:
        connection.close()


class SubprocVecEnv:
    """N ``SingleEnv``s stepped in ``workers`` processes at once; same contract and same results as ``SyncVecEnv``.

    ``builders[i]`` builds env ``i`` inside its worker (picklable; see the module docstring). All envs must
    agree on ``observation_shape``, ``num_actions`` and ``action_space``. ``reset(seed)`` gives env ``i`` the
    seed ``env_seed(seed, i)``. Call ``close`` when done (it also runs when the interpreter exits).
    """

    def __init__(self, builders: Sequence[EnvBuilder], workers: int) -> None:
        if not builders:
            raise ValueError("a vector env needs at least one environment.")
        self.num_envs = len(builders)
        self._blocks = worker_blocks(self.num_envs, workers)
        self._connections: list[Connection] = []
        self._processes: list[BaseProcess] = []
        self._close = weakref.finalize(self, _shut_down, self._connections, self._processes)
        context = multiprocessing.get_context(START_METHOD)
        try:
            for w, block in enumerate(self._blocks):
                ours, theirs = context.Pipe()
                process = context.Process(
                    target=_work, args=(theirs, [builders[i] for i in block]), name=f"env-worker-{w}", daemon=True
                )
                self._connections.append(ours)
                self._processes.append(process)
                process.start()
                theirs.close()  # only the worker holds its end: if it dies, ``recv`` here sees EOF
            layouts = [layout for w in range(len(self._blocks)) for layout in self._receive(w)]
        except BaseException:
            self.close()
            raise
        first = layouts[0]
        for layout in layouts[1:]:
            if layout[0] != first[0] or layout[1:3] != first[1:3]:
                self.close()
                raise ValueError("all environments of a vector env must have the same observation shape and actions.")
        (self.observation_shape, self.num_actions, self.action_space, self.history_length, self.frame_channels, self.action_channels) = first
        self.workers = len(self._blocks)
        self._tracker = EpisodeTracker(self.num_envs)
        self._obs = np.zeros((self.num_envs, *self.observation_shape), dtype=np.float32)

    def reset(self, seed: int | None = None) -> np.ndarray:
        self._tracker.reset()
        for w, block in enumerate(self._blocks):
            self._send(w, _RESET, [env_seed(seed, i) for i in block])
        for w, block in enumerate(self._blocks):
            for i, observation in zip(block, self._receive(w), strict=True):
                self._obs[i] = observation
        return self._obs.copy()

    def step(self, actions: np.ndarray) -> VecEnvStep:
        n = self.num_envs
        for w, block in enumerate(self._blocks):  # all workers first, so they step at the same time
            self._send(w, _STEP, [self.action_space.env_action(actions[i]) for i in block])
        rewards = np.zeros(n, dtype=np.float32)
        terminated = np.zeros(n, dtype=bool)
        truncated = np.zeros(n, dtype=bool)
        finished: list[EpisodeSummary] = []
        final_observations: dict[int, np.ndarray] = {}
        for w, block in enumerate(self._blocks):
            for i, (result, following) in zip(block, self._receive(w), strict=True):
                rewards[i] = result.reward
                terminated[i] = result.terminated
                truncated[i] = result.truncated
                summary = self._tracker.update(i, result)
                if summary is not None:
                    finished.append(summary)
                    final_observations[i] = np.array(result.observation, dtype=np.float32)
                    self._obs[i] = following
                else:
                    self._obs[i] = result.observation
        return VecEnvStep(self._obs.copy(), rewards, terminated, truncated, tuple(finished), final_observations)

    def close(self) -> None:
        """End the worker processes (once; later calls do nothing)."""
        self._close()

    def __enter__(self) -> "SubprocVecEnv":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _send(self, worker: int, command: str, payload: Any) -> None:
        try:
            self._connections[worker].send((command, payload))
        except OSError as error:
            raise RuntimeError(f"environment worker {worker} is gone: {error}") from error

    def _receive(self, worker: int) -> Any:
        try:
            status, payload = self._connections[worker].recv()
        except (EOFError, OSError) as error:
            raise RuntimeError(f"environment worker {worker} ended unexpectedly.") from error
        if status == _ERROR:
            raise RuntimeError(f"environment worker {worker} failed:\n{payload}")
        return payload
