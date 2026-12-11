"""Seed sweeps: one config queued with N training seeds, and the mean and spread of their final evaluations.

A sweep of run ``name`` with ``N`` seeds is ``N`` new runs ``name-s1`` … ``name-sN``, identical
but for ``train.seed`` (the form's seed, then the next ``N - 1`` integers). They wait in the
training queue and start as it allows (one at a time with ``max_parallel = 1``).

Compare finds them again by name: selected runs ``<stem>-s<k>`` with the same stem whose configs
differ only in ``SEED_ONLY_FIELDS`` form a seed group, summarised by ``seed_groups``.
"""

import copy
import json
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

from attentive_snake.app import launch_request
from attentive_snake.app.launch_request import LaunchRequest

MAX_SEEDS = 10
SEED_NAME = re.compile(r"^(?P<stem>.+)-s(?P<index>[1-9][0-9]*)$")
# Fields a seed group's configs may differ in: the seed itself, and two that do not change what is learned.
SEED_ONLY_FIELDS = frozenset({("train", "seed"), ("train", "checkpoint_dir"), ("train", "keep_checkpoints")})


def seed_run_name(name: str, index: int) -> str:
    """The name of the ``index``-th run (from 1) of a sweep called ``name``."""
    return f"{name}-s{index}"


def sweep_requests(
    game: str, name: str, tables: Mapping[str, Mapping[str, Any]], first_seed: int, seeds: int, description: str | None = None
) -> list[LaunchRequest]:
    """``seeds`` new-run requests ``name-s1`` … with ``train.seed`` = ``first_seed``, ``first_seed + 1``, …"""
    if not 1 <= seeds <= MAX_SEEDS:
        raise ValueError(f"seeds must be between 1 and {MAX_SEEDS}, got {seeds}.")
    requests = []
    for index in range(1, seeds + 1):
        config = copy.deepcopy({section: dict(table) for section, table in tables.items()})
        config.setdefault("train", {})["seed"] = first_seed + index - 1
        requests.append(launch_request.new_run(game, seed_run_name(name, index), config, description))
    return requests


def final_evaluation(evaluations: Sequence[Mapping[str, Any]]) -> Mapping[str, Any] | None:
    """The training-time evaluation at the most env steps (the last one recorded on a tie); ``None`` if there is none."""
    final = None
    for evaluation in evaluations:
        if evaluation.get("source") == "training" and (final is None or evaluation["env_steps"] >= final["env_steps"]):
            final = evaluation
    return final


def seed_groups(runs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The seed groups among ``runs`` (compare entries: ``name``, ``config``, ``evaluations``, ``status``).

    A group is two or more runs ``<stem>-s<k>`` with one stem and configs equal outside
    ``SEED_ONLY_FIELDS``; a run of that stem with another config is left out of it (two such
    sets of runs make two groups of the same name), and a run whose config is unreadable never
    joins one. Groups come in the order of their first run in ``runs``. Each group is
    ``{"name": stem, "runs": [{"name", "seed", "state", "env_steps", "statistics"}], "statistics":
    {key: {"mean", "std", "n"}}}``: ``runs`` in index order, each with its final training-time
    evaluation (``env_steps`` / ``statistics`` ``None`` if it has none yet), and per statistic the
    mean and sample standard deviation (``None`` below two values) over the ``n`` runs that have a
    number for it.
    """
    candidates: dict[tuple[str, str], list[tuple[int, Mapping[str, Any]]]] = {}
    for run in runs:
        match = SEED_NAME.match(run["name"])
        if match and run.get("config") is not None:
            key = (match["stem"], _config_without_seed(run["config"]))
            candidates.setdefault(key, []).append((int(match["index"]), run))
    return [
        _group(stem, [run for _, run in sorted(members, key=lambda member: member[0])])
        for (stem, _), members in candidates.items()
        if len(members) >= 2
    ]


def _config_without_seed(tables: Mapping[str, Mapping[str, Any]]) -> str:
    """The config outside ``SEED_ONLY_FIELDS`` as canonical JSON: equal strings for configs that differ only there."""
    kept = {
        section: {field: value for field, value in table.items() if (section, field) not in SEED_ONLY_FIELDS}
        for section, table in tables.items()
    }
    return json.dumps(kept, sort_keys=True, default=str)


def _group(stem: str, runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    rows = []
    for run in runs:
        final = final_evaluation(run["evaluations"])
        rows.append({
            "name": run["name"],
            "seed": run["config"]["train"]["seed"],
            "state": run["status"]["state"],
            "env_steps": None if final is None else final["env_steps"],
            "statistics": None if final is None else dict(final["statistics"]),
        })
    keys = dict.fromkeys(key for row in rows if row["statistics"] for key in row["statistics"])
    statistics = {}
    for key in keys:
        values = [row["statistics"][key] for row in rows if row["statistics"] and _number(row["statistics"].get(key))]
        statistics[key] = {"mean": _mean(values), "std": _sample_std(values), "n": len(values)}
    return {"name": stem, "runs": rows, "statistics": statistics}


def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _sample_std(values: Sequence[float]) -> float | None:
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) - 1))
