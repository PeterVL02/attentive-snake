"""Why PPO does not learn Boxing (#59, README): under random play no state is worth much, near or far.

Reads the boxers' positions from the console's memory (RAM bytes 32/33 = x and 34/35 = y of the player and the
console's boxer, as in AtariARI) and checks that the mean reward of the next 8 steps is about zero whether the
boxers are close or apart, although points are scored more often when they are close.
"""

import numpy as np
import pytest

from attentive_snake.games.atari.config import AtariRules
from attentive_snake.games.atari.emulator import make_emulator

STEPS, FRAMES, WINDOW, NEAR = 6000, 4, 8, 30


@pytest.mark.slow
def test_random_boxing_states_are_worth_about_zero_near_and_far():
    rules = AtariRules(title="boxing")
    emulator = make_emulator(rules)
    emulator.reset(seed=0)
    ale, actions = emulator.ale, emulator.ale.getLegalActionSet()
    rng = np.random.default_rng(0)
    near, rewards = np.zeros(STEPS, bool), np.zeros(STEPS)
    for t in range(STEPS):
        ram = ale.getRAM().astype(int)
        near[t] = abs(ram[32] - ram[33]) < NEAR and abs(ram[34] - ram[35]) < NEAR
        action = actions[rng.integers(len(actions))]
        rewards[t] = sum(ale.act(action) for _ in range(FRAMES))
        if ale.game_over():
            emulator.reset(seed=t)
    coming = np.convolve(rewards, np.ones(WINDOW), mode="full")[WINDOW - 1 :][:STEPS]  # reward of steps t .. t+7
    assert 0.2 < near.mean() < 0.8  # both cases are common
    assert np.mean(coming[near] != 0) > 1.5 * np.mean(coming[~near] != 0)  # closeness matters for scoring ...
    assert abs(coming[near].mean()) < 0.15 and abs(coming[~near].mean()) < 0.15  # ... but not for its expected sign
