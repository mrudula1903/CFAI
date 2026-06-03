"""
Module 5: Reasoning Under Uncertainty
Bayesian belief update + Markov localisation (HMM-style).
Core of the Mobile Robot Localisation project.
"""

import random
from typing import Dict, List, Tuple
from module1_formulation import RobotState, GridMap, transition, ACTIONS
from module3_csp import sense


# ─────────────────────────────────────────────
# SENSOR MODEL  P(obs | state)
# ─────────────────────────────────────────────

SENSOR_NOISE = 0.1  # probability of reading ±1 off per direction

def sensor_prob(observation: Dict[str, int],
                state: RobotState,
                grid_map: GridMap) -> float:
    """
    P(observation | state) using a simple Gaussian-like noise model.
    Exact match → high probability; each unit off reduces it.
    """
    predicted = sense(state.x, state.y, grid_map)
    prob = 1.0
    for d in observation:
        diff = abs(predicted[d] - observation[d])
        prob *= (1 - SENSOR_NOISE) if diff == 0 else (SENSOR_NOISE ** diff)
    return prob


# ─────────────────────────────────────────────
# MOTION MODEL  P(s' | s, action)
# ─────────────────────────────────────────────

MOTION_NOISE = 0.1  # prob of staying in place despite FORWARD

def motion_prob(prev: RobotState, action: str,
                nxt: RobotState, grid_map: GridMap) -> float:
    """
    P(nxt | prev, action).
    With MOTION_NOISE probability, robot stays put.
    """
    intended = transition(prev, action, grid_map)
    if intended == nxt:
        return 1 - MOTION_NOISE
    if nxt == prev:
        return MOTION_NOISE
    return 0.0


# ─────────────────────────────────────────────
# MARKOV LOCALISER  (Discrete Bayes Filter)
# ─────────────────────────────────────────────

class MarkovLocaliser:
    """
    Implements the Bayes Filter for grid-based localisation.

    Belief: b(s) = P(state = s | all observations so far)

    Two steps each cycle:
    1. Prediction  : b'(s') = Σ_s P(s'|s,a) * b(s)   [motion update]
    2. Correction  : b(s')  ∝ P(obs|s') * b'(s')      [sensor update]
    """

    def __init__(self, grid_map: GridMap):
        self.grid_map = grid_map
        self.headings = [0, 90, 180, 270]
        # Uniform prior over all (free cell, heading) combinations
        all_states = [
            RobotState(x, y, h)
            for (x, y) in grid_map.free_cells()
            for h in self.headings
        ]
        n = len(all_states)
        self.belief: Dict[RobotState, float] = {s: 1.0 / n for s in all_states}

    # ── Prediction step ──────────────────────

    def predict(self, action: str):
        """Apply motion model: spread belief according to action."""
        new_belief: Dict[RobotState, float] = {s: 0.0 for s in self.belief}
        for prev, p in self.belief.items():
            if p == 0:
                continue
            for nxt in self.belief:
                mp = motion_prob(prev, action, nxt, self.grid_map)
                if mp > 0:
                    new_belief[nxt] += mp * p
        self._normalise(new_belief)
        self.belief = new_belief

    # ── Correction step ───────────────────────

    def update(self, observation: Dict[str, int]):
        """Apply sensor model: weight belief by observation likelihood."""
        for s in self.belief:
            self.belief[s] *= sensor_prob(observation, s, self.grid_map)
        self._normalise(self.belief)

    # ── Full Bayes filter step ────────────────

    def step(self, action: str, observation: Dict[str, int]):
        self.predict(action)
        self.update(observation)

    # ── Most likely state ─────────────────────

    def estimate(self) -> Tuple[RobotState, float]:
        best = max(self.belief, key=self.belief.get)
        return best, self.belief[best]

    # ── Bayesian update (direct) ──────────────

    def bayesian_update(self, observation: Dict[str, int]):
        """
        Standalone Bayesian update (no motion).
        Posterior ∝ Likelihood × Prior
        """
        self.update(observation)

    def _normalise(self, d: Dict):
        total = sum(d.values())
        if total > 0:
            for k in d:
                d[k] /= total


# ─────────────────────────────────────────────
# SIMULATION HELPERS
# ─────────────────────────────────────────────

def simulate_noisy_obs(true_state: RobotState,
                       grid_map: GridMap,
                       noise: int = 0) -> Dict[str, int]:
    """Return sensor reading with optional integer noise."""
    obs = sense(true_state.x, true_state.y, grid_map)
    if noise > 0:
        obs = {d: max(0, v + random.randint(-noise, noise))
               for d, v in obs.items()}
    return obs


# ─────────────────────────────────────────────
# DEMO
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import math

    raw_grid = [
        [0, 0, 0, 0, 1],
        [0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0],
        [1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0],
    ]
    env = GridMap(raw_grid)
    localiser = MarkovLocaliser(env)

    true_state = RobotState(2, 2, 90)
    print(f"True robot state: {true_state}")
    print(f"Prior belief size: {len(localiser.belief)} states\n")

    steps = [
        ("FORWARD", simulate_noisy_obs(RobotState(3, 2, 90), env)),
        ("TURN_LEFT", simulate_noisy_obs(RobotState(3, 2, 0), env)),
        ("FORWARD", simulate_noisy_obs(RobotState(3, 1, 0), env)),
    ]

    for i, (action, obs) in enumerate(steps):
        localiser.step(action, obs)
        est, conf = localiser.estimate()
        h = -sum(p * math.log2(p) for p in localiser.belief.values() if p > 0)
        print(f"Step {i+1}: action={action:12s} | est={est} | conf={conf:.2%} | entropy={h:.3f}")

    print("\n=== Bayesian Update Demo ===")
    localiser2 = MarkovLocaliser(env)
    obs = simulate_noisy_obs(true_state, env)
    print(f"Observation: {obs}")
    localiser2.bayesian_update(obs)
    est, conf = localiser2.estimate()
    print(f"After one Bayesian update: {est} (conf={conf:.2%})")
