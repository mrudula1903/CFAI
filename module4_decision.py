"""
Module 4: Decision Making Agent
Selects the best next action for the robot to maximise
localisation gain (information) while minimising travel cost.
"""

import math
from typing import Dict, List, Tuple, Optional
from module1_formulation import RobotState, GridMap, transition, ACTIONS
from module3_csp import sense


# ─────────────────────────────────────────────
# ENTROPY UTILITY
# ─────────────────────────────────────────────

def entropy(belief: Dict[RobotState, float]) -> float:
    """Shannon entropy of the belief distribution."""
    h = 0.0
    for p in belief.values():
        if p > 0:
            h -= p * math.log2(p)
    return h


# ─────────────────────────────────────────────
# UTILITY FUNCTION
# ─────────────────────────────────────────────

def utility(state: RobotState, belief: Dict[RobotState, float],
            grid_map: GridMap,
            w_info: float = 2.0,
            w_cost: float = 1.0) -> float:
    """
    U(s) = w_info * expected_entropy_reduction - w_cost * action_cost

    Higher utility = more informative move at lower cost.
    """
    current_h = entropy(belief)

    # Simulate taking FORWARD from this state and recompute entropy
    nxt = transition(state, "FORWARD", grid_map)
    if nxt is None:
        return -float("inf")  # blocked

    # Expected new observation at next state
    obs = sense(nxt.x, nxt.y, grid_map)

    # Prune belief to cells consistent with new observation
    new_belief = {
        s: p for s, p in belief.items()
        if sense(s.x, s.y, grid_map) == obs
    }
    total = sum(new_belief.values()) or 1e-9
    new_belief = {s: p / total for s, p in new_belief.items()}

    new_h = entropy(new_belief)
    info_gain = current_h - new_h
    action_cost = 1.0  # cost of moving forward

    return w_info * info_gain - w_cost * action_cost


# ─────────────────────────────────────────────
# DECISION AGENT
# ─────────────────────────────────────────────

class DecisionAgent:
    """
    Greedy one-step lookahead agent.
    At each step: evaluates all actions, picks best by utility.
    Optionally uses Alpha-Beta pruning for adversarial framing
    (treated here as uncertainty about sensor readings).
    """

    def __init__(self, grid_map: GridMap):
        self.grid_map = grid_map

    def best_action(self, state: RobotState,
                    belief: Dict[RobotState, float]) -> Tuple[str, float]:
        """Returns (best_action, utility_score)."""
        scores = {}
        for action in ACTIONS:
            nxt = transition(state, action, self.grid_map)
            if nxt is None:
                continue
            u = utility(nxt, belief, self.grid_map)
            scores[action] = u

        if not scores:
            return "TURN_LEFT", 0.0
        best = max(scores, key=scores.get)
        return best, scores[best]

    def run_episode(self, state: RobotState,
                    belief: Dict[RobotState, float],
                    max_steps: int = 20) -> List[Dict]:
        """
        Run the agent until localised or max_steps reached.
        Returns a log of each step.
        """
        log = []
        for step in range(max_steps):
            h = entropy(belief)
            best_pos = max(belief, key=belief.get)
            confidence = belief[best_pos]

            action, u = self.best_action(state, belief)
            log.append({
                "step": step,
                "state": str(state),
                "entropy": round(h, 4),
                "best_belief": str(best_pos),
                "confidence": round(confidence, 4),
                "action": action,
                "utility": round(u, 4),
            })

            if confidence >= 0.85:
                print(f"[Agent] Localised at step {step}: {best_pos} (conf={confidence:.2%})")
                break

            nxt = transition(state, action, self.grid_map)
            if nxt:
                state = nxt

        return log


# ─────────────────────────────────────────────
# MINIMAX STUB (for adversarial / multi-agent)
# ─────────────────────────────────────────────

def minimax(state: RobotState, depth: int, is_max: bool,
            belief: Dict[RobotState, float],
            grid_map: GridMap,
            alpha: float = -math.inf,
            beta: float = math.inf) -> float:
    """
    Alpha-Beta Minimax.
    MAX player = robot (maximises localisation utility).
    MIN player = environment noise (minimises it).
    Depth-limited for tractability.
    """
    if depth == 0:
        return entropy(belief)  # terminal: lower entropy = better for robot

    if is_max:
        val = -math.inf
        for action in ACTIONS:
            nxt = transition(state, action, grid_map)
            if nxt is None:
                continue
            val = max(val, minimax(nxt, depth - 1, False, belief, grid_map, alpha, beta))
            alpha = max(alpha, val)
            if beta <= alpha:
                break  # β-cutoff
        return val
    else:
        # Min player: assume worst-case sensor noise (no pruning for now)
        val = math.inf
        for action in ACTIONS:
            nxt = transition(state, action, grid_map)
            if nxt is None:
                continue
            val = min(val, minimax(nxt, depth - 1, True, belief, grid_map, alpha, beta))
            beta = min(beta, val)
            if beta <= alpha:
                break  # α-cutoff
        return val


# ─────────────────────────────────────────────
# DEMO
# ─────────────────────────────────────────────

if __name__ == "__main__":
    from module5_uncertainty import MarkovLocaliser

    raw_grid = [
        [0, 0, 0, 0, 1],
        [0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0],
        [1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0],
    ]
    env = GridMap(raw_grid)
    localiser = MarkovLocaliser(env)
    belief = localiser.belief  # uniform prior

    agent = DecisionAgent(env)
    start = RobotState(0, 0, 90)
    log = agent.run_episode(start, belief, max_steps=10)

    print("\n=== Episode Log ===")
    for entry in log:
        print(f"  Step {entry['step']:2d} | {entry['state']} | "
              f"H={entry['entropy']:.3f} | conf={entry['confidence']:.2%} | "
              f"→ {entry['action']} (U={entry['utility']:.3f})")
