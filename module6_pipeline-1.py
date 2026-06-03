"""
Module 6: Integrated AI Pipeline
Combines all five modules into a complete localisation system.

Flow: Start → Search → CSP Filter → Decision → Bayes Update → Goal
"""

import random
import math
from module1_formulation import RobotState, GridMap, transition, goal_test, ACTIONS
from module2_search import astar
from module3_csp import LocalisationCSP, sense
from module4_decision import DecisionAgent
from module5_uncertainty import MarkovLocaliser, simulate_noisy_obs


# ─────────────────────────────────────────────
# INTEGRATED LOCALISATION SYSTEM
# ─────────────────────────────────────────────

class RobotLocalisationSystem:
    """
    Full pipeline:
    1. Markov localiser maintains probabilistic belief
    2. CSP prunes impossible states after each observation
    3. Decision agent picks actions to maximise info gain
    4. A* plans route once localised
    """

    LOCALISED_THRESHOLD = 0.80

    def __init__(self, grid_map: GridMap):
        self.grid_map = grid_map
        self.localiser = MarkovLocaliser(grid_map)
        self.csp = LocalisationCSP(grid_map)
        self.agent = DecisionAgent(grid_map)

    # ── One full cycle ────────────────────────

    def cycle(self, robot_state: RobotState, step: int) -> dict:
        """
        Execute one sense → reason → act cycle.
        Returns a log entry.
        """
        # 1. Sense
        obs = simulate_noisy_obs(robot_state, self.grid_map, noise=0)

        # 2. CSP: prune impossible cells
        self.csp.apply_observation(obs, tolerance=0)
        csp_candidates = len(self.csp.domain)

        # 3. Bayes filter: update belief
        if step == 0:
            self.localiser.bayesian_update(obs)
        else:
            action_for_update = "FORWARD"  # will be filled in from last action
            self.localiser.update(obs)

        # 4. Estimate & entropy
        est, conf = self.localiser.estimate()
        h = -sum(p * math.log2(p) for p in self.localiser.belief.values() if p > 0)

        # 5. Decision
        action, utility = self.agent.best_action(robot_state, self.localiser.belief)

        return {
            "step": step,
            "true_state": str(robot_state),
            "observation": obs,
            "csp_candidates": csp_candidates,
            "estimate": str(est),
            "confidence": round(conf, 4),
            "entropy": round(h, 4),
            "action": action,
            "utility": round(utility, 4),
        }

    # ── Full localisation run ─────────────────

    def run(self, true_start: RobotState, goal: tuple,
            max_steps: int = 25) -> dict:
        """
        Run until localised, then plan path to goal.
        """
        state = true_start
        log = []
        localised_at = None

        print(f"{'─'*60}")
        print(f" Robot Localisation System")
        print(f" True start: {true_start}  |  Goal: {goal}")
        print(f"{'─'*60}")

        for step in range(max_steps):
            entry = self.cycle(state, step)
            log.append(entry)

            print(f" Step {step:2d} | conf={entry['confidence']:.0%} "
                  f"| H={entry['entropy']:.2f} "
                  f"| CSP={entry['csp_candidates']} cells "
                  f"| → {entry['action']}")

            # Goal check
            if entry["confidence"] >= self.LOCALISED_THRESHOLD:
                localised_at = step
                print(f"\n ✓ Localised at step {step}!")
                print(f"   Estimated position: {entry['estimate']}")
                print(f"   Confidence: {entry['confidence']:.1%}")
                break

            # Execute action
            nxt = transition(state, entry["action"], self.grid_map)
            if nxt:
                self.localiser.predict(entry["action"])
                state = nxt

        # Path planning once localised
        path_result = None
        if localised_at is not None:
            print(f"\n Planning path to goal {goal} using A*...")
            path_result = astar(state, goal, self.grid_map)
            if path_result:
                print(f" ✓ Path found: {len(path_result.path)} actions, "
                      f"cost={path_result.cost:.1f}, "
                      f"nodes expanded={path_result.nodes_expanded}")
                print(f"   Actions: {path_result.path}")
            else:
                print(" ✗ No path found from estimated position to goal")

        print(f"{'─'*60}\n")

        return {
            "log": log,
            "localised_at": localised_at,
            "path": path_result.path if path_result else None,
            "path_cost": path_result.cost if path_result else None,
        }


# ─────────────────────────────────────────────
# VISUALISATION (ASCII)
# ─────────────────────────────────────────────

def visualise_belief(belief, grid_map: GridMap, true_state: RobotState):
    """Print a top-down ASCII heat map of belief probability."""
    # Sum belief over headings per cell
    cell_prob = {}
    for s, p in belief.items():
        cell_prob[(s.x, s.y)] = cell_prob.get((s.x, s.y), 0) + p

    MAX_P = max(cell_prob.values()) if cell_prob else 1
    symbols = " ░▒▓█"

    print("\n  Belief heat map (darker = higher probability):")
    for y in range(grid_map.rows):
        row = "  "
        for x in range(grid_map.cols):
            if not grid_map.is_free(x, y):
                row += "██"
            elif (x, y) == (true_state.x, true_state.y):
                row += "R "
            else:
                p = cell_prob.get((x, y), 0)
                idx = int((p / MAX_P) * (len(symbols) - 1))
                row += symbols[idx] + " "
        print(row)
    print()


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

if __name__ == "__main__":
    raw_grid = [
        [0, 0, 0, 0, 1],
        [0, 1, 0, 0, 0],
        [0, 0, 0, 1, 0],
        [1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0],
    ]
    env = GridMap(raw_grid)
    system = RobotLocalisationSystem(env)

    true_start = RobotState(1, 0, 90)
    goal = (4, 4)

    result = system.run(true_start, goal, max_steps=20)

    # Heat map after run
    visualise_belief(system.localiser.belief, env, true_start)

    if result["localised_at"] is not None:
        print(f" Summary: Localised in {result['localised_at']+1} steps.")
        if result["path"]:
            print(f" Path to goal: {result['path']}")
    else:
        print(" Could not localise within step limit.")
