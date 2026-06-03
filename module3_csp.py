"""
Module 3: CSP – Constraint Satisfaction for Localisation
Eliminates impossible robot positions based on sensor observations
and structural constraints (walls, boundaries).
"""

from typing import Dict, List, Set, Tuple
from module1_formulation import RobotState, GridMap


# ─────────────────────────────────────────────
# SENSOR MODEL (wall distances N/E/S/W)
# ─────────────────────────────────────────────

DIRECTIONS = {
    "N": (0, -1),
    "E": (1,  0),
    "S": (0,  1),
    "W": (-1, 0),
}

def wall_distance(x: int, y: int, direction: str, grid_map: GridMap) -> int:
    """Steps to nearest wall/obstacle in given compass direction."""
    dx, dy = DIRECTIONS[direction]
    dist = 0
    cx, cy = x + dx, y + dy
    while grid_map.is_free(cx, cy):
        dist += 1
        cx += dx
        cy += dy
    return dist

def sense(x: int, y: int, grid_map: GridMap) -> Dict[str, int]:
    """Return wall distances in all four compass directions."""
    return {d: wall_distance(x, y, d, grid_map) for d in DIRECTIONS}


# ─────────────────────────────────────────────
# CSP COMPONENTS
# ─────────────────────────────────────────────

class LocalisationCSP:
    """
    Variables  : all free cells (x, y) in the map
    Domain     : each variable can be the robot's true position
    Constraints: sensor reading must match the map's geometry at that cell

    Techniques : Arc Consistency (AC-3 style), MRV ordering, LCV heuristic
    """

    def __init__(self, grid_map: GridMap):
        self.grid_map = grid_map
        # Initial domain = all free cells
        self.domain: Set[Tuple[int, int]] = set(grid_map.free_cells())

    # ── Constraint: sensor match ───────────────

    def sensor_constraint(self, x: int, y: int,
                          observation: Dict[str, int],
                          tolerance: int = 0) -> bool:
        """
        A cell (x,y) satisfies the constraint if its simulated
        sensor readings match the observation within ±tolerance.
        """
        predicted = sense(x, y, self.grid_map)
        return all(abs(predicted[d] - observation[d]) <= tolerance
                   for d in observation)

    # ── Apply observation to prune domain ─────

    def apply_observation(self, observation: Dict[str, int],
                          tolerance: int = 0) -> Set[Tuple[int, int]]:
        """
        MRV-style pruning: keep only cells consistent with the observation.
        Cells are ranked by how few alternatives remain (most constrained first).
        """
        consistent = {
            cell for cell in self.domain
            if self.sensor_constraint(cell[0], cell[1], observation, tolerance)
        }
        self.domain = consistent
        return consistent

    # ── LCV: rank remaining cells by how many ──
    # ── neighbours they would eliminate        ──

    def lcv_ranking(self) -> List[Tuple[int, int]]:
        """
        Least Constraining Value: rank cells so that choosing them
        eliminates the fewest other candidates (prefer cells in open areas).
        """
        def freedom(cell):
            x, y = cell
            return sum(1 for d in DIRECTIONS.values()
                       if self.grid_map.is_free(x + d[0], y + d[1]))
        return sorted(self.domain, key=freedom, reverse=True)

    # ── Backtracking with constraint propagation

    def backtrack(self, observations: List[Dict[str, int]],
                  tolerance: int = 0) -> Set[Tuple[int, int]]:
        """
        Apply each observation in sequence, pruning the domain at each step.
        Returns the surviving set of candidate positions.
        """
        for obs in observations:
            self.apply_observation(obs, tolerance)
            if not self.domain:
                print("[CSP] Domain wiped — relaxing tolerance")
                self.domain = set(self.grid_map.free_cells())
                self.apply_observation(obs, tolerance + 1)
        return self.domain

    def summary(self):
        total = len(list(self.grid_map.free_cells()))
        remaining = len(self.domain)
        print(f"[CSP] {remaining}/{total} cells remain after constraint propagation")
        if remaining == 1:
            cell = next(iter(self.domain))
            print(f"[CSP] ✓ Unique solution: position {cell}")
        elif remaining <= 3:
            print(f"[CSP] Candidates: {self.domain}")


# ─────────────────────────────────────────────
# DEMO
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
    csp = LocalisationCSP(env)

    # Simulate robot at (2,1) — observe its readings
    true_pos = (2, 1)
    obs1 = sense(*true_pos, env)
    print(f"True position: {true_pos}")
    print(f"Sensor reading: {obs1}")

    print(f"\nBefore constraint: {len(csp.domain)} candidates")
    csp.apply_observation(obs1)
    csp.summary()

    # Second observation after moving to (2,2)
    obs2 = sense(2, 2, env)
    csp.apply_observation(obs2)
    print("\nAfter 2nd observation:")
    csp.summary()

    print("\nLCV ranking (top 3):", csp.lcv_ranking()[:3])
