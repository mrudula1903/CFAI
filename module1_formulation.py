"""
Module 1: AI Problem Formulation & Representation
Mobile Robot Localization - CFAI Project
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Dict, Optional
import math

# ─────────────────────────────────────────────
# STATE REPRESENTATION
# ─────────────────────────────────────────────

@dataclass(frozen=True)
class RobotState:
    """
    A single state in the robot's belief space.
    (x, y) = grid position, heading = 0/90/180/270 degrees
    """
    x: int
    y: int
    heading: int  # 0=North, 90=East, 180=South, 270=West

    def __repr__(self):
        dirs = {0: "N", 90: "E", 180: "S", 270: "W"}
        return f"State({self.x},{self.y},{dirs[self.heading]})"


# ─────────────────────────────────────────────
# ENVIRONMENT (GRID MAP)
# ─────────────────────────────────────────────

class GridMap:
    """
    2D occupancy grid map.
    0 = free cell, 1 = obstacle/wall
    """
    def __init__(self, grid: List[List[int]]):
        self.grid = grid
        self.rows = len(grid)
        self.cols = len(grid[0])

    def is_free(self, x: int, y: int) -> bool:
        if 0 <= x < self.cols and 0 <= y < self.rows:
            return self.grid[y][x] == 0
        return False

    def free_cells(self) -> List[Tuple[int, int]]:
        return [(x, y)
                for y in range(self.rows)
                for x in range(self.cols)
                if self.is_free(x, y)]

    def display(self, robot_pos: Optional[Tuple[int, int]] = None):
        for y in range(self.rows):
            row = ""
            for x in range(self.cols):
                if robot_pos and (x, y) == robot_pos:
                    row += " R "
                elif self.grid[y][x] == 1:
                    row += " █ "
                else:
                    row += " · "
            print(row)


# ─────────────────────────────────────────────
# PEAS DEFINITION
# ─────────────────────────────────────────────

PEAS = {
    "Performance": [
        "Localisation accuracy (mean position error in cells)",
        "Convergence speed (steps to confident belief)",
        "Robustness to sensor noise",
    ],
    "Environment": [
        "2D indoor grid map (known)",
        "Obstacles are static",
        "Robot starts at unknown position",
    ],
    "Actuators": [
        "Move Forward",
        "Turn Left (−90°)",
        "Turn Right (+90°)",
    ],
    "Sensors": [
        "Distance sensors (N/E/S/W wall distances)",
        "Odometry (noisy movement feedback)",
    ],
}


# ─────────────────────────────────────────────
# TRANSITION MODEL
# ─────────────────────────────────────────────

ACTIONS = ["FORWARD", "TURN_LEFT", "TURN_RIGHT"]
HEADING_DELTA = {"TURN_LEFT": -90, "TURN_RIGHT": 90}
MOVE_DELTA = {0: (0, -1), 90: (1, 0), 180: (0, 1), 270: (-1, 0)}  # heading -> (dx, dy)

def transition(state: RobotState, action: str, grid_map: GridMap) -> Optional[RobotState]:
    """
    Returns the new state after applying an action.
    Returns None if the move is blocked.
    """
    if action == "FORWARD":
        dx, dy = MOVE_DELTA[state.heading]
        nx, ny = state.x + dx, state.y + dy
        if grid_map.is_free(nx, ny):
            return RobotState(nx, ny, state.heading)
        return None  # blocked
    elif action in HEADING_DELTA:
        new_heading = (state.heading + HEADING_DELTA[action]) % 360
        return RobotState(state.x, state.y, new_heading)
    raise ValueError(f"Unknown action: {action}")


# ─────────────────────────────────────────────
# GOAL TEST
# ─────────────────────────────────────────────

def goal_test(belief: Dict[RobotState, float], threshold: float = 0.85) -> Optional[RobotState]:
    """
    Localisation is successful when a single state holds
    probability >= threshold.
    """
    best = max(belief, key=belief.get)
    if belief[best] >= threshold:
        return best
    return None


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
    print("=== Grid Map ===")
    env.display(robot_pos=(2, 2))

    print("\n=== PEAS ===")
    for k, v in PEAS.items():
        print(f"  {k}:")
        for item in v:
            print(f"    - {item}")

    s = RobotState(2, 2, 0)
    print(f"\n=== Transition Demo ===")
    print(f"  Current: {s}")
    s2 = transition(s, "FORWARD", env)
    print(f"  After FORWARD: {s2}")
    s3 = transition(s, "TURN_RIGHT", env)
    print(f"  After TURN_RIGHT: {s3}")
