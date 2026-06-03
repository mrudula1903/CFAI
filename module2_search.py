"""
Module 2: Graph Search Algorithms
Mobile Robot Localization — path planning in a known grid map.
Algorithms: BFS, DFS, UCS, A*
"""

import heapq
from collections import deque
from typing import List, Tuple, Dict, Optional, Callable
from module1_formulation import RobotState, GridMap, transition, ACTIONS


# ─────────────────────────────────────────────
# HEURISTIC
# ─────────────────────────────────────────────

def manhattan(a: RobotState, b: RobotState) -> float:
    return abs(a.x - b.x) + abs(a.y - b.y)


# ─────────────────────────────────────────────
# SEARCH RESULT
# ─────────────────────────────────────────────

class SearchResult:
    def __init__(self, path: List[str], states: List[RobotState],
                 nodes_expanded: int, cost: float):
        self.path = path          # sequence of actions
        self.states = states      # sequence of states
        self.nodes_expanded = nodes_expanded
        self.cost = cost

    def __repr__(self):
        return (f"SearchResult(actions={len(self.path)}, "
                f"nodes_expanded={self.nodes_expanded}, cost={self.cost})")


def reconstruct(came_from: Dict, current: RobotState,
                start: RobotState) -> Tuple[List[str], List[RobotState]]:
    actions, states = [], [current]
    while current in came_from:
        current, action = came_from[current]
        actions.append(action)
        states.append(current)
    actions.reverse()
    states.reverse()
    return actions, states


# ─────────────────────────────────────────────
# BFS  — unweighted shortest path (fewest moves)
# ─────────────────────────────────────────────

def bfs(start: RobotState, goal: Tuple[int, int],
        grid_map: GridMap) -> Optional[SearchResult]:
    frontier = deque([start])
    came_from: Dict[RobotState, Tuple] = {}
    visited = {start}
    expanded = 0

    while frontier:
        node = frontier.popleft()
        expanded += 1
        if (node.x, node.y) == goal:
            actions, states = reconstruct(came_from, node, start)
            return SearchResult(actions, states, expanded, len(actions))

        for action in ACTIONS:
            nxt = transition(node, action, grid_map)
            if nxt and nxt not in visited:
                visited.add(nxt)
                came_from[nxt] = (node, action)
                frontier.append(nxt)
    return None


# ─────────────────────────────────────────────
# DFS  — deep exploration (not optimal)
# ─────────────────────────────────────────────

def dfs(start: RobotState, goal: Tuple[int, int],
        grid_map: GridMap) -> Optional[SearchResult]:
    frontier = [start]
    came_from: Dict[RobotState, Tuple] = {}
    visited = {start}
    expanded = 0

    while frontier:
        node = frontier.pop()
        expanded += 1
        if (node.x, node.y) == goal:
            actions, states = reconstruct(came_from, node, start)
            return SearchResult(actions, states, expanded, len(actions))

        for action in ACTIONS:
            nxt = transition(node, action, grid_map)
            if nxt and nxt not in visited:
                visited.add(nxt)
                came_from[nxt] = (node, action)
                frontier.append(nxt)
    return None


# ─────────────────────────────────────────────
# UCS  — least-cost path (uniform step cost here)
# ─────────────────────────────────────────────

def ucs(start: RobotState, goal: Tuple[int, int],
        grid_map: GridMap) -> Optional[SearchResult]:
    frontier = [(0, id(start), start)]  # (cost, tie-breaker, state)
    came_from: Dict[RobotState, Tuple] = {}
    cost_so_far: Dict[RobotState, float] = {start: 0}
    expanded = 0

    while frontier:
        cost, _, node = heapq.heappop(frontier)
        expanded += 1
        if (node.x, node.y) == goal:
            actions, states = reconstruct(came_from, node, start)
            return SearchResult(actions, states, expanded, cost)

        for action in ACTIONS:
            nxt = transition(node, action, grid_map)
            if nxt is None:
                continue
            step_cost = 1 if action == "FORWARD" else 0.5  # turns cheaper
            new_cost = cost + step_cost
            if nxt not in cost_so_far or new_cost < cost_so_far[nxt]:
                cost_so_far[nxt] = new_cost
                came_from[nxt] = (node, action)
                heapq.heappush(frontier, (new_cost, id(nxt), nxt))
    return None


# ─────────────────────────────────────────────
# A*  — cost + heuristic
# ─────────────────────────────────────────────

def astar(start: RobotState, goal: Tuple[int, int],
          grid_map: GridMap,
          h: Callable = None) -> Optional[SearchResult]:
    goal_state = RobotState(goal[0], goal[1], 0)  # heading ignored for h
    if h is None:
        h = lambda s: manhattan(s, goal_state)

    frontier = [(h(start), 0, id(start), start)]
    came_from: Dict[RobotState, Tuple] = {}
    g: Dict[RobotState, float] = {start: 0}
    expanded = 0

    while frontier:
        f, cost, _, node = heapq.heappop(frontier)
        expanded += 1
        if (node.x, node.y) == goal:
            actions, states = reconstruct(came_from, node, start)
            return SearchResult(actions, states, expanded, cost)

        for action in ACTIONS:
            nxt = transition(node, action, grid_map)
            if nxt is None:
                continue
            step_cost = 1 if action == "FORWARD" else 0.5
            new_g = g[node] + step_cost
            if nxt not in g or new_g < g[nxt]:
                g[nxt] = new_g
                came_from[nxt] = (node, action)
                f_val = new_g + h(nxt)
                heapq.heappush(frontier, (f_val, new_g, id(nxt), nxt))
    return None


# ─────────────────────────────────────────────
# DEMO & COMPARISON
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
    start = RobotState(0, 4, 0)
    goal = (4, 0)

    print(f"Start: {start}  |  Goal: {goal}\n")
    for name, fn in [("BFS", bfs), ("DFS", dfs), ("UCS", ucs), ("A*", astar)]:
        result = fn(start, goal, env)
        if result:
            print(f"{name:4s} → {result}  |  actions: {result.path}")
        else:
            print(f"{name:4s} → No path found")
