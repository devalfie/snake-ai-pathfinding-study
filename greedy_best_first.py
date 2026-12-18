"""Greedy best-first routing for the Snake grid."""

import heapq

from astar import (
    OPPOSITE_DIRECTIONS,
    cell_to_direction,
    get_neighbors,
    get_path_move,
    heuristic,
)


def find_path(start, goal, snake_cells, grid_size, current_direction=None, diagnostics=None):
    """Find a route by prioritizing heuristic distance only, without path cost."""
    start = tuple(start)
    goal = tuple(goal)
    blocked = set(snake_cells)
    blocked.discard(goal)

    if diagnostics is not None:
        diagnostics["explored_cells"] = diagnostics.get("explored_cells", 0)

    if start == goal:
        return [start]

    frontier = [(heuristic(start, goal), start)]
    discovered = {start}
    came_from = {}
    expanded_cells = 0

    while frontier:
        _, current = heapq.heappop(frontier)
        expanded_cells += 1

        if current == goal:
            path = [goal]
            while path[-1] != start:
                path.append(came_from[path[-1]])
            if diagnostics is not None:
                diagnostics["explored_cells"] += expanded_cells
            return path[::-1]

        for neighbor in get_neighbors(current, grid_size):
            if neighbor in blocked or neighbor in discovered:
                continue

            if current == start and current_direction:
                move_direction = cell_to_direction(start, neighbor)
                if move_direction == OPPOSITE_DIRECTIONS.get(current_direction):
                    continue

            discovered.add(neighbor)
            came_from[neighbor] = current
            heapq.heappush(frontier, (heuristic(neighbor, goal), neighbor))

    if diagnostics is not None:
        diagnostics["explored_cells"] += expanded_cells
    return []


def get_next_greedy_best_first_move(game_state, diagnostics=None):
    """Return a safe first move from the heuristic-only food route."""
    search_metrics = {"explored_cells": 0}

    def search(*args):
        return find_path(*args, diagnostics=search_metrics)

    move = get_path_move(game_state, search, diagnostics)
    if diagnostics is not None:
        diagnostics["explored_cells"] = search_metrics["explored_cells"]
    return move