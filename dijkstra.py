"""Dijkstra pathfinding module.

This file follows the same structure and commenting style as the A* version:
shared grid utilities live in astar.py and are reused here, while this file
contains the Dijkstra-specific search and decision logic used by the snake.
The algorithm keeps the same rules as the A* controller - avoid body cells,
block immediate reversals, and prefer safe movement when chasing food.
"""

import heapq

from astar import (
    MOVE_DELTAS,
    OPPOSITE_DIRECTIONS,
    NEIGHBOR_DELTAS,
    can_reach_tail,
    cell_to_direction,
    get_flood_fill_score,
    get_neighbors,
    get_path_move,
    is_reachable,
    simulate_path_execution,
)


# ==============================================================================
# 1. SHORTEST-PATH SEARCH
# ==============================================================================


def find_path(start, goal, snake_cells, grid_size, current_direction=None):
    """Calculate the lowest-cost route from start to goal using Dijkstra.

    Unlike A*, this search does not use a heuristic; it expands by the total
    movement cost accumulated so far. That makes it a good fit for finding the
    safest, shortest route through a grid where every move costs the same.
    """
    open_set = [(0, start)]
    g_score = {start: 0}
    came_from = {}

    while open_set:
        current_score, current = heapq.heappop(open_set)

        # Ignore an older, slower entry for this cell left in the heap.
        if current_score != g_score[current]:
            continue

        if current == goal:
            path = []
            while current in came_from:
                path.append(current)
                current = came_from[current]
            return [start] + path[::-1]

        for neighbor in get_neighbors(current, grid_size):
            # The goal may be the tail, because it can move out of the way.
            if neighbor in snake_cells and neighbor != goal:
                continue

            # Only the first step must avoid reversing the current direction.
            if current == start and current_direction:
                move_dir = cell_to_direction(start, neighbor)
                if move_dir == OPPOSITE_DIRECTIONS.get(current_direction):
                    continue

            tentative_g_score = g_score[current] + 1
            if neighbor not in g_score or tentative_g_score < g_score[neighbor]:
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g_score
                heapq.heappush(open_set, (tentative_g_score, neighbor))

    return []


def get_shortest_distances(start, snake_cells, grid_size):
    """Return the shortest distance from the start cell to all reachable cells.

    This is useful for understanding the board layout and checking how far a
    path can travel before being blocked by the snake body. It is a general
    Dijkstra flood search rather than a single-target route planner.
    """
    distances = {start: 0}
    heap = [(0, start)]

    while heap:
        dist, current = heapq.heappop(heap)

        if dist > distances[current]:
            continue

        for neighbor in get_neighbors(current, grid_size):
            if neighbor in snake_cells:
                continue

            tentative = dist + 1
            if neighbor not in distances or tentative < distances[neighbor]:
                distances[neighbor] = tentative
                heapq.heappush(heap, (tentative, neighbor))

    return distances


# ==============================================================================
# 2. DECISION LOGIC
# ==============================================================================


def get_survival_move(game_state):
    """Score each legal next move using safety, future mobility, and food attraction."""
    snake_raw = game_state.get("snake")
    if snake_raw:
        block_size = game_state.get("block_size", 1)
        snake = [
            (tuple(cell)[0] // block_size, tuple(cell)[1] // block_size)
            for cell in snake_raw
        ]
    else:
        snake = [tuple(cell) for cell in game_state.get("snake_cells", [])]

    if not snake:
        return game_state.get("direction")

    head = tuple(game_state.get("head_cell", snake[-1]))
    grid_size = game_state["grid_size"]
    current_direction = game_state.get("direction")
    foods = game_state.get("foods", [])

    def food_cells_for(food):
        cells = food.get("cells") if isinstance(food, dict) else None
        if cells:
            return set(cells)
        if isinstance(food, dict) and food.get("cell") is not None:
            return {tuple(food["cell"])}
        if isinstance(food, tuple):
            return {tuple(food)}
        return set()

    food_targets = [
        (tuple(food_cell), food)
        for food in foods
        for food_cell in food_cells_for(food)
    ]
    target_food = min(
        food_targets,
        key=lambda item: abs(head[0] - item[0][0]) + abs(head[1] - item[0][1]),
        default=None,
    )
    target_food_cell = target_food[0] if target_food else None
    current_food_dist = 0
    if target_food_cell is not None:
        current_food_dist = (
            abs(head[0] - target_food_cell[0])
            + abs(head[1] - target_food_cell[1])
        )
    target_food_value = 0
    if target_food and isinstance(target_food[1], dict):
        target = target_food[1]
        target_food_value = (
            target.get("points", 0)
            + target.get("length_growth", 0) * 2
            + target.get("speed_growth", 0) * 3
        )

    def score_candidate(direction, next_cell):
        if not (0 <= next_cell[0] < grid_size[0] and 0 <= next_cell[1] < grid_size[1]):
            return float("-inf")

        if current_direction and direction == OPPOSITE_DIRECTIONS.get(current_direction):
            return float("-inf")

        body = set(snake[:-1]) if len(snake) > 1 else set()
        if next_cell in body and next_cell != snake[0]:
            return float("-inf")

        sim_snake = snake.copy()
        sim_snake.append(next_cell)
        if len(sim_snake) > 1:
            sim_snake.pop(0)

        if not can_reach_tail(sim_snake, grid_size):
            return float("-inf")

        space_score = get_flood_fill_score(next_cell, set(sim_snake), grid_size)
        if space_score < 6:
            return float("-inf")

        food_score = 0.0
        direct_food_bonus = 0
        if target_food_cell is not None:
            next_food_dist = (
                abs(next_cell[0] - target_food_cell[0])
                + abs(next_cell[1] - target_food_cell[1])
            )
            food_score = (current_food_dist - next_food_dist) * 20.0
            if next_cell == target_food_cell:
                direct_food_bonus = 35

        edge_dist = min(
            next_cell[0],
            next_cell[1],
            grid_size[0] - 1 - next_cell[0],
            grid_size[1] - 1 - next_cell[1],
        )
        edge_bonus = edge_dist * 0.8

        direction_bonus = 0.0
        if direction == current_direction:
            direction_bonus += 6.0
        elif current_direction is not None:
            direction_bonus -= 3.0

        score = (
            space_score * 2.0
            + food_score * 16.0
            + direct_food_bonus
            + edge_bonus
            + target_food_value * 0.7
            + direction_bonus
        )

        if space_score < 10:
            score -= (10 - space_score) * 5

        return score

    candidates = []
    for neighbor in get_neighbors(head, grid_size):
        move_dir = cell_to_direction(head, neighbor)
        if move_dir is None:
            continue
        score = score_candidate(move_dir, neighbor)
        direction_priority = 1 if move_dir == current_direction else 0
        candidates.append((score, direction_priority, move_dir))

    if not candidates:
        return current_direction

    candidates.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return candidates[0][2]


def get_next_dijkstra_move(game_state):
    """Public entry point used by the main game loop.

    This mirrors the A* wrapper function and exposes the snake's next move in the
    same format expected by the rest of the project. The actual logic lives in
    get_survival_move(), which chooses the safest or most rewarding move.
    """
    return get_path_move(game_state, find_path)