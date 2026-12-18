"""Seedable random controller restricted to verified safe actions."""

import random

from astar import (
    OPPOSITE_DIRECTIONS,
    _get_food_cells,
    _get_grid_snake_and_head,
    _get_safe_move_directions,
    cell_to_direction,
    get_neighbors,
)


def get_next_safe_random_move(game_state, rng=None, diagnostics=None):
    """Choose a random safe move, relaxing future-space checks only as fallback."""
    if diagnostics is not None:
        diagnostics.update(
            explored_cells=0,
            path_length=None,
            fallback_used=False,
            safe_action_count=0,
        )

    snake, head = _get_grid_snake_and_head(game_state)
    if not snake:
        if diagnostics is not None:
            diagnostics["fallback_used"] = True
        return None

    safe_directions = _get_safe_move_directions(game_state, snake, head)
    if diagnostics is not None:
        diagnostics["safe_action_count"] = len(safe_directions)

    choose = rng.choice if rng is not None else random.choice
    if safe_directions:
        return choose(sorted(safe_directions))

    # If every move fails future-space checks, choose a collision-free next step.
    current_direction = game_state.get("direction")
    food_cells = _get_food_cells(game_state)
    body = set(snake[:-1])
    immediate_moves = []
    for neighbor in get_neighbors(head, game_state["grid_size"]):
        direction = cell_to_direction(head, neighbor)
        if current_direction and direction == OPPOSITE_DIRECTIONS.get(current_direction):
            continue
        growing = neighbor in food_cells
        if neighbor in body and (neighbor != snake[0] or growing):
            continue
        immediate_moves.append(direction)

    if diagnostics is not None:
        diagnostics["fallback_used"] = True
    if not immediate_moves:
        return None
    return choose(sorted(immediate_moves))