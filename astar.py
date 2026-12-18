from collections import deque
import heapq

MOVE_DELTAS = {
    (0, -1): "UP",
    (0, 1): "DOWN",
    (-1, 0): "LEFT",
    (1, 0): "RIGHT",
}

OPPOSITE_DIRECTIONS = {
    "UP": "DOWN",
    "DOWN": "UP",
    "LEFT": "RIGHT",
    "RIGHT": "LEFT",
}


def heuristic(cell, target_cell):
    """Manhattan distance heuristic for A*."""
    return abs(cell[0] - target_cell[0]) + abs(cell[1] - target_cell[1])


# Kept at module level so it isn't rebuilt on every get_neighbors() call.
NEIGHBOR_DELTAS = [(-1, 0), (1, 0), (0, -1), (0, 1)]


def get_neighbors(cell, grid_size):
    """Return valid grid neighbors within boundaries."""
    neighbors = []
    for d in NEIGHBOR_DELTAS:
        neighbor = (cell[0] + d[0], cell[1] + d[1])
        if 0 <= neighbor[0] < grid_size[0] and 0 <= neighbor[1] < grid_size[1]:
            neighbors.append(neighbor)
    return neighbors


def cell_to_direction(current, next_cell):
    """Convert adjacent cell move into direction string."""
    delta = (next_cell[0] - current[0], next_cell[1] - current[1])
    return MOVE_DELTAS.get(delta)


def find_path(start, goal, snake_cells, grid_size, current_direction=None):
    """A* pathfinder avoiding snake cells and immediate 180-degree turns."""
    # The heap always gives us the cell with the lowest estimated total cost.
    open_set = [(heuristic(start, goal), start)]
    came_from = {}
    g_score = {start: 0}

    while open_set:
        current_score, current = heapq.heappop(open_set)

        # Ignore an older, slower entry for this cell left in the heap.
        if current_score != g_score[current] + heuristic(current, goal):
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
                # Store f(n) = distance travelled + estimated distance remaining.
                heapq.heappush(
                    open_set,
                    (tentative_g_score + heuristic(neighbor, goal), neighbor),
                )

    return []


def simulate_path_execution(snake, path):
    """Simulate path execution accounting for body movement and growth."""
    simulated = snake.copy()
    total_steps = len(path[1:])

    for i, cell in enumerate(path[1:]):
        is_food_step = i == total_steps - 1

        # The tail is allowed to vacate its current cell on a normal move.
        if cell in simulated and cell != simulated[0]:
            return False

        simulated.append(cell)

        # Keep the tail on the food step because eating increases length.
        if not is_food_step:
            simulated.pop(0)

    return simulated


def is_reachable(start, target, blocked_cells, grid_size):
    """BFS reachability check between two cells, avoiding blocked cells.

    We only need a yes/no answer for safety checks (e.g. tail access),
    so a plain BFS is cheaper here than a full A* search - no heap
    pushes/pops and no heuristic to evaluate.
    """
    if start == target:
        return True

    visited = {start}
    queue = deque([start])

    while queue:
        current = queue.popleft()
        for neighbor in get_neighbors(current, grid_size):
            if neighbor == target:
                return True
            if neighbor in blocked_cells or neighbor in visited:
                continue
            visited.add(neighbor)
            queue.append(neighbor)

    return False


def can_reach_tail(simulated_snake, grid_size):
    """Verify head can reach tail after reaching target."""
    head = simulated_snake[-1]
    tail = simulated_snake[0]
    # A cheap BFS reachability check is all we need here - the actual
    # route to the tail doesn't matter, just whether one exists.
    return is_reachable(head, tail, set(simulated_snake), grid_size)


def get_flood_fill_score(start_cell, snake_cells, grid_size):
    """BFS flood fill to measure accessible space."""
    visited = set(snake_cells)
    visited.discard(start_cell)

    # BFS avoids recursion limits on the full 80 x 60 board.
    queue = deque([start_cell])
    visited.add(start_cell)
    count = 0

    while queue:
        cell = queue.popleft()
        count += 1
        for neighbor in get_neighbors(cell, grid_size):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)

    return count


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
        key=lambda item: heuristic(head, item[0]),
        default=None,
    )
    target_food_cell = target_food[0] if target_food else None
    current_food_dist = 0
    if target_food_cell is not None:
        current_food_dist = heuristic(head, target_food_cell)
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
            next_food_dist = heuristic(next_cell, target_food_cell)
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


def _get_grid_snake_and_head(game_state):
    snake_raw = game_state.get("snake")
    if snake_raw:
        block_size = game_state.get("block_size", 1)
        snake = [
            (tuple(cell)[0] // block_size, tuple(cell)[1] // block_size)
            for cell in snake_raw
        ]
    elif game_state.get("snake_cells_list"):
        snake = [tuple(cell) for cell in game_state["snake_cells_list"]]
    else:
        cells = {tuple(cell) for cell in game_state.get("snake_cells", [])}
        if not cells:
            return [], None
        head = tuple(game_state.get("head_cell", next(iter(cells))))
        tail = tuple(game_state.get("tail", head))
        snake = [tail]
        snake.extend(cell for cell in cells if cell not in {tail, head})
        if head != tail:
            snake.append(head)

    if not snake:
        return [], None

    head = tuple(game_state.get("head_cell", snake[-1]))
    if snake[-1] != head:
        snake = [cell for cell in snake if cell != head]
        snake.append(head)
    return snake, head


def _get_food_cells(game_state):
    food_cells = set()
    for food in game_state.get("foods", []):
        if isinstance(food, dict):
            cells = food.get("cells") or [food.get("cell")]
            food_cells.update(tuple(cell) for cell in cells if cell is not None)
        elif isinstance(food, (tuple, list)):
            food_cells.add(tuple(food))
    return food_cells


def _get_safe_move_directions(game_state, snake, head):
    grid_size = game_state["grid_size"]
    current_direction = game_state.get("direction")
    food_cells = _get_food_cells(game_state)
    body = set(snake[:-1])
    safe_moves = set()

    for neighbor in get_neighbors(head, grid_size):
        direction = cell_to_direction(head, neighbor)
        if current_direction and direction == OPPOSITE_DIRECTIONS.get(current_direction):
            continue

        growing = neighbor in food_cells
        if neighbor in body and (neighbor != snake[0] or growing):
            continue

        simulated = snake.copy()
        simulated.append(neighbor)
        if not growing:
            simulated.pop(0)

        if not can_reach_tail(simulated, grid_size):
            continue
        if get_flood_fill_score(neighbor, set(simulated), grid_size) < 6:
            continue
        safe_moves.add(direction)

    return safe_moves


def get_path_move(game_state, pathfinder, diagnostics=None):
    """Follow the shortest safe route to reachable food, or use survival scoring."""
    if diagnostics is not None:
        diagnostics.update(path_length=None, fallback_used=False)

    snake, head = _get_grid_snake_and_head(game_state)
    if not snake:
        if diagnostics is not None:
            diagnostics["fallback_used"] = True
        return game_state.get("direction")

    grid_size = game_state["grid_size"]
    current_direction = game_state.get("direction")
    safe_moves = _get_safe_move_directions(game_state, snake, head)
    if not safe_moves:
        if diagnostics is not None:
            diagnostics["fallback_used"] = True
        return get_survival_move(game_state)

    occupied = set(snake)
    goals = sorted(
        (cell for cell in _get_food_cells(game_state) if cell not in occupied),
        key=lambda cell: (heuristic(head, cell), cell),
    )
    blocked = set(snake[:-1])
    best_path = None

    for goal in goals:
        if best_path and heuristic(head, goal) >= len(best_path) - 1:
            break

        path = pathfinder(head, goal, blocked, grid_size, current_direction)
        if len(path) < 2:
            continue

        first_direction = cell_to_direction(head, path[1])
        if first_direction not in safe_moves:
            continue
        if best_path is None or len(path) < len(best_path):
            best_path = path

    if best_path:
        if diagnostics is not None:
            diagnostics["path_length"] = len(best_path) - 1
        return cell_to_direction(head, best_path[1])
    if diagnostics is not None:
        diagnostics["fallback_used"] = True
    return get_survival_move(game_state)


def get_next_astar_move(game_state):
    return get_path_move(game_state, find_path)