import atexit
import math
from pathlib import Path
import random
import time
import pygame

from metrics import MetricRecorder

# import bindings
try:
    from astar import get_next_astar_move
except ImportError:
    get_next_astar_move = None

try:
    from dijkstra import get_next_dijkstra_move
except ImportError:
    get_next_dijkstra_move = None

try:
    from safe_random import get_next_safe_random_move
except ImportError:
    get_next_safe_random_move = None

try:
    from greedy_best_first import get_next_greedy_best_first_move
except ImportError:
    get_next_greedy_best_first_move = None

try:
    from reinforced_learning import (
        finish_RL_game_with_score,
        finish_RL_population,
        get_next_RL_move,
        get_RL_population_actions,
        save_RL_model,
        train_RL_population_step,
        train_RL_step,
    )
except ImportError:
    finish_RL_game_with_score = finish_RL_population = get_next_RL_move = None
    get_RL_population_actions = save_RL_model = train_RL_population_step = train_RL_step = None

# Global Mode Selection: "player" | "safe_random" | "greedy_best_first" | "astar" | "dijkstra" | "reinforced_learning"
AI_CONFIGERATION = "greedy_best_first"
AI_RANDOM_SEED = 0
AI_MODES = ("player", "safe_random", "greedy_best_first", "astar", "dijkstra", "reinforced_learning")

if __name__ == "__main__":
    import argparse

    _parser = argparse.ArgumentParser(description="Snake AI: compare search and reinforcement learning controllers.")
    _parser.add_argument("--mode", choices=AI_MODES, default=AI_CONFIGERATION, help="controller to run (default: %(default)s)")
    AI_CONFIGERATION = _parser.parse_args().mode

# Display & Grid Constants
SCREEN_SIZE_MULT = 2
SCREEN_WIDTH = 400 * SCREEN_SIZE_MULT
SCREEN_HEIGHT = 300 * SCREEN_SIZE_MULT
BLOCK_SIZE = 5 * SCREEN_SIZE_MULT
SNAKE_SIZE = BLOCK_SIZE
FOOD_SIZE = BLOCK_SIZE * 2
GRID_COLOR = (35, 35, 35)

# Game Parameters
MAX_SPEED = 200
RED_SPEED_BOOST = 20
ORANGE_SPEED_BOOST = 3
GOLDEN_SPEED_BOOST = 5
RL_POPULATION_SIZE = 20
HIGHSCORE_FILE = Path(__file__).parent / "highscore.txt"
ITERATIONS_FILE = Path(__file__).parent / "iterations.txt"

# Vector mappings & orientation maps
MOVE_DELTAS = {"UP": (0, -1), "DOWN": (0, 1), "LEFT": (-1, 0), "RIGHT": (1, 0)}
MOVE_OPPOSITE = {"UP": "DOWN", "DOWN": "UP", "LEFT": "RIGHT", "RIGHT": "LEFT"}
RL_TURNS = {
    "UP": {1: "RIGHT", 2: "LEFT"},
    "RIGHT": {1: "DOWN", 2: "UP"},
    "DOWN": {1: "LEFT", 2: "RIGHT"},
    "LEFT": {1: "UP", 2: "DOWN"},
}

# Population colors (RGB tags)
RL_COLOURS = [tuple(random.randint(80, 255) for _ in range(3)) for _ in range(RL_POPULATION_SIZE)]

# Pygame Init & Asset Caching
pygame.init()
screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
font = pygame.font.Font(None, int(36 * SCREEN_SIZE_MULT))
score_font = pygame.font.Font(None, int(27 * SCREEN_SIZE_MULT))
population_font = pygame.font.Font(None, 18)
clock = pygame.time.Clock()
high_score = 0
total_iterations = 0
METRICS_RECORDER = MetricRecorder(default_mode=AI_CONFIGERATION)


def reset_metrics():
    """Reset the active metrics recorder for a new experimental run."""
    global METRICS_RECORDER
    METRICS_RECORDER = MetricRecorder(default_mode=AI_CONFIGERATION)


def export_metrics(output_path=None):
    """Persist the current run data from the live game recorder."""
    project_root = Path(__file__).resolve().parent
    if output_path is None:
        save_path = project_root / "MetricStorage" / "latest_run.json"
    else:
        save_path = Path(output_path)
        if not save_path.is_absolute():
            save_path = project_root / save_path
    save_path.parent.mkdir(parents=True, exist_ok=True)
    return METRICS_RECORDER.export_json(save_path)


# 1. CORE GRID & TRANSFORM HELPERS

def get_grid_size():
    """Return board grid bounds (cols, rows)."""
    return SCREEN_WIDTH // BLOCK_SIZE, SCREEN_HEIGHT // BLOCK_SIZE


def world_to_grid(pos):
    """Map pixel coord to grid coordinate."""
    return (pos[0] // BLOCK_SIZE, pos[1] // BLOCK_SIZE) if pos else None


def grid_to_world(cell):
    """Map grid cell to pixel coord."""
    return (cell[0] * BLOCK_SIZE, cell[1] * BLOCK_SIZE)


def food_cells(pos):
    """Calculate grid cells covered by multi-tile food."""
    grid_pos = world_to_grid(pos)
    if grid_pos is None:
        return []
    gx, gy = grid_pos
    w = max(1, FOOD_SIZE // BLOCK_SIZE)
    return [(gx + dx, gy + dy) for dx in range(w) for dy in range(w)]


def snake_grid_set(snake):
    """Convert pixel snake segments to O(1) cell set."""
    return {world_to_grid(tuple(p)) for p in snake}


def new_food():
    """Generate random grid-aligned food coordinates."""
    return (
        random.randrange(0, SCREEN_WIDTH - 20, BLOCK_SIZE),
        random.randrange(0, SCREEN_HEIGHT - 20, BLOCK_SIZE),
    )


def get_desired_food_count(score):
    """Scale maximum active fruit capacity based on score milestones."""
    if score < 15:
        return 1
    elif score < 30:
        return 2
    elif score < 50:
        return 3
    elif score < 100:
        return 4
    elif score <= 1000:
        return 5
    return 7


# 2. PLAYER CONTROLLER MODULE

PLAYER_KEYS = {
    pygame.K_UP: "UP", pygame.K_w: "UP",
    pygame.K_DOWN: "DOWN", pygame.K_s: "DOWN",
    pygame.K_LEFT: "LEFT", pygame.K_a: "LEFT",
    pygame.K_RIGHT: "RIGHT", pygame.K_d: "RIGHT",
}


def process_player_input(event, current_direction):
    """Resolve keypress events to valid non-reversing movement."""
    requested = PLAYER_KEYS.get(event.key)
    if requested and requested != MOVE_OPPOSITE.get(current_direction):
        return requested
    return current_direction


# 3. A* PATHFINDING CONTROLLER MODULE

def get_legal_moves(snake, direction=None):
    """Compute open adjacent grid cells surrounding head."""
    if not snake:
        return []

    head_cell = world_to_grid(snake[-1])
    if head_cell is None:
        return []
    occupied = snake_grid_set(snake)
    gw, gh = get_grid_size()
    legal_moves = []

    for name, (dx, dy) in MOVE_DELTAS.items():
        if direction and name == MOVE_OPPOSITE.get(direction):
            continue
        nx, ny = head_cell[0] + dx, head_cell[1] + dy
        if 0 <= nx < gw and 0 <= ny < gh and (nx, ny) not in occupied:
            legal_moves.append({
                "direction": name,
                "cell": (nx, ny),
                "world_position": grid_to_world((nx, ny)),
            })
    return legal_moves


def get_all_active_foods(red_pos, orange_pos=None, golden_pos=None):
    """Pack active fruits into uniform structure array."""
    if isinstance(red_pos, list):
        foods = []
        for food in red_pos:
            item = dict(food)
            if "cells" not in item and item.get("position") is not None:
                item["cells"] = food_cells(item["position"])
            foods.append(item)
        return foods

    foods = []
    specs = [
        ("red", red_pos, 3, 2, RED_SPEED_BOOST),
        ("orange", orange_pos, 6, 4, ORANGE_SPEED_BOOST),
        ("golden", golden_pos, 13, 12, GOLDEN_SPEED_BOOST),
    ]
    for ftype, pos, pts, length, speed_b in specs:
        if pos:
            foods.append({
                "type": ftype,
                "position": pos,
                "cell": world_to_grid(pos),
                "cells": food_cells(pos),
                "points": pts,
                "length_growth": length,
                "speed_growth": speed_b,
            })
    return foods


def get_game_state_for_astar(snake, red_food, orange_food=None, golden_food=None, speed=15, direction="RIGHT", score=0, include_legal_moves=False):
    """Build state dictionary for A* pathfinder.

    include_legal_moves defaults to False because neither the A* nor the
    RL controller actually reads the "legal_moves" key - computing it was
    dead work on every frame (and every population agent). Pass True if a
    future caller needs it.
    """
    snake_body = [tuple(p) for p in snake]
    snake_cells_list = [world_to_grid(p) for p in snake_body]
    head = snake_body[-1] if snake_body else (0, 0)
    head_cell = world_to_grid(head)
    active_foods = get_all_active_foods(red_food, orange_food, golden_food)

    return {
        "screen_size": (SCREEN_WIDTH, SCREEN_HEIGHT),
        "grid_size": get_grid_size(),
        "block_size": BLOCK_SIZE,
        "speed": speed,
        "max_speed": MAX_SPEED,
        "score": score,
        "head": head,
        "head_cell": head_cell,
        "snake": snake_body,
        "snake_cells": set(snake_cells_list),
        "snake_cells_list": snake_cells_list,
        "foods": active_foods,
        "food_cell": active_foods[0]["cell"] if active_foods else None,
        "direction": direction,
        "legal_moves": get_legal_moves(snake_body, direction) if include_legal_moves else None,
    }


# 4. REINFORCEMENT LEARNING CONTROLLER MODULE

def get_rl_game_state(game_state, target_food=None):
    """Convert game state into RL relative grid tensor format."""
    def nearest_food(foods):
        hx, hy = game_state["head_cell"]
        return min(
            foods,
            key=lambda food: (
                abs(food["cell"][0] - hx) + abs(food["cell"][1] - hy),
                -(
                    food.get("points", 0)
                    + food.get("speed_growth", 0) * 2
                    + food.get("length_growth", 0)
                ),
            ),
        )

    if isinstance(target_food, list):
        if target_food:
            target_food = nearest_food(target_food)
        else:
            target_food = None

    active_foods = game_state["foods"]
    if target_food is None and active_foods:
        target_food = nearest_food(active_foods)

    return {
        "head": game_state["head_cell"],
        "food": target_food["cell"] if target_food else (0, 0),
        "snake": list(game_state["snake_cells"]),
        "tail": game_state["snake_cells_list"][0],
        "direction": game_state["direction"],
        "grid_width": game_state["grid_size"][0],
        "grid_height": game_state["grid_size"][1],
        "food_points": target_food["points"] if target_food else 3,
        "food_speed": target_food["speed_growth"] if target_food else 0,
    }


def create_population_food(score=0):
    """Spawn fruit item with updated point values (+3 across types) and score thresholds."""
    food_specs = {
        "red": ("red", (255, 0, 0), 3, 2, 2),
        "orange": ("orange", (251, 142, 5), 6, 4, 5),
        "golden": ("golden", (255, 215, 0), 13, 12, 10),
    }

    r = random.random()
    selected_type = "red"

    if score > 100:
        if r < 0.20:
            selected_type = "golden"
        elif r < 0.40:
            selected_type = "orange"
    elif score > 40:
        if r < 0.20:
            selected_type = "orange"

    ftype, col, pts, lg, sb = food_specs[selected_type]
    pos = new_food()
    return {
        "type": ftype,
        "position": pos,
        "cell": world_to_grid(pos),
        "points": pts,
        "length_growth": lg,
        "speed_growth": sb,
        "colour": col,
    }


def load_total_iterations():
    """Load the cumulative iteration count saved from previous runs."""
    try:
        with ITERATIONS_FILE.open("r") as f:
            return int(f.read().strip())
    except (FileNotFoundError, ValueError):
        return 0


def save_total_iterations(total_iterations):
    """Persist the cumulative iteration count for future sessions."""
    with ITERATIONS_FILE.open("w") as f:
        f.write(str(max(0, int(total_iterations))))


def save_RL_progress():
    """Auto-persist active RL population on application exit."""
    global total_iterations
    iteration_total = globals().get("total_iterations", 0)
    if AI_CONFIGERATION == "reinforced_learning" and save_RL_model:
        save_RL_model()
    if AI_CONFIGERATION == "reinforced_learning":
        total_iterations = int(iteration_total)
        save_total_iterations(total_iterations)


atexit.register(save_RL_progress)


# 5. UI PIPELINE & RENDERING ENGINE

def draw_grid_lines():
    """Render background cell boundaries."""
    gw, gh = get_grid_size()
    for gx in range(gw + 1):
        x = gx * BLOCK_SIZE
        pygame.draw.line(screen, GRID_COLOR, (x, 0), (x, SCREEN_HEIGHT))
    for gy in range(gh + 1):
        y = gy * BLOCK_SIZE
        pygame.draw.line(screen, GRID_COLOR, (0, y), (SCREEN_WIDTH, y))


def show_score(score, speed, hs):
    """Render single-player top HUD."""
    if AI_CONFIGERATION != "reinforced_learning":
        txt = score_font.render(f"Score: {score}  Speed: {speed}  High Score: {hs}", True, (255, 255, 255))
        screen.blit(txt, (10, 10))


def show_population_stats(scores, lengths, alive, target_foods, iterations, total_iterations, speeds, hs, only_view_best, highest_run_score, highest_run_snake_id):
    """Render population stats box with current-run and total iteration counts."""
    alive_idx = [i for i, is_a in enumerate(alive) if is_a]
    best_alive_idx = max(alive_idx, key=lambda i: (scores[i], lengths[i])) if alive_idx else None

    # Line 1: Highest score achieved in current session across any agent
    if highest_run_snake_id is not None:
        highest_line = f"Highest score achieved: S{highest_run_snake_id} Score {highest_run_score}"
    else:
        highest_line = "Highest score achieved: None"

    # Line 2: Currently living snake with highest score
    if best_alive_idx is None or not target_foods[best_alive_idx]:
        alive_line = "Best alive: None"
    else:
        bt = target_foods[best_alive_idx][0]["type"].title()
        alive_line = f"Best alive: S{best_alive_idx + 1} Score {scores[best_alive_idx]} Len {lengths[best_alive_idx]} Spd {speeds[best_alive_idx]} Target {bt}"

    # Line 3: Current run counter, overall total, and high score
    iter_line = f"This run: {iterations}  Total: {total_iterations}  High score: {hs}"

    # Bottom info box surface
    box_x, box_y = 10, SCREEN_HEIGHT - 44
    box_w, box_h = SCREEN_WIDTH - 20, 40
    overlay = pygame.Surface((box_w, box_h), pygame.SRCALPHA)
    overlay.fill((0, 0, 0, 190))
    screen.blit(overlay, (box_x, box_y))

    # Render stat lines inside box
    for idx, line in enumerate((highest_line, alive_line, iter_line)):
        txt = population_font.render(line, True, (255, 255, 255))
        screen.blit(txt, (18, box_y + 4 + idx * 12))

    # Right-aligned "Only View Best" toggle button rect
    btn_w, btn_h = 110, 26
    btn_x = box_x + box_w - btn_w - 6
    btn_y = box_y + 7
    btn_rect = pygame.Rect(btn_x, btn_y, btn_w, btn_h)

    # Mouse hover state
    mouse_pos = pygame.mouse.get_pos()
    is_hover = btn_rect.collidepoint(mouse_pos)

    # Dynamic button style based on state
    if only_view_best:
        bg_col = (0, 180, 80) if not is_hover else (0, 210, 100)
        label_text = "Only Best: ON"
    else:
        bg_col = (50, 50, 50) if not is_hover else (80, 80, 80)
        label_text = "Only Best: OFF"

    pygame.draw.rect(screen, bg_col, btn_rect, border_radius=4)
    pygame.draw.rect(screen, (220, 220, 220), btn_rect, 1, border_radius=4)

    # Render button text centered
    btn_txt = population_font.render(label_text, True, (255, 255, 255))
    screen.blit(btn_txt, btn_txt.get_rect(center=btn_rect.center))

    return btn_rect


def message(msg, col, new_hs):
    """Render Game Over dialog screen."""
    screen.fill((0, 0, 0))
    hs_str = f"High score: {high_score} NEW HIGH SCORE!" if new_hs else f"High score: {high_score}"

    l_hs = score_font.render(hs_str, True, (255, 255, 255))
    l_msg = font.render(msg, True, col)
    l_r = score_font.render("Press R to restart", True, (255, 255, 255))
    l_e = score_font.render("Press ESC to quit", True, (255, 255, 255))

    cx = SCREEN_WIDTH // 2
    screen.blit(l_hs, (10, 10))
    screen.blit(l_msg, l_msg.get_rect(center=(cx, int(100 * SCREEN_SIZE_MULT))))
    screen.blit(l_r, l_r.get_rect(center=(cx, int(170 * SCREEN_SIZE_MULT))))
    screen.blit(l_e, l_e.get_rect(center=(cx, int(210 * SCREEN_SIZE_MULT))))
    pygame.display.update()


# 6. SINGLE-AGENT GAME ENGINE (PLAYER / A* / RL SINGLE)

def save_and_exit():
    """Persist high score & RL progress, then terminate the process.

    Pulled out because the single-player loop hit the same three-line
    shutdown sequence in three separate places (window close, ESC during
    play, ESC/close on the game-over screen).
    """
    with HIGHSCORE_FILE.open("w") as f:
        f.write(str(high_score))
    save_RL_progress()
    pygame.quit()
    quit()


def game():
    global high_score

    random.seed(AI_RANDOM_SEED)
    controller_rng = random.Random(AI_RANDOM_SEED)

    try:
        with HIGHSCORE_FILE.open("r") as f:
            high_score = int(f.read())
    except FileNotFoundError:
        high_score = 0

    pygame.display.set_caption(f"Snake - Mode: {AI_CONFIGERATION}")

    x1, y1 = SCREEN_WIDTH // 2, SCREEN_HEIGHT // 2
    snake = [[x1, y1]]
    snake_length = 1
    direction = "RIGHT"
    speed = 15
    score = 0
    running = True
    frames_elapsed = 0
    foods_collected = 0

    foods = [create_population_food(score)]
    game_over_message = "You lost!"

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                save_RL_progress()
                pygame.quit()
                quit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    save_and_exit()
                if AI_CONFIGERATION == "player":
                    direction = process_player_input(event, direction)

        # Dynamic multi-fruit spawn alignment according to score thresholds
        desired_count = get_desired_food_count(score)
        while len(foods) < desired_count:
            foods.append(create_population_food(score))

        state = get_game_state_for_astar(snake, foods, None, None, speed, direction, score)
        rl_state = get_rl_game_state(state, foods)
        rl_action = None
        ate_food = False
        controller_metrics = {}
        decision_started = time.perf_counter()

        if AI_CONFIGERATION == "safe_random":
            if get_next_safe_random_move is None:
                raise RuntimeError("The safe_random controller is unavailable")
            move = get_next_safe_random_move(
                state,
                rng=controller_rng,
                diagnostics=controller_metrics,
            )
            if move:
                direction = move
        elif AI_CONFIGERATION == "greedy_best_first":
            if get_next_greedy_best_first_move is None:
                raise RuntimeError("The greedy_best_first controller is unavailable")
            move = get_next_greedy_best_first_move(
                state,
                diagnostics=controller_metrics,
            )
            if move:
                direction = move
        elif AI_CONFIGERATION == "astar" and get_next_astar_move:
            move = get_next_astar_move(state)
            if move:
                direction = move
        elif AI_CONFIGERATION == "dijkstra" and get_next_dijkstra_move:
            move = get_next_dijkstra_move(state)
            if move:
                direction = move
        elif AI_CONFIGERATION == "reinforced_learning" and get_next_RL_move:
            rl_action = get_next_RL_move(rl_state)
            if rl_action == 0:
                pass
            elif rl_action in RL_TURNS[direction]:
                direction = RL_TURNS[direction][rl_action]

        decision_time_ms = (time.perf_counter() - decision_started) * 1000.0
        METRICS_RECORDER.record_move(
            mode=AI_CONFIGERATION,
            step=frames_elapsed,
            decision_time_ms=decision_time_ms,
            explored_cells=controller_metrics.get("explored_cells"),
            path_length=controller_metrics.get("path_length"),
            fallback_used=controller_metrics.get("fallback_used"),
            safe_action_count=controller_metrics.get("safe_action_count"),
        )

        state["direction"] = direction

        dx, dy = MOVE_DELTAS[direction]
        x1 += dx * BLOCK_SIZE
        y1 += dy * BLOCK_SIZE
        head = [x1, y1]
        snake.append(head)

        if len(snake) > snake_length:
            del snake[0]

        if head in snake[:-1]:
            game_over_message = f"You bit yourself! Score: {score}"
            running = False
        elif not (0 <= x1 < SCREEN_WIDTH and 0 <= y1 < SCREEN_HEIGHT):
            game_over_message = f"You hit the wall! Score: {score}"
            running = False

        screen.fill((0, 0, 0))
        draw_grid_lines()

        for b in snake:
            pygame.draw.rect(screen, (0, 255, 0), [b[0], b[1], SNAKE_SIZE, SNAKE_SIZE])

        for f_item in foods:
            pygame.draw.rect(screen, f_item["colour"], [f_item["position"][0], f_item["position"][1], FOOD_SIZE, FOOD_SIZE])

        s_rect = pygame.Rect(x1, y1, SNAKE_SIZE, SNAKE_SIZE)
        to_remove = []

        for f_item in foods:
            f_rect = pygame.Rect(f_item["position"][0], f_item["position"][1], FOOD_SIZE, FOOD_SIZE)
            if s_rect.colliderect(f_rect):
                ate_food = True
                score += f_item["points"]
                snake_length += f_item["length_growth"]
                foods_collected += 1
                speed = min(speed + f_item["speed_growth"], MAX_SPEED)
                to_remove.append(f_item)

        for f_item in to_remove:
            foods.remove(f_item)

        if AI_CONFIGERATION == "reinforced_learning" and train_RL_step and rl_action is not None:
            next_state = get_game_state_for_astar(snake, foods, None, None, speed, direction, score)
            train_RL_step(rl_state, rl_action, get_rl_game_state(next_state, foods), not running, ate_food)

        frames_elapsed += 1
        show_score(score, speed, high_score)
        pygame.display.update()
        clock.tick(speed)

    new_hs = score > high_score
    if new_hs:
        high_score = score

    METRICS_RECORDER.record_episode(
        mode=AI_CONFIGERATION,
        score=score,
        max_length=len(snake),
        foods_collected=foods_collected,
        survived=not running,
        duration_frames=frames_elapsed,
        controller_seed=AI_RANDOM_SEED if AI_CONFIGERATION == "safe_random" else None,
    )
    export_metrics("MetricStorage/latest_run.json")

    if AI_CONFIGERATION == "reinforced_learning" and finish_RL_game_with_score:
        finish_RL_game_with_score(score)

    message(game_over_message, (255, 0, 0), new_hs)

    waiting = True
    while waiting:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                save_and_exit()
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    waiting = False
                elif event.key == pygame.K_ESCAPE:
                    save_and_exit()


# 7. MULTI-AGENT RL POPULATION ENGINE

def population_game():
    """Parallel execution loop for 10 RL agents tracking highest achieved score and current best alive agent."""
    global total_iterations

    if (
        get_RL_population_actions is None
        or train_RL_population_step is None
        or finish_RL_population is None
    ):
        raise RuntimeError("Reinforcement-learning population functions are unavailable")

    pop_size = RL_POPULATION_SIZE
    total_iterations = load_total_iterations()

    def spawn_snake(idx):
        start_cell = (10 + (idx % 10) * 6, 15 + (idx // 10) * 12)
        return [list(grid_to_world(start_cell))]

    snakes = [spawn_snake(i) for i in range(pop_size)]
    directions = ["RIGHT"] * pop_size
    scores = [0] * pop_size
    lengths = [1] * pop_size
    speeds = [15] * pop_size
    alive = [True] * pop_size
    respawn_timers = [0] * pop_size
    gen_scores = [0] * pop_size
    gen_done = [False] * pop_size
    target_foods = [[create_population_food(scores[i])] for i in range(pop_size)]
    iterations = 0

    # Session stats tracking for highest score achieved
    highest_run_score = 0
    highest_run_snake_id = None

    # UI View state & persistent button Rect
    only_view_best = False
    btn_rect = pygame.Rect(0, 0, 0, 0)

    while True:
        # Event Pump with mouse click UI handling
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                save_RL_progress()
                pygame.quit()
                quit()
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if btn_rect.collidepoint(event.pos):
                    only_view_best = not only_view_best

        # Maintain per-snake multi-fruit targets based on score milestones
        for i in range(pop_size):
            if alive[i]:
                desired = get_desired_food_count(scores[i])
                while len(target_foods[i]) < desired:
                    target_foods[i].append(create_population_food(scores[i]))

        # Build parallel agent state snapshots
        states = []
        for i in range(pop_size):
            t_list = target_foods[i]
            first_pos = t_list[0]["position"] if t_list else (0, 0)
            st = get_game_state_for_astar(snakes[i], first_pos, None, None, speeds[i], directions[i], scores[i])
            states.append(get_rl_game_state(st, t_list))

        actions = get_RL_population_actions(states)
        prev_alive = alive.copy()

        # Update physical agent states
        for i, s in enumerate(snakes):
            if not alive[i]:
                continue

            turn = RL_TURNS[directions[i]].get(actions[i])
            if turn:
                directions[i] = turn

            dx, dy = MOVE_DELTAS[directions[i]]
            head = [s[-1][0] + dx * BLOCK_SIZE, s[-1][1] + dy * BLOCK_SIZE]
            s.append(head)

            if len(s) > lengths[i]:
                del s[0]

            if head in s[:-1] or not (0 <= head[0] < SCREEN_WIDTH and 0 <= head[1] < SCREEN_HEIGHT):
                alive[i] = False
                iterations += 1
                total_iterations += 1
                gen_scores[i] = scores[i]
                gen_done[i] = True
                respawn_timers[i] = 8
                save_total_iterations(total_iterations)

        # Target item pickup checks across multiple fruits & update session highest score
        ate_food = [False] * pop_size
        for i, s in enumerate(snakes):
            if alive[i]:
                s_rect = pygame.Rect(s[-1][0], s[-1][1], SNAKE_SIZE, SNAKE_SIZE)
                to_remove = []
                for tf in target_foods[i]:
                    f_rect = pygame.Rect(tf["position"][0], tf["position"][1], FOOD_SIZE, FOOD_SIZE)
                    if s_rect.colliderect(f_rect):
                        ate_food[i] = True
                        scores[i] += tf["points"]
                        lengths[i] += tf["length_growth"]
                        speeds[i] = min(speeds[i] + tf["speed_growth"], MAX_SPEED)
                        to_remove.append(tf)

                        # Update session highest score achieved
                        if scores[i] > highest_run_score:
                            highest_run_score = scores[i]
                            highest_run_snake_id = i + 1

                for tf in to_remove:
                    target_foods[i].remove(tf)

        # Train step update across population
        next_states = []
        for i in range(pop_size):
            t_list = target_foods[i]
            first_pos = t_list[0]["position"] if t_list else (0, 0)
            st = get_game_state_for_astar(snakes[i], first_pos, None, None, speeds[i], directions[i], scores[i])
            next_states.append(get_rl_game_state(st, t_list))

        dones = [prev_alive[i] and not alive[i] for i in range(pop_size)]
        train_RL_population_step(states, actions, next_states, dones, ate_food)

        # Batch frame render setup
        screen.fill((0, 0, 0))
        draw_grid_lines()

        # Compute current best living index for selective rendering
        alive_idx = [i for i, is_a in enumerate(alive) if is_a]
        best_alive_idx = max(alive_idx, key=lambda i: (scores[i], lengths[i])) if alive_idx else None

        # Filter snake blocks according to view toggle state
        visible_blocks = {}
        for i, s in enumerate(snakes):
            if alive[i]:
                if only_view_best and i != best_alive_idx:
                    continue
                for block in s:
                    pt = tuple(block)
                    if pt not in visible_blocks or len(s) < visible_blocks[pt][0]:
                        visible_blocks[pt] = (len(s), i)

        for pt, (_, i) in visible_blocks.items():
            pygame.draw.rect(screen, RL_COLOURS[i], [pt[0], pt[1], SNAKE_SIZE, SNAKE_SIZE])

        # Filter target items & trajectory lines for active multi-fruits
        for i, tf_list in enumerate(target_foods):
            if alive[i]:
                if only_view_best and i != best_alive_idx:
                    continue
                hx, hy = snakes[i][-1]
                for tf in tf_list:
                    fx, fy = tf["position"]
                    pygame.draw.line(screen, RL_COLOURS[i], (hx + SNAKE_SIZE // 2, hy + SNAKE_SIZE // 2), (fx + FOOD_SIZE // 2, fy + FOOD_SIZE // 2), 1)
                    pygame.draw.rect(screen, tf["colour"], [fx, fy, FOOD_SIZE, FOOD_SIZE])
                    pygame.draw.rect(screen, RL_COLOURS[i], [fx, fy, FOOD_SIZE, FOOD_SIZE], 1)
                if tf_list:
                    fx, fy = tf_list[0]["position"]
                    lbl = population_font.render(f"S{i + 1} ({len(tf_list)}x)", True, RL_COLOURS[i])
                    screen.blit(lbl, (fx, fy - 14))

        show_score(max(scores) if scores else 0, max(speeds) if speeds else 15, high_score)

        # Draw bottom HUD & acquire updated toggle button hit box
        btn_rect = show_population_stats(
            scores, lengths, alive, target_foods, iterations, total_iterations, speeds, high_score,
            only_view_best, highest_run_score, highest_run_snake_id
        )

        pygame.display.update()
        clock.tick(max(speeds) if speeds else 15)

        # Respawn queue resolution (resets agent score to 0 on death/respawn)
        for i in range(pop_size):
            if not alive[i]:
                if respawn_timers[i] > 0:
                    respawn_timers[i] -= 1
                else:
                    snakes[i] = spawn_snake(i)
                    directions[i] = "RIGHT"
                    lengths[i] = 1
                    speeds[i] = 15
                    scores[i] = 0
                    target_foods[i] = [create_population_food(scores[i])]
                    alive[i] = True

        # Genetic Evolution step on full generation completion
        if all(gen_done):
            finish_RL_population(gen_scores)
            export_metrics("MetricStorage/latest_run.json")
            gen_scores = [0] * pop_size
            gen_done = [False] * pop_size


# 8. APPLICATION ENTRYPOINT

if __name__ == "__main__":
    while True:
        if AI_CONFIGERATION == "reinforced_learning":
            population_game()
        else:
            game()