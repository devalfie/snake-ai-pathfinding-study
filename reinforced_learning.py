"""Train Snake agents via Deep Q-Learning & genetic algorithms.

Converts state to 17 relative features, predicts 3 relative turns,
trains from shaped rewards, evolves population per generation.
"""

from collections import deque
from copy import deepcopy
from pathlib import Path
import random
import sys

import torch
from torch import nn


# Hyperparameters
MAX_MEMORY = 80_000       # Max replay buffer size
BATCH_SIZE = 512         # Replay training batch size
LEARNING_RATE = 0.0008   # Adam optimiser rate
MODEL_FILE = Path(__file__).parent / "snake_rl_model.pth" # Model checkpoint path
POPULATION_SIZE = 10      # Default agent count per generation
ELITE_COUNT = 2           # Top agents preserved per generation
SPEED_BOOST_WEIGHT = 3.0  # Speed fruit value multiplier
TARGET_UPDATE_INTERVAL = 1000
_population: "RLPopulation | None" = None


def get_population_size():
    """Pull the configured RL snake count from the active game module.

    When the game is launched directly as a script, Python exposes it under
    __main__ rather than the game module name. We therefore check both module
    names so a user-configured population size is respected in either case.
    """
    game_module = sys.modules.get("game") or sys.modules.get("__main__")
    configured_size = getattr(game_module, "RL_POPULATION_SIZE", POPULATION_SIZE)
    return max(1, int(configured_size))


def ensure_population_size(population):
    """Resize an existing population to match the configured snake count."""
    target_size = get_population_size()
    if len(population.agents) == target_size:
        return population

    population.agents = [
        SnakeAgent(17, 256, 3, load_model=False) for _ in range(target_size)
    ]
    population.agent_index = 0
    population.fitness = [0] * target_size
    if _population is population:
        population.load()
    return population

# Grid direction unit vectors (x, y)
DIR_VECTORS = {
    "UP": (0, -1),
    "RIGHT": (1, 0),
    "DOWN": (0, 1),
    "LEFT": (-1, 0),
}

# Probed once at import instead of per-agent - a population spins up
# POPULATION_SIZE agents, and each used to call torch.cuda.is_available()
# in its own __init__.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _masked_max_next_q(next_q_values, next_states):
    unsafe_actions = next_states[:, :3] >= 0.5
    safe_q_values = next_q_values.masked_fill(
        unsafe_actions,
        torch.finfo(next_q_values.dtype).min,
    )
    max_next_q = safe_q_values.max(dim=1).values
    has_safe_action = (~unsafe_actions).any(dim=1)
    return torch.where(has_safe_action, max_next_q, torch.zeros_like(max_next_q))


def set_state(game_state):
    """Convert raw game state into 17 relative network features.

    Inputs: head, food, snake, tail, direction, grid dimensions, food values.
    Returns float list representing danger, direction, target deltas.
    """
    head_x, head_y = game_state["head"]
    food_x, food_y = game_state["food"]
    snake = game_state["snake"]
    snake_set = set(snake)  # Fast O(1) body collision lookup
    dir_str = game_state.get("direction", "UP")
    width = game_state.get("grid_width", 20)
    height = game_state.get("grid_height", 20)
    food_points = game_state.get("food_points", 1)
    food_speed = game_state.get("food_speed", 0)
    tail_x, tail_y = game_state.get("tail", snake[-1])

    # Head forward (dx, dy) & right (rx, ry) vectors
    dx, dy = DIR_VECTORS.get(dir_str, (0, -1))
    rx, ry = -dy, dx  # Rotate 90 deg right

    # Collision check helper (wall/body bounds)
    def is_collision(pt):
        x, y = pt
        if x < 0 or x >= width or y < 0 or y >= height:
            return True
        return pt in snake_set

    # Adjacent relative cells around head
    pt_straight = (head_x + dx, head_y + dy)
    pt_right = (head_x + rx, head_y + ry)
    pt_left = (head_x - rx, head_y - ry)

    # Map target coords to relative orientation via dot product
    def get_relative_directions(tx, ty):
        rel_x, rel_y = tx - head_x, ty - head_y
        fwd = rel_x * dx + rel_y * dy    # Forward vector projection
        side = rel_x * rx + rel_y * ry   # Right vector projection
        return fwd > 0, side > 0, side < 0, fwd < 0

    # Relative position flags
    food_ahead, food_right, food_left, food_behind = get_relative_directions(food_x, food_y)
    tail_ahead, tail_right, tail_left, tail_behind = get_relative_directions(tail_x, tail_y)

    # State vector construction
    state = [
        # Relative danger (straight, right, left)
        is_collision(pt_straight),
        is_collision(pt_right),
        is_collision(pt_left),

        # Compass orientation
        dir_str == "UP",
        dir_str == "RIGHT",
        dir_str == "DOWN",
        dir_str == "LEFT",

        # Relative food orientation & item values
        food_ahead,
        food_right,
        food_left,
        food_behind,
        food_points / 10.0,
        food_speed / 10.0,

        # Relative tail orientation (escape pathing)
        tail_ahead,
        tail_right,
        tail_left,
        tail_behind,
    ]

    return [float(feature) for feature in state]


class Linear_QNet(nn.Module):
    """Linear 2-layer neural network for relative Q-value predictions."""

    def __init__(self, input_size, hidden_size, output_size):
        """Init dense layers."""
        super().__init__()
        self.linear1 = nn.Linear(input_size, hidden_size)
        self.linear2 = nn.Linear(hidden_size, output_size)

    def forward(self, state):
        """Forward pass via ReLU activation."""
        x = torch.relu(self.linear1(state))
        return self.linear2(x)

    def save(self, file_name=MODEL_FILE):
        """Save network weights."""
        torch.save(self.state_dict(), file_name)


class QTrainer:
    """Trainer engine applying Bellman update equation."""

    def __init__(self, model, learning_rate=LEARNING_RATE, gamma=0.9):
        """Init optimiser, loss function, discount factor, compute device."""
        self.model = model
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.optimiser = torch.optim.Adam(model.parameters(), lr=self.learning_rate)
        self.criterion = nn.MSELoss()
        self.device = DEVICE
        self.model.to(self.device)
        self.target_model = deepcopy(self.model).to(self.device)
        self.target_model.eval()
        self.target_model.requires_grad_(False)
        self.training_steps = 0

    def sync_target_model(self):
        """Copy online weights into the frozen Bellman target network."""
        self.target_model.load_state_dict(self.model.state_dict())
        self.target_model.eval()

    def train_step(self, state, action, reward, next_state, done):
        """Vectorized mini-batch Bellman update step."""
        # Convert inputs to tensors on active device
        state_t = torch.tensor(state, dtype=torch.float, device=self.device)
        next_state_t = torch.tensor(next_state, dtype=torch.float, device=self.device)
        action_t = torch.tensor(action, dtype=torch.long, device=self.device)
        reward_t = torch.tensor(reward, dtype=torch.float, device=self.device)
        done_t = torch.tensor(done, dtype=torch.bool, device=self.device)

        # Reshape single step inputs to batch dimension
        if state_t.dim() == 1:
            state_t = state_t.unsqueeze(0)
            next_state_t = next_state_t.unsqueeze(0)
            action_t = action_t.unsqueeze(0)
            reward_t = reward_t.unsqueeze(0)
            done_t = done_t.unsqueeze(0)

        # Forward pass current states
        pred = self.model(state_t)
        target = pred.clone()

        # Compute Q targets: R + gamma * max(Q(s'))
        with torch.no_grad():
            next_pred = self.target_model(next_state_t)
            max_next_q = _masked_max_next_q(next_pred, next_state_t)

        # Terminal state target = raw reward; non-terminal = Bellman equation
        q_target = reward_t + self.gamma * max_next_q * (~done_t)

        # Resolve action indices from one-hot or direct indices
        if action_t.dim() > 1 and action_t.shape[1] > 1:
            action_idx = torch.argmax(action_t, dim=1)
        else:
            action_idx = action_t.squeeze(-1) if action_t.dim() > 1 else action_t

        # Insert target values at executed action indices
        batch_indices = torch.arange(state_t.size(0), device=self.device)
        target[batch_indices, action_idx] = q_target

        # Execute backpropagation
        self.optimiser.zero_grad()
        loss = self.criterion(pred, target)
        loss.backward()
        self.optimiser.step()
        self.training_steps += 1
        if self.training_steps % TARGET_UPDATE_INTERVAL == 0:
            self.sync_target_model()


class SnakeAgent:
    """DQN Agent managing model, memory buffer, exploration rate."""

    def __init__(self, input_size, hidden_size, output_size, load_model=True):
        """Init agent components and restore saved weights if requested."""
        self.model = Linear_QNet(input_size, hidden_size, output_size)
        self.trainer = QTrainer(self.model, learning_rate=LEARNING_RATE, gamma=0.9)
        self.memory = deque(maxlen=MAX_MEMORY)
        self.epsilon = 1.0  # Exploration factor (1 = random, 0 = greedy)
        self.n_games = 0
        self.device = DEVICE  # Same device the trainer already resolved.
        if load_model:
            self.load()

    def load(self):
        """Load checkpoint weights & training parameters."""
        if not MODEL_FILE.exists():
            return

        checkpoint = torch.load(MODEL_FILE, map_location=self.device)
        if "model" not in checkpoint:
            return

        try:
            self.model.load_state_dict(checkpoint["model"])
        except RuntimeError:
            return
        target_state = checkpoint.get("target_model")
        if target_state:
            try:
                self.trainer.target_model.load_state_dict(target_state)
            except RuntimeError:
                self.trainer.sync_target_model()
        else:
            self.trainer.sync_target_model()
        if "optimiser" in checkpoint:
            self.trainer.optimiser.load_state_dict(checkpoint["optimiser"])
        self.trainer.training_steps = checkpoint.get("training_steps", 0)
        self.n_games = checkpoint.get("n_games", 0)
        self.epsilon = checkpoint.get("epsilon", 1.0)

    def save(self):
        """Persist weights, optimiser state, game count & epsilon to disk."""
        torch.save(
            {
                "model": self.model.state_dict(),
                "target_model": self.trainer.target_model.state_dict(),
                "optimiser": self.trainer.optimiser.state_dict(),
                "training_steps": self.trainer.training_steps,
                "n_games": self.n_games,
                "epsilon": self.epsilon,
            },
            MODEL_FILE,
        )

    def remember(self, state, action, reward, next_state, done):
        """Buffer transition; decay exploration factor on game completion."""
        self.memory.append((state, action, reward, next_state, done))
        if done:
            self.n_games += 1
            # Slower decay keeps exploration alive long enough to discover good routes.
            self.epsilon = max(0.05, min(1.0, 1.0 - (self.n_games / 400)))

    def train_short_memory(self, state, action, reward, next_state, done):
        """Train on single step experience."""
        self.trainer.train_step(state, action, reward, next_state, done)

    def train_long_memory(self):
        """Train on random batch sample from replay buffer."""
        if not self.memory:
            return

        mini_sample = (
            random.sample(self.memory, BATCH_SIZE)
            if len(self.memory) > BATCH_SIZE
            else self.memory
        )
        states, actions, rewards, next_states, dones = zip(*mini_sample)
        self.trainer.train_step(states, actions, rewards, next_states, dones)

    def get_action(self, state):
        """Select a safe relative action: [0: straight, 1: right, 2: left]."""
        safe_moves = [idx for idx in range(3) if not state[idx]]

        if random.random() < self.epsilon:
            if random.random() < 0.8:
                heuristic_action = self.get_heuristic_action(state)
                if heuristic_action in safe_moves:
                    return heuristic_action
                return random.choice(safe_moves) if safe_moves else 0
            return random.choice(safe_moves) if safe_moves else 0

        # Run the model, but explicitly rank only safe actions first.
        state0 = torch.tensor(state, dtype=torch.float, device=self.device)
        with torch.no_grad():
            prediction = self.model(state0)

        if safe_moves:
            best_action = max(safe_moves, key=lambda action: prediction[action].item())
            return best_action

        return int(torch.argmax(prediction).item())

    def get_heuristic_action(self, state):
        """Target food using relative directions while avoiding obstacles."""
        danger_straight, danger_right, danger_left = state[:3]
        food_ahead, food_right, food_left = state[7], state[8], state[9]

        scores = [0, 0, 0]
        # Favor turns heading towards food
        if food_ahead:
            scores[0] += 2
        if food_right:
            scores[1] += 2
        if food_left:
            scores[2] += 2

        # Heavily penalize collision paths
        if danger_straight:
            scores[0] -= 100
        if danger_right:
            scores[1] -= 100
        if danger_left:
            scores[2] -= 100

        return max(range(3), key=scores.__getitem__)


class RLPopulation:
    """Genetic population manager running parallel agents."""

    def __init__(self, input_size, hidden_size, output_size):
        """Instantiate agent population and restore saved generation."""
        population_size = get_population_size()
        self.agents = [
            SnakeAgent(input_size, hidden_size, output_size, load_model=False)
            for _ in range(population_size)
        ]
        self.agent_index = 0
        self.fitness = [0] * population_size
        self.load()

    @property
    def current_agent(self):
        """Active agent instance."""
        return self.agents[self.agent_index]

    def load(self):
        """Load population weights from file."""
        if not MODEL_FILE.exists():
            return

        checkpoint = torch.load(MODEL_FILE, map_location=self.current_agent.device)
        saved_agents = checkpoint.get("population")
        population_size = len(self.agents)
        if saved_agents:
            for agent, saved_agent in zip(self.agents, saved_agents):
                try:
                    agent.model.load_state_dict(saved_agent["model"])
                except RuntimeError:
                    continue
                target_state = saved_agent.get("target_model")
                if target_state:
                    try:
                        agent.trainer.target_model.load_state_dict(target_state)
                    except RuntimeError:
                        agent.trainer.sync_target_model()
                else:
                    agent.trainer.sync_target_model()
                if "optimiser" in saved_agent:
                    agent.trainer.optimiser.load_state_dict(saved_agent["optimiser"])
                agent.trainer.training_steps = saved_agent.get("training_steps", 0)
                agent.n_games = saved_agent.get("n_games", 0)
                agent.epsilon = saved_agent.get("epsilon", 1.0)
            self.agent_index = checkpoint.get("agent_index", 0) % population_size
            saved_fitness = list(checkpoint.get("fitness", []))
            self.fitness = (saved_fitness + [0] * population_size)[:population_size]
        elif "model" in checkpoint:
            for agent in self.agents:
                try:
                    agent.model.load_state_dict(checkpoint["model"])
                except RuntimeError:
                    continue
                agent.trainer.sync_target_model()
                agent.n_games = checkpoint.get("n_games", 0)
                agent.epsilon = checkpoint.get("epsilon", 1.0)

    def save(self):
        """Save full population states to file."""
        torch.save(
            {
                "population": [
                    {
                        "model": agent.model.state_dict(),
                        "target_model": agent.trainer.target_model.state_dict(),
                        "optimiser": agent.trainer.optimiser.state_dict(),
                        "training_steps": agent.trainer.training_steps,
                        "n_games": agent.n_games,
                        "epsilon": agent.epsilon,
                    }
                    for agent in self.agents
                ],
                "agent_index": self.agent_index,
                "fitness": self.fitness,
            },
            MODEL_FILE,
        )

    def finish_game(self, score):
        """Train active agent, record score, evolve generation when completed."""
        agent = self.current_agent
        agent.train_long_memory()
        self.fitness[self.agent_index] = score
        self.agent_index = (self.agent_index + 1) % len(self.agents)

        if self.agent_index == 0:
            self.evolve()

        self.save()

    def evolve(self):
        """Preserve elite models, mutate remainder for new generation."""
        population_size = len(self.agents)
        elite_count = min(ELITE_COUNT, population_size)
        ranked_agents = sorted(
            range(population_size),
            key=lambda index: self.fitness[index],
            reverse=True,
        )
        elite_models = [
            {key: value.clone() for key, value in self.agents[index].model.state_dict().items()}
            for index in ranked_agents[:elite_count]
        ]

        # Overwrite non-elites with mutated elite weights
        for position, index in enumerate(ranked_agents[elite_count:]):
            parent = elite_models[position % elite_count]
            mutated_model = {
                key: value + torch.randn_like(value) * 0.01
                for key, value in parent.items()
            }
            self.agents[index].model.load_state_dict(mutated_model)
            self.agents[index].trainer.sync_target_model()
            self.agents[index].trainer.training_steps = 0
            self.agents[index].trainer.optimiser = torch.optim.Adam(
                self.agents[index].model.parameters(), lr=LEARNING_RATE
            )
            self.agents[index].memory.clear()
            self.agents[index].epsilon = 1.0

        self.fitness = [0] * population_size


def _get_population(game_state):
    global _population
    if _population is None:
        _population = RLPopulation(len(set_state(game_state)), 256, 3)
    else:
        ensure_population_size(_population)
    return _population


def get_next_RL_move(game_state):
    """Retrieve predicted relative move for current active agent."""
    state = set_state(game_state)
    return _get_population(game_state).current_agent.get_action(state)


def get_shaped_reward(previous_state, next_state, ate_food=False, done=False):
    """Calculate reward step signal.

    Rewards: food consumption, reducing distance to target.
    Penalties: death/wall collision, increasing distance to target.
    """
    if done:
        return -30.0  # Harsh penalty for death/wall collision

    if ate_food:
        food_value = previous_state.get("food_points", 1) + (
            previous_state.get("food_speed", 0) * SPEED_BOOST_WEIGHT
        )
        return 20.0 + food_value * 0.1

    prev_h, prev_f = previous_state["head"], previous_state["food"]
    next_h, next_f = next_state["head"], next_state["food"]

    prev_dist = abs(prev_h[0] - prev_f[0]) + abs(prev_h[1] - prev_f[1])
    next_dist = abs(next_h[0] - next_f[0]) + abs(next_h[1] - next_f[1])

    if next_dist < prev_dist:
        return 0.2
    if next_dist > prev_dist:
        return -0.2
    return -0.01


def train_RL_step(previous_state, action, next_state, done, ate_food=False):
    """Execute single step online training for active agent."""
    agent = _get_population(next_state).current_agent
    state = set_state(previous_state)
    next_state_vec = set_state(next_state)
    reward = get_shaped_reward(previous_state, next_state, ate_food, done)
    agent.train_short_memory(state, action, reward, next_state_vec, done)
    agent.remember(state, action, reward, next_state_vec, done)


def save_RL_model():
    """Save active population checkpoint."""
    if _population is not None:
        _population.save()


def finish_RL_game():
    """Finalize episode with default score 0."""
    if _population is not None:
        _population.finish_game(0)


def finish_RL_game_with_score(score):
    """Finalize episode with recorded score."""
    if _population is not None:
        _population.finish_game(score)


def get_RL_population_actions(game_states):
    """Query relative move actions for all population agents in parallel mode."""
    if not game_states:
        return []

    population = _get_population(game_states[0])
    action_count = min(len(game_states), len(population.agents))
    return [
        population.agents[idx].get_action(set_state(state))
        for idx, state in enumerate(game_states[:action_count])
    ]


def train_RL_population_step(previous_states, actions, next_states, dones, ate_food):
    """Execute single online training step across entire population."""
    if not previous_states:
        return

    population = _get_population(previous_states[0])
    for idx, agent in enumerate(population.agents[:min(len(previous_states), len(population.agents))]):
        state = set_state(previous_states[idx])
        next_state = set_state(next_states[idx])
        reward = get_shaped_reward(
            previous_states[idx],
            next_states[idx],
            ate_food[idx],
            dones[idx],
        )
        agent.train_short_memory(state, actions[idx], reward, next_state, dones[idx])
        agent.remember(state, actions[idx], reward, next_state, dones[idx])


def finish_RL_population(scores):
    """Replay long memory, assign fitness scores, evolve population, and save."""
    if _population is None:
        return

    population = _population
    for agent, score in zip(population.agents, scores):
        agent.train_long_memory()
        agent.n_games += 1
        agent.epsilon = max(0.05, min(1.0, 1.0 - agent.n_games / 400))

    population.fitness = list(scores)
    population.evolve()
    population.save()