import unittest

import torch

from reinforced_learning import (
    Linear_QNet,
    QTrainer,
    RLPopulation,
    SnakeAgent,
    _masked_max_next_q,
    get_shaped_reward,
)


class ReinforcedLearningTests(unittest.TestCase):
    def test_bellman_bootstrap_ignores_unsafe_actions(self):
        next_q_values = torch.tensor([[4.0, 100.0, 3.0], [9.0, 8.0, 7.0]])
        next_states = torch.zeros((2, 17))
        next_states[0, 1] = 1.0
        next_states[1, :3] = 1.0

        values = _masked_max_next_q(next_q_values, next_states)

        torch.testing.assert_close(values, torch.tensor([4.0, 0.0]))

    def test_target_network_syncs_only_when_requested(self):
        model = Linear_QNet(17, 8, 3)
        trainer = QTrainer(model)

        with torch.no_grad():
            next(model.parameters()).add_(1.0)
        self.assertFalse(
            torch.equal(next(model.parameters()), next(trainer.target_model.parameters()))
        )

        trainer.sync_target_model()

        for online, target in zip(model.parameters(), trainer.target_model.parameters()):
            torch.testing.assert_close(online, target)

    def test_reward_does_not_give_positive_reward_for_standing_still(self):
        state = {"head": (2, 2), "food": (8, 8), "food_points": 3, "food_speed": 0}

        self.assertEqual(get_shaped_reward(state, state), -0.01)

    def test_population_wraps_using_its_actual_size(self):
        class Agent:
            def train_long_memory(self):
                pass

        population = RLPopulation.__new__(RLPopulation)
        population.agents = [Agent(), Agent(), Agent()]
        population.agent_index = 2
        population.fitness = [0, 0, 0]
        population.evolve = lambda: None
        population.save = lambda: None

        population.finish_game(5)

        self.assertEqual(population.agent_index, 0)

    def test_evolution_syncs_mutated_agent_target_network(self):
        population = RLPopulation.__new__(RLPopulation)
        population.agents = [
            SnakeAgent(17, 8, 3, load_model=False)
            for _ in range(3)
        ]
        population.fitness = [0, 1, 2]

        population.evolve()

        mutated_agent = population.agents[0]
        self.assertEqual(mutated_agent.trainer.training_steps, 0)
        for online, target in zip(
            mutated_agent.model.parameters(),
            mutated_agent.trainer.target_model.parameters(),
        ):
            torch.testing.assert_close(online, target)


if __name__ == "__main__":
    unittest.main()