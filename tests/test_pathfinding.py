import unittest

from astar import get_flood_fill_score, get_next_astar_move
from dijkstra import get_next_dijkstra_move


class PathfindingDecisionTests(unittest.TestCase):
    def test_flood_fill_counts_candidate_head_cell(self):
        score = get_flood_fill_score((2, 2), {(2, 2)}, (5, 5))

        self.assertEqual(score, 25)

    def test_both_controllers_prefer_nearest_food(self):
        state = {
            "snake": [(12, 10), (11, 10), (10, 10)],
            "head_cell": (10, 10),
            "direction": "UP",
            "grid_size": (30, 20),
            "foods": [
                {"cell": (8, 10), "points": 3},
                {"cell": (28, 10), "points": 13},
            ],
        }

        self.assertEqual(get_next_astar_move(state), "LEFT")
        self.assertEqual(get_next_dijkstra_move(state), "LEFT")

    def test_both_controllers_cross_when_only_food_is_distant(self):
        state = {
            "snake": [(10, 10)],
            "head_cell": (10, 10),
            "direction": "UP",
            "grid_size": (30, 20),
            "foods": [{"cell": (28, 10), "points": 3}],
        }

        self.assertEqual(get_next_astar_move(state), "RIGHT")
        self.assertEqual(get_next_dijkstra_move(state), "RIGHT")

    def test_both_controllers_route_around_the_snake_body(self):
        state = {
            "snake": [(4, 4), (4, 3), (3, 3)],
            "head_cell": (3, 3),
            "direction": "LEFT",
            "grid_size": (10, 8),
            "foods": [{"cell": (6, 3), "points": 3}],
        }

        self.assertEqual(get_next_astar_move(state), "UP")
        self.assertEqual(get_next_dijkstra_move(state), "UP")


if __name__ == "__main__":
    unittest.main()