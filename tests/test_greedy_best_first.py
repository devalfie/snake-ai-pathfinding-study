import unittest

from astar import find_path as astar_find_path
from greedy_best_first import find_path, get_next_greedy_best_first_move


class GreedyBestFirstTests(unittest.TestCase):
    def test_routes_around_body_and_avoids_reversal(self):
        state = {
            "snake": [(4, 4), (4, 3), (3, 3)],
            "head_cell": (3, 3),
            "direction": "LEFT",
            "grid_size": (10, 8),
            "foods": [{"cell": (6, 3)}],
        }
        diagnostics = {}

        move = get_next_greedy_best_first_move(state, diagnostics)

        self.assertEqual(move, "UP")
        self.assertGreater(diagnostics["explored_cells"], 0)
        self.assertEqual(diagnostics["path_length"], 5)
        self.assertFalse(diagnostics["fallback_used"])

    def test_heuristic_only_search_can_take_longer_than_astar(self):
        start = (0, 2)
        goal = (6, 6)
        start = (0, 0)
        blocked = {
            (4, 4), (0, 4), (1, 5), (5, 4), (4, 2), (0, 6),
            (0, 2), (5, 6), (6, 0), (1, 6), (4, 1), (3, 5),
        }
        grid_size = (7, 7)

        greedy_path = find_path(start, goal, blocked, grid_size)
        astar_path = astar_find_path(start, goal, blocked, grid_size)

        self.assertEqual(greedy_path[0], start)
        self.assertEqual(greedy_path[-1], goal)
        self.assertGreater(len(greedy_path), len(astar_path))

    def test_no_food_uses_fallback_and_reports_it(self):
        state = {
            "snake": [(5, 5)],
            "head_cell": (5, 5),
            "direction": "RIGHT",
            "grid_size": (12, 12),
            "foods": [],
        }
        diagnostics = {}

        move = get_next_greedy_best_first_move(state, diagnostics)

        self.assertIsNotNone(move)
        self.assertTrue(diagnostics["fallback_used"])
        self.assertIsNone(diagnostics["path_length"])


if __name__ == "__main__":
    unittest.main()