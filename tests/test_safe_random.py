import random
import unittest

from astar import _get_safe_move_directions
from safe_random import get_next_safe_random_move


class SafeRandomTests(unittest.TestCase):
    def setUp(self):
        self.state = {
            "snake": [(5, 5), (4, 5), (3, 5)],
            "head_cell": (5, 5),
            "direction": "RIGHT",
            "grid_size": (12, 12),
            "foods": [{"cell": (9, 5)}],
        }

    def test_seeded_controller_returns_a_safe_move_reproducibly(self):
        first = get_next_safe_random_move(self.state, rng=random.Random(17))
        second = get_next_safe_random_move(self.state, rng=random.Random(17))
        safe_moves = _get_safe_move_directions(
            self.state,
            [(3, 5), (4, 5), (5, 5)],
            (5, 5),
        )

        self.assertEqual(first, second)
        self.assertIn(first, safe_moves)
        self.assertNotEqual(first, "LEFT")

    def test_reports_safe_action_count_and_no_fallback(self):
        diagnostics = {}

        move = get_next_safe_random_move(
            self.state,
            rng=random.Random(4),
            diagnostics=diagnostics,
        )

        self.assertIsNotNone(move)
        self.assertGreater(diagnostics["safe_action_count"], 0)
        self.assertFalse(diagnostics["fallback_used"])

    def test_no_snake_has_no_move_and_reports_fallback(self):
        diagnostics = {}

        move = get_next_safe_random_move(
            {"snake": [], "grid_size": (12, 12)},
            rng=random.Random(4),
            diagnostics=diagnostics,
        )

        self.assertIsNone(move)
        self.assertTrue(diagnostics["fallback_used"])


if __name__ == "__main__":
    unittest.main()