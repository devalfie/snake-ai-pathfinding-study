import json
import os
import tempfile
import unittest

from metrics import MetricRecorder


class MetricRecorderTests(unittest.TestCase):
    def test_episode_and_move_recording(self):
        recorder = MetricRecorder()

        episode = recorder.record_episode(
            mode="astar",
            score=12,
            max_length=7,
            foods_collected=4,
            survived=True,
            duration_frames=120,
            generation=1,
        )
        move = recorder.record_move(
            mode="astar",
            step=1,
            decision_time_ms=2.3,
            explored_cells=10,
            path_length=6,
            fallback_used=False,
        )

        self.assertEqual(len(recorder.episodes), 1)
        self.assertEqual(len(recorder.moves), 1)
        self.assertEqual(episode["mode"], "astar")
        self.assertEqual(move["mode"], "astar")
        self.assertEqual(recorder.summary()["episode_count"], 1)

    def test_json_export_contains_metrics(self):
        recorder = MetricRecorder()
        recorder.record_episode(mode="dijkstra", score=20, survived=True)
        recorder.record_move(mode="dijkstra", step=1, decision_time_ms=1.8)

        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = os.path.join(tmpdir, "metrics.json")
            recorder.export_json(json_path)

            with open(json_path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)

            self.assertIn("episodes", payload)
            self.assertIn("moves", payload)
            self.assertEqual(payload["episodes"][0]["mode"], "dijkstra")

    def test_summary_groups_by_mode(self):
        recorder = MetricRecorder()
        recorder.record_episode(mode="astar", score=10, survived=True)
        recorder.record_episode(mode="astar", score=15, survived=False)
        recorder.record_episode(mode="dijkstra", score=8, survived=True)

        summary = recorder.summary()

        self.assertEqual(summary["episode_count"], 3)
        self.assertIn("astar", summary["by_mode"])
        self.assertIn("dijkstra", summary["by_mode"])


if __name__ == "__main__":
    unittest.main()
