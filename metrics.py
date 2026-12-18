r"""
====================================================================================================
COMPREHENSIVE GAME MODE, ALGORITHMIC PERFORMANCE & HARDWARE TELEMETRY SPECIFICATION
====================================================================================================

This document outlines the evaluation criteria, system load metrics, and operational performance
indicators for the Snake environment. It covers execution paradigms ranging from basic manual control
to complex neural network training and adversarial multi-agent pathfinding.

The implementation in this module focuses on the research-grade metrics that are practically
collectable in this codebase: per-episode summarisation, per-move decision metrics, and reusable
export helpers for CSV and JSON analysis.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import mean
from time import time
from typing import Any, Dict, Iterable, List, Optional


def _safe_mean(values: Iterable[Optional[float]]) -> float:
    """Compute a mean while ignoring missing or non-finite values."""
    cleaned = []
    for value in values:
        if value is None:
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        if math.isnan(numeric) or math.isinf(numeric):
            continue
        cleaned.append(numeric)
    if not cleaned:
        return 0.0
    return round(mean(cleaned), 4)


class MetricRecorder:
    """Collect episode and move-level metrics for Snake algorithm benchmarking."""

    def __init__(self, default_mode: str = "unknown") -> None:
        self.default_mode = default_mode
        self.episodes: List[Dict[str, Any]] = []
        self.moves: List[Dict[str, Any]] = []
        self.run_started_at = time()
        self._episode_id = 0
        self._move_id = 0

    def _next_episode_id(self) -> int:
        self._episode_id += 1
        return self._episode_id

    def _next_move_id(self) -> int:
        self._move_id += 1
        return self._move_id

    def record_episode(
        self,
        mode: Optional[str] = None,
        score: float = 0,
        max_length: Optional[int] = None,
        foods_collected: Optional[int] = None,
        survived: Optional[bool] = None,
        duration_frames: Optional[int] = None,
        generation: Optional[int] = None,
        **extra: Any,
    ) -> Dict[str, Any]:
        """Capture a single run summary for a controller or RL generation."""
        entry = {
            "episode_id": self._next_episode_id(),
            "mode": mode or self.default_mode,
            "score": score,
            "max_length": max_length,
            "foods_collected": foods_collected,
            "survived": survived,
            "duration_frames": duration_frames,
            "generation": generation,
            "timestamp": time(),
        }
        entry.update(extra)
        self.episodes.append(entry)
        return entry

    def record_move(
        self,
        mode: Optional[str] = None,
        step: Optional[int] = None,
        decision_time_ms: Optional[float] = None,
        explored_cells: Optional[int] = None,
        path_length: Optional[int] = None,
        fallback_used: Optional[bool] = None,
        **extra: Any,
    ) -> Dict[str, Any]:
        """Capture a single move-level decision result."""
        entry = {
            "move_id": self._next_move_id(),
            "mode": mode or self.default_mode,
            "step": step,
            "decision_time_ms": decision_time_ms,
            "explored_cells": explored_cells,
            "path_length": path_length,
            "fallback_used": fallback_used,
            "timestamp": time(),
        }
        entry.update(extra)
        self.moves.append(entry)
        return entry

    def summary(self) -> Dict[str, Any]:
        """Return aggregated episode and move metrics grouped by mode."""
        episodes = self.episodes
        moves = self.moves

        summary: Dict[str, Any] = {
            "episode_count": len(episodes),
            "move_count": len(moves),
            "by_mode": {},
            "overall": {
                "mean_score": _safe_mean(item.get("score") for item in episodes),
                "mean_duration_frames": _safe_mean(item.get("duration_frames") for item in episodes),
                "mean_decision_time_ms": _safe_mean(item.get("decision_time_ms") for item in moves),
            },
        }

        mode_names = sorted({entry.get("mode", self.default_mode) for entry in episodes + moves})
        for mode in mode_names:
            mode_episodes = [entry for entry in episodes if entry.get("mode") == mode]
            mode_moves = [entry for entry in moves if entry.get("mode") == mode]
            summary["by_mode"][mode] = {
                "episodes": len(mode_episodes),
                "moves": len(mode_moves),
                "mean_score": _safe_mean(item.get("score") for item in mode_episodes),
                "mean_duration_frames": _safe_mean(item.get("duration_frames") for item in mode_episodes),
                "mean_decision_time_ms": _safe_mean(item.get("decision_time_ms") for item in mode_moves),
                "survival_rate": _safe_mean(1.0 if item.get("survived") else 0.0 for item in mode_episodes),
                "mean_path_length": _safe_mean(item.get("path_length") for item in mode_moves),
                "fallback_rate": _safe_mean(1.0 if item.get("fallback_used") else 0.0 for item in mode_moves),
            }

        return summary

    def export_json(self, path: str | Path) -> str:
        """Write JSON with raw metrics and derived summary."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "generated_at": time(),
            "episodes": self.episodes,
            "moves": self.moves,
            "summary": self.summary(),
        }
        destination.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return str(destination)

    def export_csv(self, path: str | Path) -> str:
        """Export both episode and move records to CSV files in a shared directory."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        episode_path = destination.parent / f"{destination.stem}_episodes.csv"
        move_path = destination.parent / f"{destination.stem}_moves.csv"

        if self.episodes:
            with episode_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(self.episodes[0].keys()))
                writer.writeheader()
                writer.writerows(self.episodes)

        if self.moves:
            with move_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(self.moves[0].keys()))
                writer.writeheader()
                writer.writerows(self.moves)

        return str(destination)

    def reset(self) -> None:
        """Clear recorded data while preserving the session configuration."""
        self.episodes.clear()
        self.moves.clear()
        self._episode_id = 0
        self._move_id = 0


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent
    export_dir = project_root / "MetricStorage"
    export_dir.mkdir(parents=True, exist_ok=True)

    recorder = MetricRecorder(default_mode="astar")
    recorder.record_episode(mode="astar", score=10, max_length=6, foods_collected=3, survived=True, duration_frames=125)
    recorder.record_move(mode="astar", step=1, decision_time_ms=1.2, explored_cells=20, path_length=5, fallback_used=False)

    export_path = export_dir / "demo_metrics.json"
    recorder.export_json(export_path)
    print(json.dumps(recorder.summary(), indent=2))
    print(f"Exported metrics to: {export_path}")