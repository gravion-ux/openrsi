"""Offline unit tests for Flywheel probe-subset display in scripts/inspect_results.py."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from inspect_results import format_history_lines


class FlywheelDisplayTests(unittest.TestCase):
    def test_flywheel_separates_249_and_260_probe_subsets(self) -> None:
        hist = json.loads(
            (ROOT / "model-rsi/reports/flywheel_evolution_history.json").read_text(encoding="utf-8")
        )
        lines = format_history_lines("Model-RSI Phase 4/4.2 (Flywheel)", hist)
        joined = "\n".join(lines)
        self.assertIn("249-probe subset (Gen 0-3): base=0.5315 peak=0.5928 (Gen 3)", joined)
        self.assertIn("260-probe subset (Gen 4): held_out=0.5844", joined)
        self.assertIn("no cross-subset delta", joined)

    def test_run1_run2_format_is_unchanged(self) -> None:
        sample = [
            {"generation": 0, "status": "baseline", "held_out_pass_at_1": 0.15},
            {"generation": 1, "status": "promoted", "held_out_pass_at_1": 0.25},
        ]
        lines = format_history_lines("Model-RSI Run 1 (Qwen2.5-1.5B)", sample)
        self.assertEqual(len(lines), 1)
        self.assertIn("base=0.1500 peak=0.2500", lines[0])


if __name__ == "__main__":
    unittest.main()
