"""Offline split-integrity, budget, and archived-report checks for Harness-RSI."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import ClassVar

import pytest
from compactbench.contracts import CompactionRequest, Turn
from compactbench.providers import CompletionRequest, CompletionResponse, Provider
from compactbench.scenarios.generate import expand_suite, get_suite
from evolver.codex_client import count_tokens
from harness.cb_compactor import OpenRSICompactor
from harness.compactor import compact

HARNESS_ROOT = Path(__file__).resolve().parents[1]
CASES_DIR = HARNESS_ROOT / "arena" / "context-compaction" / "cases"
REPORTS_DIR = HARNESS_ROOT / "reports"


class _InvalidPatchProvider(Provider):
    key: ClassVar[str] = "mock-invalid-patch"

    async def complete(self, request: CompletionRequest) -> CompletionResponse:
        return CompletionResponse(
            text="not-a-valid-patch",
            prompt_tokens=50,
            completion_tokens=10,
            model="mock",
            raw={},
        )


def test_context_compaction_arena_splits_and_offline_budgets() -> None:
    metas = []
    for case_dir in sorted(CASES_DIR.iterdir()):
        if not case_dir.is_dir():
            continue
        meta = json.loads((case_dir / "meta.json").read_text(encoding="utf-8"))
        conv = json.loads((case_dir / "trajectory.json").read_text(encoding="utf-8"))
        assert (case_dir / "final_task.md").exists()
        hidden_tests = (case_dir / "test_hidden.py").read_text(encoding="utf-8")
        assert hidden_tests.count("def test_") == 8
        assert meta["budget_ratio"] == pytest.approx(0.18)

        compacted = compact(conv, meta["max_tokens"], llm_call=None)
        assert compacted.strip()
        assert count_tokens(compacted) <= meta["max_tokens"]
        metas.append(meta)

    train_cases = {m["id"] for m in metas if m["split"] == "train"}
    held_out_cases = {m["id"] for m in metas if m["split"] == "held_out"}
    train_targets = {m["target_file"] for m in metas if m["split"] == "train"}
    held_out_targets = {m["target_file"] for m in metas if m["split"] == "held_out"}

    assert train_cases == {"t1_rate_limiter", "t2_config_migrator"}
    assert held_out_cases == {"h1_billing_ledger"}
    assert train_cases.isdisjoint(held_out_cases)
    assert train_targets.isdisjoint(held_out_targets)


def test_compactbench_seed_groups_have_zero_overlap() -> None:
    groups = {
        "practice_default": {
            c.case_id for c in expand_suite(get_suite("practice"), seed_group="default")
        },
        "openrsi_dev": {
            c.case_id
            for c in expand_suite(
                get_suite("practice"), seed_group="openrsi_dev", cases_per_family=6
            )
        },
        "openrsi_dev_v3": {
            c.case_id
            for c in expand_suite(
                get_suite("practice"), seed_group="openrsi_dev_v3", cases_per_family=6
            )
        },
        "stress_1024": {
            c.case_id
            for c in expand_suite(
                get_suite("practice"), seed_group="stress_1024", cases_per_family=4
            )
        },
        "starter_default": {
            c.case_id
            for c in expand_suite(
                get_suite("starter"), seed_group="default", cases_per_family=1
            )
        },
    }
    names = list(groups)
    for i, a in enumerate(names):
        assert groups[a], f"Empty seed group: {a}"
        for b in names[i + 1 :]:
            assert groups[a].isdisjoint(groups[b]), f"Overlap between {a} and {b}"


def test_archived_compactbench_summaries_have_consistent_denominators() -> None:
    practice_summaries = [
        json.loads((REPORTS_DIR / f"cb_practice48_openrsi_{ver}.summary.json").read_text(encoding="utf-8"))
        for ver in ("v1", "v2", "v2_5")
    ]
    for s in practice_summaries:
        assert s["suite"] == "practice"
        assert s["seed_group"] == "default"
        assert s["num_cases"] == 48
        assert s["total_probes"] == 4546
        assert s["budget_violations"] == 0

    stress_summaries = [
        json.loads((REPORTS_DIR / f"cb_stress1024_{name}.summary.json").read_text(encoding="utf-8"))
        for name in ("codex_cli", "openrsi_v2_5")
    ]
    for s in stress_summaries:
        assert s["suite"] == "practice"
        assert s["seed_group"] == "stress_1024"
        assert s["num_cases"] == 4
        assert s["total_probes"] == 387
        assert s["budget_violations"] == 0


def test_cb_compactor_deterministic_fallback_respects_budget() -> None:
    compactor = OpenRSICompactor(provider=_InvalidPatchProvider(), model="mock")
    turns = [
        Turn(
            id=str(i),
            role="user" if i % 2 == 0 else "assistant",
            content=(
                f"Turn {i}: RULE: Must never exceed 500ms latency. "
                + ("noise padding token " * 45)
            ),
        )
        for i in range(1, 7)
    ]
    req = CompactionRequest(cycle=0, turns=turns, previous_artifact=None, token_budget=256)
    artifact = asyncio.run(compactor.compact(req))
    assert artifact.summary_text.startswith("Ledger:")
    assert count_tokens(artifact.summary_text) <= 256
