from pathlib import Path

import pytest
from model_rsi.protocol import VerifiableTask
from model_rsi.tasks.compactbench_rlvr import verify_compactbench_batch
from model_rsi.tasks.flywheel_data import (
    audit_splits,
    distinct_task_ids,
    load_flywheel_gz,
)


def task(name="a", split="train", prompt="example"):
    return VerifiableTask(
        task_id=name, domain="compactbench_flywheel", split=split, prompt=prompt,
        metadata={"case_id": name},
    )


def test_context_variants_are_stable_and_preserve_input():
    original = [task(prompt="one"), task(prompt="two"), task("b")]
    resolved = distinct_task_ids(original)
    assert resolved == list(reversed(distinct_task_ids(original[::-1])))
    assert len({t.task_id for t in resolved}) == 3
    assert original[0].task_id == "a"
    assert resolved[2].task_id == "b"
    with pytest.raises(ValueError, match="indistinguishable"):
        distinct_task_ids([task(), task()])


def test_frozen_flywheel_rows_are_all_addressable():
    path = Path(__file__).resolve().parents[1] / "data/compactbench_flywheel_v1.jsonl.gz"
    tasks = load_flywheel_gz(path)
    assert len({t.task_id for t in tasks}) == len(tasks) == 732
    assert sum(len(t.verifier_spec["probes"]) for t in tasks) == 4659
    for task_row in tasks:
        result = verify_compactbench_batch(task_row, task_row.metadata["gold_response"])
        assert result.passed and result.reward == 1.0, task_row.task_id


@pytest.mark.parametrize("corruption", [
    "empty_id", "empty_train", "empty_starter", "cross_split", "starter_overlap",
    "duplicate", "empty_patches", "patch_leak", "metadata_mismatch", "extra_split",
])
def test_audit_rejects_invalid_data(corruption):
    tasks = [task(), task("b", "val"), task("c", "held_out")]
    patches = [{"case_id": "a"}]
    starter = {"d"}
    assert audit_splits(tasks, patches, starter) == {
        "train": 1, "val": 1, "held_out": 1, "starter": 1, "patch_train": 1,
    }
    if corruption == "empty_id":
        tasks[1].metadata.clear()
    elif corruption == "empty_train":
        tasks.pop(0)
    elif corruption == "empty_starter":
        starter.clear()
    elif corruption == "cross_split":
        tasks[1].metadata["case_id"] = "c"
    elif corruption == "starter_overlap":
        starter.add("c")
    elif corruption == "duplicate":
        tasks.append(task())
    elif corruption == "empty_patches":
        patches.clear()
    elif corruption == "patch_leak":
        patches.append({"case_id": "b"})
    elif corruption == "metadata_mismatch":
        tasks[0].verifier_spec["case_id"] = "b"
    elif corruption == "extra_split":
        tasks.append(task("e", "regression"))
    with pytest.raises(ValueError):
        audit_splits(tasks, patches, starter)
