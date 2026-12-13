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


def test_ablation_comparison_scaffolding_and_negative_deltas() -> None:
    import json
    from model_rsi.tasks.flywheel_data import compare_ablation_records

    ablation_path = Path(__file__).resolve().parents[1] / "reports/flywheel_ablation_4way.json"
    rows = json.loads(ablation_path.read_text(encoding="utf-8"))
    by_tag = {r["tag"]: r for r in rows}

    neg = compare_ablation_records(
        by_tag["cell3_gen4_trunc"],
        by_tag["cell4_gen4_harness"],
        label="Gen 4 trunc vs compactor",
    )
    assert neg["suite"] == "starter"
    assert neg["total_probes"] == 102
    assert neg["control_score"] == pytest.approx(0.6155)
    assert neg["treatment_score"] == pytest.approx(0.5278)
    assert neg["delta_points"] == pytest.approx(-8.77)

    # Refuse merging or comparing incompatible suites/denominators
    other_suite = dict(by_tag["cell4_gen4_harness"], suite="practice")
    with pytest.raises(ValueError, match="mismatched suite"):
        compare_ablation_records(by_tag["cell3_gen4_trunc"], other_suite)
    other_probes = dict(by_tag["cell4_gen4_harness"], total_probes=4546)
    with pytest.raises(ValueError, match="mismatched total_probes"):
        compare_ablation_records(by_tag["cell3_gen4_trunc"], other_probes)


def test_cli_audit_splits_and_audit_holdout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import gzip
    from typer.testing import CliRunner
    from model_rsi.cli import app
    from model_rsi.tasks.flywheel_data import audit_holdout_tasks

    model_rsi_root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(model_rsi_root)
    runner = CliRunner()

    res_splits = runner.invoke(app, ["audit-splits"])
    assert res_splits.exit_code == 0, res_splits.output
    assert "SPLIT AUDIT PASSED:" in res_splits.output
    assert "train=36, val=6, held_out=6" in res_splits.output

    res_ho = runner.invoke(app, ["audit-holdout"])
    assert res_ho.exit_code == 0, res_ho.output
    assert "HOLDOUT AUDIT PASSED:" in res_ho.output
    assert "held_out_cases=6, held_out_rows=101, held_out_probes=637" in res_ho.output
    assert "-8.77 pts" in res_ho.output

    # Verify audit-holdout & audit_holdout_tasks reject empty/contaminated held-out
    ho_with_probe = VerifiableTask(
        task_id="x",
        domain="compactbench_flywheel",
        split="held_out",
        prompt="example",
        verifier_spec={"probes": [{"key": "p"}]},
        metadata={"case_id": "x"},
    )
    with pytest.raises(ValueError, match="held_out overlaps train"):
        audit_holdout_tasks([task("x", "train"), ho_with_probe])

    bad_fw = tmp_path / "bad_fw.jsonl.gz"
    with gzip.open(bad_fw, "wt", encoding="utf-8") as f:
        f.write(task("overlap_id", "train").model_dump_json() + "\n")
        f.write(task("overlap_id", "held_out", prompt="different").model_dump_json() + "\n")
    res_bad = runner.invoke(app, ["audit-splits", "--flywheel-gz", str(bad_fw)])
    assert res_bad.exit_code == 1
    assert "SPLIT AUDIT FAILED:" in res_bad.output
