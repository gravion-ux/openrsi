"""Keep task identities distinct without rewriting the published Phase 4 archive."""

from __future__ import annotations

import gzip
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Iterable

from model_rsi.protocol import VerifiableTask


def distinct_task_ids(tasks: list[VerifiableTask]) -> list[VerifiableTask]:
    """Name different contexts of a repeated case/cycle/batch by prompt digest.

    Preserve input order for seeded evaluation and leave unambiguous IDs alone.
    An exact repeat is a data error, since counting it could reweight evaluation.
    """
    counts = Counter(t.task_id for t in tasks)
    result = []
    seen = set()
    for task in tasks:
        if counts[task.task_id] > 1:
            suffix = sha256(task.prompt.encode("utf-8")).hexdigest()[:16]
            task = task.model_copy(update={"task_id": f"{task.task_id}_{suffix}"})
        if task.task_id in seen:
            raise ValueError(f"Duplicate task with indistinguishable context: {task.task_id}")
        seen.add(task.task_id)
        result.append(task)
    return result


def load_flywheel_gz(path: str | Path) -> list[VerifiableTask]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return distinct_task_ids([VerifiableTask.model_validate_json(s) for s in f if s.strip()])


def _case_id(raw: object) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("Missing case_id")
    return raw.strip()


def audit_splits(
    tasks: Iterable[VerifiableTask], patches: Iterable[dict], starter_ids: set[str]
) -> dict[str, int]:
    """Fail on incomplete inputs or cross-split contamination, even under python -O."""
    groups: dict[str, set[str]] = {name: set() for name in ("train", "val", "held_out")}
    seen = set()
    for task in tasks:
        if task.task_id in seen:
            raise ValueError(f"Duplicate task_id: {task.task_id}")
        seen.add(task.task_id)
        if task.split not in groups:
            raise ValueError(f"Unexpected split: {task.split}")
        case = _case_id(task.metadata.get("case_id"))
        if "case_id" in task.verifier_spec and _case_id(task.verifier_spec["case_id"]) != case:
            raise ValueError(f"Mismatched case IDs for {task.task_id}")
        groups[task.split].add(case)

    groups["starter"] = {_case_id(cid) for cid in starter_ids}
    owners = {}
    for split, cases in groups.items():
        if not cases:
            raise ValueError(f"Empty {split} split")
        for case in sorted(cases):
            if case in owners:
                raise ValueError(f"{owners[case]}/{split} overlap: {case}")
            owners[case] = split

    patch_ids = {_case_id(row.get("case_id")) for row in patches}
    if not patch_ids or not patch_ids.issubset(groups["train"]):
        raise ValueError("Patch data must be nonempty and contain only training cases")
    return {name: len(cases) for name, cases in groups.items()} | {"patch_train": len(patch_ids)}


def compare_ablation_records(
    control: dict[str, object],
    treatment: dict[str, object],
    *,
    label: str = "ablation",
) -> dict[str, object]:
    """Compare a predefined control vs treatment ablation row on matching suite/denominators."""
    for key in ("suite", "seed_group", "total_probes"):
        if control.get(key) != treatment.get(key):
            raise ValueError(
                f"Cannot compare {label}: mismatched {key} "
                f"({control.get(key)!r} vs {treatment.get(key)!r})"
            )
    ctrl_score = float(control["official_score"])
    trt_score = float(treatment["official_score"])
    return {
        "label": label,
        "suite": str(control["suite"]),
        "seed_group": str(control["seed_group"]),
        "total_probes": int(control["total_probes"]),
        "control_tag": str(control.get("tag", control.get("model_label", "control"))),
        "treatment_tag": str(treatment.get("tag", treatment.get("model_label", "treatment"))),
        "control_score": ctrl_score,
        "treatment_score": trt_score,
        "delta_points": round(100.0 * (trt_score - ctrl_score), 2),
    }


def audit_holdout_tasks(tasks: Iterable[VerifiableTask]) -> dict[str, int]:
    """Verify held-out flywheel batches exist, are disjoint from train/val, and count probes."""
    by_split: dict[str, set[str]] = {"train": set(), "val": set(), "held_out": set()}
    ho_rows = 0
    ho_probes = 0
    for task in tasks:
        if task.split not in by_split:
            raise ValueError(f"Unexpected split in flywheel tasks: {task.split}")
        cid = _case_id(task.metadata.get("case_id"))
        by_split[task.split].add(cid)
        if task.split == "held_out":
            ho_rows += 1
            probes = task.verifier_spec.get("probes") or []
            if not probes:
                raise ValueError(f"Held-out task {task.task_id} has no probes")
            ho_probes += len(probes)

    if not by_split["held_out"]:
        raise ValueError("No held_out cases found")
    if not by_split["held_out"].isdisjoint(by_split["train"]):
        raise ValueError("held_out overlaps train")
    if not by_split["held_out"].isdisjoint(by_split["val"]):
        raise ValueError("held_out overlaps val")
    return {
        "held_out_cases": len(by_split["held_out"]),
        "held_out_rows": ho_rows,
        "held_out_probes": ho_probes,
    }
