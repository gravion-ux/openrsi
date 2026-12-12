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
