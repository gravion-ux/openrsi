#!/usr/bin/env python3
"""Inspect the checked-in measurements without a provider, GPU or network."""

from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def describe_pair(label, files):
    baseline, candidate = [read_json(ROOT / "harness-rsi/reports" / f"cb_{f}.summary.json") for f in files]
    for key in ("suite", "seed_group", "num_cases", "total_probes"):
        if baseline[key] != candidate[key]:
            raise ValueError(f"Cannot compare {label}: different {key}")
    print(f"{label}  |  {baseline['num_cases']} cases, {baseline['total_probes']} probes")
    for name, record in zip(files, (baseline, candidate)):
        print(f"  {name}  {record['overall_accuracy']:.4f}  "
              f"95% CI [{record['score_ci_low']:.4f}, {record['score_ci_high']:.4f}]  "
              f"full credit {record['correct_probes']}/{record['total_probes']}")
    print(f"  Delta: {100 * (candidate['overall_accuracy'] - baseline['overall_accuracy']):+.2f} points")


def main():
    describe_pair("Practice", ("practice48_openrsi_v1", "practice48_openrsi_v2_5"))
    describe_pair("Stress / 1,024 tokens", ("stress1024_codex_cli", "stress1024_openrsi_v2_5"))
    print("Starter / 2B model")
    for row in read_json(ROOT / "model-rsi/reports/flywheel_ablation_4way.json"):
        count = row.get("full_credit_probes")
        detail = f"full credit {count}/{row['total_probes']}" if count is not None else "full credit not recorded"
        print(f"  {row['tag']:<24} {row['official_score']:.4f}  {row['total_probes']} probes, {detail}")
    cases = defaultdict(set)
    ids = Counter()
    probes = 0
    with gzip.open(ROOT / "model-rsi/data/compactbench_flywheel_v1.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                ids[row["task_id"]] += 1
                cases[row["split"]].add(row["metadata"]["case_id"])
                probes += len(row["verifier_spec"]["probes"])
    print("Archived flywheel data  |  " + "  ".join(f"{k}: {len(cases[k])} cases" for k in ("train", "val", "held_out")))
    print(f"  {sum(ids.values())} task rows, {len(ids)} original task IDs, {probes} probe occurrences")
    print("These are saved measurements. No training or inference was run.")


if __name__ == "__main__":
    main()
