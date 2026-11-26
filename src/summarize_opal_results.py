from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


OPAL_METHODS = (
    "opal_base", "opal_logit_kd", "opal_repr_kd",
    "opal_heterogeneity", "opal_cvr",
)
KEY_BASELINES = (
    "global", "shared_residual", "hamur", "sdsp",
    "naive_sequential", "ewc", "experience_replay",
)
METRICS = (
    "target_auc", "target_nll", "target_pr_auc", "target_brier",
    "target_ece_15", "item_spearman", "source_forgetting_auc",
    "target_return_forgetting_auc", "mean_bidirectional_forgetting_auc",
    "memory_state_count", "memory_tensor_bytes", "runtime_seconds",
    "model_parameters",
)


def _nested(value: dict, *path: str):
    for name in path:
        if not isinstance(value, dict):
            return None
        value = value.get(name)
    return value


def _row(summary: dict, seed: int) -> dict:
    primary = summary["primary_metrics"]
    continual = _nested(summary, "result", "continual") or {}
    memory = _nested(summary, "result", "memory") or {}
    return {
        "seed": seed,
        "shots": int(summary["shots"]),
        "method": summary["method"],
        "target_auc": primary.get("auc"),
        "target_nll": primary.get("nll"),
        "target_pr_auc": primary.get("pr_auc"),
        "target_brier": primary.get("brier"),
        "target_ece_15": primary.get("ece_15"),
        "item_spearman": _nested(primary, "item_metrics", "spearman"),
        "source_forgetting_auc": continual.get("source_forgetting_after_target_auc"),
        "target_return_forgetting_auc": continual.get(
            "target_forgetting_after_source_return_auc"
        ),
        "mean_bidirectional_forgetting_auc": continual.get(
            "mean_bidirectional_forgetting_auc"
        ),
        "memory_state_count": memory.get("state_count"),
        "memory_tensor_bytes": memory.get("tensor_bytes"),
        "runtime_seconds": summary.get("runtime_seconds"),
        "model_parameters": _nested(summary, "result", "model_parameters"),
    }


def _read_summary(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_opal(root: Path) -> tuple[list[dict], list[tuple[Path, dict]]]:
    rows, records = [], []
    for seed in (2026, 2027, 2028):
        for shots in (0, 5):
            for method in OPAL_METHODS:
                path = root / f"seed{seed}" / f"k{shots}" / method / "summary.json"
                summary = _read_summary(path)
                rows.append(_row(summary, seed))
                records.append((path, summary))
    return rows, records


def _load_baselines(roots: dict[int, Path]) -> list[dict]:
    rows = []
    for seed, root in roots.items():
        for shots in (0, 5):
            for method in KEY_BASELINES:
                path = root / f"k{shots}" / method / "summary.json"
                rows.append(_row(_read_summary(path), seed))
    return rows


def _load_equal_replay(root: Path) -> list[dict]:
    rows = []
    for seed in (2026, 2027, 2028):
        for shots in (0, 5):
            path = root / f"seed{seed}" / f"k{shots}" / "experience_replay" / "summary.json"
            row = _row(_read_summary(path), seed)
            row["method"] = "replay_equal_opal_bytes"
            rows.append(row)
    return rows


def _mean_std(values: list[float | int | None]) -> tuple[float | None, float | None]:
    clean = np.asarray([float(value) for value in values if value is not None], dtype=np.float64)
    if not len(clean):
        return None, None
    return float(clean.mean()), float(clean.std(ddof=1)) if len(clean) > 1 else 0.0


def _aggregate(rows: list[dict]) -> list[dict]:
    groups: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(str(row["method"]), int(row["shots"]))].append(row)
    output = []
    for (method, shots), values in sorted(groups.items(), key=lambda item: (item[0][1], item[0][0])):
        result = {"method": method, "shots": shots, "seeds": len(values)}
        for metric in METRICS:
            mean, std = _mean_std([row.get(metric) for row in values])
            result[f"{metric}_mean"] = mean
            result[f"{metric}_std"] = std
        output.append(result)
    return output


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _finite_json(value) -> bool:
    if isinstance(value, dict):
        return all(_finite_json(item) for item in value.values())
    if isinstance(value, list):
        return all(_finite_json(item) for item in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def _audit(
    opal_root: Path,
    opal_records: list[tuple[Path, dict]],
    baseline_rows: list[dict],
    equal_rows: list[dict],
) -> dict:
    problems: list[str] = []
    stage_count = 0
    positive_gradient_records = 0
    memory_files = 0
    for summary_path, summary in opal_records:
        run_dir = summary_path.parent
        details_path = run_dir / "training_details.json"
        memory_path = run_dir / "product_state_memory.npz"
        memory_manifest = run_dir / "product_state_memory.json"
        for path in (details_path, memory_path, memory_manifest, run_dir / "model_final.pt"):
            if not path.exists():
                problems.append(f"missing:{path}")
        if memory_path.exists() and memory_manifest.exists():
            memory_files += 1
        details = _read_summary(details_path)
        if len(details) != 3:
            problems.append(f"stage_count:{details_path}:{len(details)}")
        stage_count += len(details)
        for stage in details:
            if len(stage.get("history", [])) != 1:
                problems.append(f"epoch_count:{details_path}:{stage.get('stage')}")
            if stage.get("memory_contains_raw_events") is not False:
                problems.append(f"raw_memory_flag:{details_path}:{stage.get('stage')}")
            for epoch in stage.get("history", []):
                gradient = epoch.get("gradient_transform") or {}
                if gradient.get("opal_shared_gradient_norm_before_scaling", 0.0) > 0:
                    positive_gradient_records += 1
        memory = _nested(summary, "result", "memory") or {}
        if memory.get("contains_raw_events") is not False:
            problems.append(f"summary_raw_memory:{summary_path}")
        config = summary.get("config") or {}
        expected = {
            "epochs": 1,
            "opal_logit_weight": 0.05,
            "opal_representation_weight": 0.01,
            "opal_alignment_weight": 0.001,
            "opal_heterogeneity_weight": 0.001,
            "opal_orthogonal_weight": 0.0001,
            "opal_temperature": 2.0,
            "opal_shared_gradient_scale": 0.25,
        }
        for name, value in expected.items():
            if config.get(name) != value:
                problems.append(f"config:{summary_path}:{name}={config.get(name)}")
        if not _finite_json(summary) or not _finite_json(details):
            problems.append(f"non_finite:{run_dir}")
        log_path = run_dir / "run.log"
        if log_path.exists():
            lowered = log_path.read_text(encoding="utf-8", errors="replace").lower()
            for token in ("traceback", "out of memory", "runtimeerror", "nan"):
                if token in lowered:
                    problems.append(f"log_token:{log_path}:{token}")

    first_k0 = opal_records[0][1]
    first_k5 = next(summary for _, summary in opal_records if summary["shots"] == 5)
    protocol0 = Path(first_k0["config"]["protocol_dir"])
    protocol5 = Path(first_k5["config"]["protocol_dir"])
    paired_arrays = {}
    for name in ("test_entities", "test_target", "test_source", "train_source"):
        equal = np.array_equal(
            np.load(protocol0 / f"{name}.npy", mmap_mode="r"),
            np.load(protocol5 / f"{name}.npy", mmap_mode="r"),
        )
        paired_arrays[name] = bool(equal)
        if not equal:
            problems.append(f"unpaired:{name}")
    support = np.load(protocol5 / "support_target.npy", mmap_mode="r")
    cohort = np.load(protocol5 / "test_entities.npy", mmap_mode="r")
    if len(support) != 5 * len(cohort):
        problems.append(f"support_count:{len(support)}!={5 * len(cohort)}")

    if len(baseline_rows) != 42:
        problems.append(f"baseline_rows:{len(baseline_rows)}")
    if len(equal_rows) != 6:
        problems.append(f"equal_replay_rows:{len(equal_rows)}")
    return {
        "passed": not problems,
        "problems": problems,
        "opal_summaries": len(opal_records),
        "opal_stages": stage_count,
        "opal_memory_files": memory_files,
        "positive_shared_gradient_records": positive_gradient_records,
        "paired_arrays": paired_arrays,
        "k5_support_rows": int(len(support)),
        "cohort_products": int(len(cohort)),
        "baseline_rows": len(baseline_rows),
        "equal_byte_replay_rows": len(equal_rows),
    }


def _lookup(rows: list[dict], method: str, shots: int) -> dict:
    return next(row for row in rows if row["method"] == method and row["shots"] == shots)


def _fmt(value: float | None, digits: int = 6) -> str:
    return "-" if value is None else f"{float(value):.{digits}f}"


def _pm(row: dict, metric: str) -> str:
    return f"{_fmt(row.get(metric + '_mean'))} ± {_fmt(row.get(metric + '_std'))}"


def _report(
    opal: list[dict], baselines: list[dict], equal_replay: list[dict],
    raw_opal: list[dict], audit: dict,
) -> tuple[dict, str]:
    combined_baselines = baselines + equal_replay
    full = {shots: _lookup(opal, "opal_cvr", shots) for shots in (0, 5)}
    replay = {shots: _lookup(baselines, "experience_replay", shots) for shots in (0, 5)}
    gains = []
    for seed in (2026, 2027, 2028):
        auc0 = next(row["target_auc"] for row in raw_opal if row["seed"] == seed and row["shots"] == 0 and row["method"] == "opal_cvr")
        auc5 = next(row["target_auc"] for row in raw_opal if row["seed"] == seed and row["shots"] == 5 and row["method"] == "opal_cvr")
        gains.append({"seed": seed, "auc_gain": float(auc5 - auc0)})
    acceptance = {
        "target_auc_at_least_replay_50k": all(
            full[k]["target_auc_mean"] >= replay[k]["target_auc_mean"] for k in (0, 5)
        ),
        "forgetting_below_replay_50k": all(
            full[k]["mean_bidirectional_forgetting_auc_mean"]
            < replay[k]["mean_bidirectional_forgetting_auc_mean"] for k in (0, 5)
        ),
        "target_auc_at_least_equal_byte_replay": all(
            full[k]["target_auc_mean"]
            >= _lookup(equal_replay, "replay_equal_opal_bytes", k)["target_auc_mean"]
            for k in (0, 5)
        ),
        "forgetting_below_equal_byte_replay": all(
            full[k]["mean_bidirectional_forgetting_auc_mean"]
            < _lookup(equal_replay, "replay_equal_opal_bytes", k)[
                "mean_bidirectional_forgetting_auc_mean"
            ] for k in (0, 5)
        ),
        "memory_below_2mb": all(full[k]["memory_tensor_bytes_mean"] < 2_000_000 for k in (0, 5)),
        "positive_mean_k5_gain": float(np.mean([item["auc_gain"] for item in gains])) > 0,
        "positive_k5_gain_at_least_2_of_3": sum(item["auc_gain"] > 0 for item in gains) >= 2,
        "strong_target_auc": all(full[k]["target_auc_mean"] >= 0.82 for k in (0, 5)),
        "strong_nll": all(full[k]["target_nll_mean"] <= 0.112 for k in (0, 5)),
        "strong_pr_auc": all(full[k]["target_pr_auc_mean"] >= 0.11 for k in (0, 5)),
        "strong_forgetting": all(
            full[k]["mean_bidirectional_forgetting_auc_mean"] <= 0.01 for k in (0, 5)
        ),
        "strong_item_spearman": all(
            full[k]["item_spearman_mean"] >= max(
                _lookup(baselines, "global", k)["item_spearman_mean"],
                _lookup(baselines, "sdsp", k)["item_spearman_mean"],
            ) for k in (0, 5)
        ),
    }
    summary = {
        "audit": audit,
        "frozen_configuration": {
            "epochs_per_stage": 1,
            "logit_weight": 0.05,
            "representation_weight": 0.01,
            "alignment_weight": 0.001,
            "heterogeneity_weight": 0.001,
            "orthogonal_weight": 0.0001,
            "temperature": 2.0,
            "shared_gradient_scale_after_source": 0.25,
            "domain_adapter_activation": "from first cross-domain stage",
        },
        "opal": opal,
        "key_baselines": baselines,
        "equal_byte_replay": equal_replay,
        "paired_k5_auc_gains": gains,
        "mean_k5_auc_gain": float(np.mean([item["auc_gain"] for item in gains])),
        "acceptance": acceptance,
    }
    lines = [
        "# OPAL-CVR private exact-overlap results (2026-08-31)", "",
        "## Outcome", "",
        f"Audit passed: **{audit['passed']}**. Formal OPAL runs: {audit['opal_summaries']}; "
        f"stages: {audit['opal_stages']}; failures found: {len(audit['problems'])}.", "",
        "Frozen on the isolated Aug 20–24 development protocol: one epoch per stage; "
        "loss weights 0.05/0.01/0.001/0.001/0.0001; temperature 2; shared-gradient "
        "scale 0.25 after source; platform adapters activate only after the first switch.", "",
        "## Three-seed OPAL ablations", "",
        "| Shot | Method | Target AUC | NLL | PR-AUC | Item Spearman | Mean forgetting | Memory bytes |",
        "|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in opal:
        lines.append(
            f"| {row['shots']} | {row['method']} | {_pm(row, 'target_auc')} | "
            f"{_pm(row, 'target_nll')} | {_pm(row, 'target_pr_auc')} | "
            f"{_pm(row, 'item_spearman')} | "
            f"{_pm(row, 'mean_bidirectional_forgetting_auc')} | "
            f"{_fmt(row['memory_tensor_bytes_mean'], 0)} |"
        )
    lines.extend([
        "", "## Key three-seed baselines", "",
        "| Shot | Method | Target AUC | NLL | PR-AUC | Mean forgetting |",
        "|---:|---|---:|---:|---:|---:|",
    ])
    selected = {"global", "hamur", "sdsp", "naive_sequential", "ewc", "experience_replay", "replay_equal_opal_bytes"}
    for row in combined_baselines:
        if row["method"] in selected:
            lines.append(
                f"| {row['shots']} | {row['method']} | {_pm(row, 'target_auc')} | "
                f"{_pm(row, 'target_nll')} | {_pm(row, 'target_pr_auc')} | "
                f"{_pm(row, 'mean_bidirectional_forgetting_auc')} |"
            )
    lines.extend([
        "", "## Acceptance checks", "",
        *[f"- {name}: **{value}**" for name, value in acceptance.items()],
        "",
        "Paired k=5 AUC gains: " + ", ".join(
            f"seed {item['seed']}: {item['auc_gain']:+.6f}" for item in gains
        ) + f"; mean: {summary['mean_k5_auc_gain']:+.6f}.", "",
        "OPAL memory stores aggregate counts/CVR statistics and FP16 product states only; "
        "it contains no event rows. Tensor payload is measured from serialized arrays. "
        "The equal-byte Replay comparator uses 1,388 rows for k=0 and 1,959 for k=5 "
        "at 356 tensor bytes per event row.", "",
        "## Limitations", "",
        "This is an eight-day private snapshot and a three-stage replayed stream, not a "
        "long-running online deployment. Formal test labels were used only after the "
        "development configuration was frozen. Product/item metrics are observational and "
        "do not establish causal platform heterogeneity.", "",
    ])
    return summary, "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit and summarize OPAL private experiments")
    parser.add_argument("--opal-root", type=Path, required=True)
    parser.add_argument("--baseline-seed2026-root", type=Path, required=True)
    parser.add_argument("--baseline-seed2027-root", type=Path, required=True)
    parser.add_argument("--baseline-seed2028-root", type=Path, required=True)
    parser.add_argument("--equal-replay-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    raw_opal, records = _load_opal(args.opal_root)
    raw_baselines = _load_baselines({
        2026: args.baseline_seed2026_root,
        2027: args.baseline_seed2027_root,
        2028: args.baseline_seed2028_root,
    })
    raw_equal = _load_equal_replay(args.equal_replay_root)
    opal = _aggregate(raw_opal)
    baselines = _aggregate(raw_baselines)
    equal = _aggregate(raw_equal)
    audit = _audit(args.opal_root, records, raw_baselines, raw_equal)
    summary, markdown = _report(opal, baselines, equal, raw_opal, audit)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(args.output_dir / "opal_v2_three_seed.csv", opal)
    _write_csv(args.output_dir / "key_baselines_three_seed.csv", baselines)
    _write_csv(args.output_dir / "equal_byte_replay_three_seed.csv", equal)
    (args.output_dir / "OPAL_CVR_PRIVATE_RESULTS_20260831.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.output_dir / "OPAL_CVR_PRIVATE_RESULTS_20260831.md").write_text(
        markdown, encoding="utf-8"
    )
    (args.output_dir / "audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "audit": audit,
        "acceptance": summary["acceptance"],
        "mean_k5_auc_gain": summary["mean_k5_auc_gain"],
    }, ensure_ascii=False, indent=2))
    if not audit["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
