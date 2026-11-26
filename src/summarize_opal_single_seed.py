from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


METRICS = (
    "auc", "nll", "pr_auc", "item_spearman", "source_forgetting",
    "target_return_forgetting", "mean_bidirectional_forgetting",
    "memory_bytes", "adaptation_auc_gain",
)


def _named_path(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("candidate must use LABEL=PATH")
    label, path = value.split("=", 1)
    if not label.strip() or not path.strip():
        raise argparse.ArgumentTypeError("candidate must use non-empty LABEL=PATH")
    return label.strip(), Path(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize single-seed OPAL runs")
    parser.add_argument(
        "--phase",
        choices=("capacity", "parity", "development", "formal"),
        required=True,
    )
    parser.add_argument("--candidate", action="append", type=_named_path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--method", default="opal_cvr")
    parser.add_argument("--reference-method", default="opal_cvr")
    parser.add_argument("--require-zero-target-forgetting", action="store_true")
    parser.add_argument("--min-k5-auc-gain", type=float, default=0.0)
    return parser.parse_args()


def _summary_path(root: Path, seed: int, shots: int, method: str) -> Path:
    candidates = (
        root / f"seed{seed}" / f"k{shots}" / method / "summary.json",
        root / f"k{shots}" / method / "summary.json",
    )
    for path in candidates:
        if path.exists():
            return path
    raise FileNotFoundError(f"No summary.json for seed={seed}, k={shots}, method={method}: {root}")


def _load_row(root: Path, seed: int, shots: int, method: str) -> dict[str, Any]:
    path = _summary_path(root, seed, shots, method)
    summary = json.loads(path.read_text(encoding="utf-8"))
    primary = summary["primary_metrics"]
    result = summary["result"]
    continual = result["continual"]
    memory = result.get("memory", {})
    sideguard = result.get("sideguard", {})
    functionguard = result.get("functionguard", {})
    sparsefisherguard = result.get("sparsefisherguard", {})
    supportreleaseguard = result.get("supportreleaseguard") or {}
    pairedlocalguard = result.get("pairedlocalguard") or {}
    target_forward = continual["target_forward_metrics_before_adaptation"]
    row = {
        "shots": shots,
        "summary_path": str(path),
        "auc": primary["auc"],
        "nll": primary["nll"],
        "pr_auc": primary["pr_auc"],
        "item_spearman": primary["item_metrics"]["spearman"],
        "source_forgetting": continual["source_forgetting_after_target_auc"],
        "target_return_forgetting": continual[
            "target_forgetting_after_source_return_auc"
        ],
        "mean_bidirectional_forgetting": continual[
            "mean_bidirectional_forgetting_auc"
        ],
        "memory_bytes": memory.get("tensor_bytes"),
        "memory_contains_raw_events": memory.get("contains_raw_events"),
        "adaptation_auc_gain": primary["auc"] - target_forward["auc"],
        "adapter_rank": summary["config"].get("adapter_rank"),
        "isolated_adaptation": result.get("isolated_adaptation"),
        "side_width": sideguard.get("side_width"),
        "side_bottleneck": sideguard.get("side_bottleneck"),
        "support_posterior": sideguard.get("support_posterior"),
        "shared_lr_multiplier": functionguard.get("shared_lr_multiplier", sideguard.get("shared_lr_multiplier")),
        "function_anchor_weight": functionguard.get("function_anchor_weight"),
        "shared_gradient_scale": sparsefisherguard.get(
            "shared_gradient_scale", result.get("shared_gradient_scale")
        ),
        "sparse_fisher_topk": sparsefisherguard.get("topk"),
        "sparse_fisher_weight": sparsefisherguard.get("weight"),
        "fisher_batches": sparsefisherguard.get("fisher_batches"),
        "support_release_fraction": supportreleaseguard.get(
            "requested_release_fraction"
        ),
        "support_release_effective_fraction": supportreleaseguard.get(
            "effective_release_fraction"
        ),
        "support_released_coordinates": supportreleaseguard.get(
            "released_coordinates"
        ),
        "support_rows": supportreleaseguard.get("support_rows"),
        "support_batches": supportreleaseguard.get("support_batches"),
        "support_offset_l2": pairedlocalguard.get("support_offset_l2"),
        "support_offset_clip": pairedlocalguard.get("support_offset_clip"),
        "support_offset_entities": pairedlocalguard.get("support_entities"),
        "support_offset_tensor_bytes": pairedlocalguard.get("tensor_bytes"),
        "source_logits_exact_after_offset": pairedlocalguard.get(
            "source_logits_exact_after_offset"
        ),
        "target_auc_before_support_offset": (
            pairedlocalguard.get("target_metrics_before_support_offset") or {}
        ).get("auc"),
        "target_logits_exact": continual.get("target_logits_exact"),
        "target_logits_max_abs_difference": continual.get(
            "target_logits_max_abs_difference"
        ),
    }
    for metric in METRICS:
        value = row.get(metric)
        if value is not None and not math.isfinite(float(value)):
            raise ValueError(f"Non-finite {metric} in {path}")
    return row


def _mean(rows: dict[int, dict[str, Any]], metric: str) -> float:
    return sum(float(rows[shots][metric]) for shots in (0, 5)) / 2.0


def _development_assessment(
    rows: dict[int, dict[str, Any]],
    reference: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    for shots in (0, 5):
        row = rows[shots]
        ref = reference[shots]
        checks[f"k{shots}_auc_guardrail"] = row["auc"] >= ref["auc"] - 0.003
        checks[f"k{shots}_source_forgetting_reduction_20pct"] = (
            row["source_forgetting"] <= ref["source_forgetting"] * 0.8
        )
        checks[f"k{shots}_nll_guardrail"] = row["nll"] <= ref["nll"] + 0.002
        checks[f"k{shots}_pr_auc_guardrail"] = row["pr_auc"] >= ref["pr_auc"] - 0.005
        checks[f"k{shots}_item_spearman_guardrail"] = (
            row["item_spearman"] >= ref["item_spearman"] - 0.01
        )
        checks[f"k{shots}_positive_adaptation"] = row["adaptation_auc_gain"] > 0.0
        checks[f"k{shots}_memory_under_2mb"] = row["memory_bytes"] < 2_000_000
        checks[f"k{shots}_no_raw_event_memory"] = (
            row["memory_contains_raw_events"] is False
        )
    checks["positive_k5_gain"] = rows[5]["auc"] > rows[0]["auc"]
    return {"eligible": all(checks.values()), "checks": checks}


def _capacity_assessment(
    rows: dict[int, dict[str, Any]],
    reference: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    for shots in (0, 5):
        row = rows[shots]
        ref = reference[shots]
        checks[f"k{shots}_auc_guardrail"] = row["auc"] >= ref["auc"] - 0.003
        checks[f"k{shots}_nll_guardrail"] = row["nll"] <= ref["nll"] + 0.002
        checks[f"k{shots}_pr_auc_guardrail"] = (
            row["pr_auc"] >= ref["pr_auc"] - 0.005
        )
        checks[f"k{shots}_item_spearman_guardrail"] = (
            row["item_spearman"] >= ref["item_spearman"] - 0.01
        )
        checks[f"k{shots}_positive_adaptation"] = (
            row["adaptation_auc_gain"] > 0.0
        )
        checks[f"k{shots}_memory_under_2mb"] = (
            row["memory_bytes"] < 2_000_000
        )
        checks[f"k{shots}_no_raw_event_memory"] = (
            row["memory_contains_raw_events"] is False
        )
    checks["positive_k5_gain"] = rows[5]["auc"] > rows[0]["auc"]
    return {"eligible": all(checks.values()), "checks": checks}


def _parity_assessment(
    rows: dict[int, dict[str, Any]],
    reference: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    for shots in (0, 5):
        row = rows[shots]
        ref = reference[shots]
        checks[f"k{shots}_auc_within_0_0005"] = (
            abs(row["auc"] - ref["auc"]) <= 0.0005
        )
        checks[f"k{shots}_nll_within_0_0005"] = (
            abs(row["nll"] - ref["nll"]) <= 0.0005
        )
        checks[f"k{shots}_pr_auc_decline_at_most_0_001"] = (
            row["pr_auc"] >= ref["pr_auc"] - 0.001
        )
        checks[f"k{shots}_item_spearman_decline_at_most_0_002"] = (
            row["item_spearman"] >= ref["item_spearman"] - 0.002
        )
        checks[f"k{shots}_positive_adaptation"] = (
            row["adaptation_auc_gain"] > 0.0
        )
        checks[f"k{shots}_target_logits_exact_after_revisit"] = (
            row["target_logits_exact"] is True
        )
        checks[f"k{shots}_memory_under_2mb"] = row["memory_bytes"] < 2_000_000
        checks[f"k{shots}_no_raw_event_memory"] = (
            row["memory_contains_raw_events"] is False
        )
    checks["positive_k5_gain"] = rows[5]["auc"] > rows[0]["auc"]
    return {"eligible": all(checks.values()), "checks": checks}


def _formal_assessment(
    rows: dict[int, dict[str, Any]],
    reference: dict[int, dict[str, Any]],
    replay: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    checks: dict[str, bool] = {}
    for shots in (0, 5):
        row = rows[shots]
        ref = reference[shots]
        checks[f"k{shots}_auc_guardrail"] = row["auc"] >= ref["auc"] - 0.003
        checks[f"k{shots}_source_forgetting_reduction_30pct"] = (
            row["source_forgetting"] <= ref["source_forgetting"] * 0.7
        )
        checks[f"k{shots}_beats_replay_mean_forgetting"] = (
            row["mean_bidirectional_forgetting"]
            < replay[shots]["mean_bidirectional_forgetting"]
        )
        checks[f"k{shots}_nll_guardrail"] = row["nll"] <= ref["nll"] + 0.002
        checks[f"k{shots}_pr_auc_guardrail"] = row["pr_auc"] >= ref["pr_auc"] - 0.005
        checks[f"k{shots}_item_spearman_guardrail"] = (
            row["item_spearman"] >= ref["item_spearman"] - 0.01
        )
        checks[f"k{shots}_positive_adaptation"] = row["adaptation_auc_gain"] > 0.0
        checks[f"k{shots}_memory_under_2mb"] = row["memory_bytes"] < 2_000_000
        checks[f"k{shots}_no_raw_event_memory"] = (
            row["memory_contains_raw_events"] is False
        )
    checks["positive_k5_gain"] = rows[5]["auc"] > rows[0]["auc"]
    return {
        "eligible": all(checks.values()),
        "strong_forgetting_goal": all(
            rows[shots]["mean_bidirectional_forgetting"] <= 0.01
            for shots in (0, 5)
        ),
        "checks": checks,
    }


def _selection_key(rows: dict[int, dict[str, Any]]) -> tuple[float, ...]:
    return (
        max(rows[shots]["source_forgetting"] for shots in (0, 5)),
        _mean(rows, "mean_bidirectional_forgetting"),
        -_mean(rows, "auc"),
        _mean(rows, "nll"),
        -_mean(rows, "pr_auc"),
        -_mean(rows, "item_spearman"),
    )


def _write_csv(path: Path, candidates: list[dict[str, Any]]) -> None:
    fields = (
        "label", "eligible", "k5_minus_k0_auc", "shots", *METRICS, "adapter_rank",
        "isolated_adaptation", "shared_gradient_scale", "summary_path",
        "side_width", "side_bottleneck", "support_posterior", "shared_lr_multiplier",
        "function_anchor_weight",
        "sparse_fisher_topk", "sparse_fisher_weight", "fisher_batches",
        "support_release_fraction", "support_release_effective_fraction",
        "support_released_coordinates", "support_rows", "support_batches",
        "support_offset_l2", "support_offset_clip", "support_offset_entities",
        "support_offset_tensor_bytes", "source_logits_exact_after_offset",
        "target_auc_before_support_offset",
        "target_logits_exact", "target_logits_max_abs_difference",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for candidate in candidates:
            for shots in (0, 5):
                row = {
                    "label": candidate["label"],
                    "eligible": candidate["eligible"],
                    "k5_minus_k0_auc": candidate["k5_minus_k0_auc"],
                }
                row.update(candidate["rows"][shots])
                writer.writerow({field: row.get(field) for field in fields})


def _format(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.6f}"
    return str(value)


def _write_markdown(path: Path, report: dict[str, Any]) -> None:
    lines = [
        "# OPAL single-seed report",
        "",
        f"- Phase: {report['phase']}",
        f"- Seed: {report['seed']}",
        f"- Selected: {report.get('selected_label')}",
        "- This is a single-seed feasibility result; no variance or significance claim is made.",
        "",
        "| Candidate | Shot | Eligible | AUC | NLL | PR-AUC | Item Spearman | Source forgetting | Mean forgetting | Memory bytes |",
        "|---|---:|:---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for candidate in report["candidates"]:
        for shots in (0, 5):
            row = candidate["rows"][shots]
            lines.append(
                "| "
                + " | ".join((
                    candidate["label"],
                    str(shots),
                    str(candidate["eligible"]),
                    _format(row["auc"]),
                    _format(row["nll"]),
                    _format(row["pr_auc"]),
                    _format(row["item_spearman"]),
                    _format(row["source_forgetting"]),
                    _format(row["mean_bidirectional_forgetting"]),
                    _format(row["memory_bytes"]),
                ))
                + " |"
            )
    lines.extend(("", "## Checks", ""))
    for candidate in report["candidates"]:
        lines.append(f"### {candidate['label']}")
        lines.append("")
        for name, passed in candidate["assessment"]["checks"].items():
            lines.append(f"- [{'x' if passed else ' '}] {name}")
        if "strong_forgetting_goal" in candidate["assessment"]:
            lines.append(
                f"- [{'x' if candidate['assessment']['strong_forgetting_goal'] else ' '}] "
                "mean forgetting <= 0.01 for both shots"
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.phase == "formal" and args.baseline_root is None:
        raise ValueError("--baseline-root is required for formal assessment")
    reference = {
        shots: _load_row(args.reference_root, args.seed, shots, args.reference_method)
        for shots in (0, 5)
    }
    replay = None
    if args.baseline_root is not None:
        replay = {
            shots: _load_row(
                args.baseline_root, args.seed, shots, "experience_replay"
            )
            for shots in (0, 5)
        }
    candidates: list[dict[str, Any]] = []
    for label, root in args.candidate:
        rows = {
            shots: _load_row(root, args.seed, shots, args.method)
            for shots in (0, 5)
        }
        if args.phase == "capacity":
            assessment = _capacity_assessment(rows, reference)
        elif args.phase == "parity":
            assessment = _parity_assessment(rows, reference)
        elif args.phase == "development":
            assessment = _development_assessment(rows, reference)
        else:
            assessment = _formal_assessment(rows, reference, replay)
        if args.require_zero_target_forgetting:
            for shots in (0, 5):
                assessment["checks"][
                    f"k{shots}_zero_target_return_forgetting"
                ] = (
                    abs(float(rows[shots]["target_return_forgetting"])) <= 1e-12
                )
            assessment["eligible"] = all(
                assessment["checks"].values()
            )
        k5_minus_k0_auc = float(rows[5]["auc"] - rows[0]["auc"])
        assessment["checks"]["k5_auc_gain_at_least_configured_minimum"] = (
            k5_minus_k0_auc >= args.min_k5_auc_gain
        )
        assessment["eligible"] = all(assessment["checks"].values())
        candidates.append({
            "label": label,
            "root": str(root),
            "rows": rows,
            "k5_minus_k0_auc": k5_minus_k0_auc,
            "eligible": assessment["eligible"],
            "assessment": assessment,
        })
    eligible = [candidate for candidate in candidates if candidate["eligible"]]
    if args.phase == "capacity":
        selected = min(
            eligible,
            key=lambda item: float(
                item["rows"][0]["shared_lr_multiplier"]
            ),
        ) if eligible else None
    elif args.phase == "parity":
        selected = eligible[0] if eligible else None
    else:
        selected = min(
            eligible, key=lambda item: _selection_key(item["rows"])
        ) if eligible else None
    report = {
        "phase": args.phase,
        "seed": args.seed,
        "reference_method": args.reference_method,
        "candidate_method": args.method,
        "reference_root": str(args.reference_root),
        "baseline_root": str(args.baseline_root) if args.baseline_root else None,
        "min_k5_auc_gain": args.min_k5_auc_gain,
        "selected_label": selected["label"] if selected else None,
        "selection_policy": (
            "eligible_then_smallest_shared_lr_multiplier"
            if args.phase == "capacity"
            else (
                "eligible_weight_zero_v2_parity_gate"
                if args.phase == "parity"
                else "eligible_then_minimize_max_source_forgetting_mean_forgetting_auc_nll_pr_spearman"
            )
        ),
        "single_seed_feasibility_only": True,
        "candidates": candidates,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "single_seed_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    _write_csv(args.output_dir / "single_seed_metrics.csv", candidates)
    _write_markdown(args.output_dir / "SINGLE_SEED_REPORT.md", report)
    print(json.dumps({
        "selected_label": report["selected_label"],
        "eligible_candidates": [item["label"] for item in eligible],
        "output_dir": str(args.output_dir),
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
