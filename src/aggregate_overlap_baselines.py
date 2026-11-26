from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


METHOD_ORDER = (
    "source_product_cvr",
    "target_only",
    "global",
    "shared_residual",
    "pretrain_finetune",
    "ple",
    "star",
    "hamur",
    "sdsp",
    "naive_sequential",
    "ewc",
    "experience_replay",
    "opal_base",
    "opal_logit_kd",
    "opal_repr_kd",
    "opal_heterogeneity",
    "opal_cvr",
)


def _get(mapping: dict, *path: str):
    value = mapping
    for name in path:
        if not isinstance(value, dict):
            return None
        value = value.get(name)
    return value


def aggregate(root: Path, output_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for path in root.glob("*/summary.json"):
        summary = json.loads(path.read_text(encoding="utf-8"))
        details_path = path.parent / "training_details.json"
        details = (
            json.loads(details_path.read_text(encoding="utf-8"))
            if details_path.exists()
            else []
        )
        stages = {
            stage.get("stage"): stage
            for stage in details
            if isinstance(stage, dict) and stage.get("stage")
        }
        primary = summary["primary_metrics"]
        continual = _get(summary, "result", "continual") or {}
        source = _get(summary, "result", "source") or _get(
            summary, "result", "source_after_target"
        ) or {}
        item = primary.get("item_metrics") or {}
        rows.append(
            {
                "dataset": summary["dataset"],
                "shots": summary["shots"],
                "source_domain": summary["source_domain"],
                "target_domain": summary["target_domain"],
                "method": summary["method"],
                "target_samples": primary.get("samples"),
                "target_positives": primary.get("positives"),
                "target_auc": primary.get("auc"),
                "target_nll": primary.get("nll"),
                "target_pr_auc": primary.get("pr_auc"),
                "target_brier": primary.get("brier"),
                "target_ece_15": primary.get("ece_15"),
                "item_mae": item.get("mae"),
                "item_rmse": item.get("rmse"),
                "item_spearman": item.get("spearman"),
                "source_auc": source.get("auc"),
                "source_nll": source.get("nll"),
                "target_forward_auc": _get(
                    continual, "target_forward_metrics_before_adaptation", "auc"
                ),
                "source_auc_before_target": _get(
                    stages, "source", "source_overlap", "auc"
                ),
                "source_forgetting_auc": continual.get(
                    "source_forgetting_after_target_auc"
                ),
                "source_auc_after_return": _get(
                    continual, "source_recovery_metrics", "auc"
                ),
                "source_recovery_auc": (
                    _get(continual, "source_recovery_metrics", "auc")
                    - source.get("auc")
                    if _get(continual, "source_recovery_metrics", "auc") is not None
                    and source.get("auc") is not None
                    else None
                ),
                "target_auc_after_return": _get(
                    stages, "source_revisit", "target_overlap", "auc"
                ),
                "target_return_forgetting_auc": continual.get(
                    "target_forgetting_after_source_return_auc"
                ),
                "mean_bidirectional_forgetting_auc": continual.get(
                    "mean_bidirectional_forgetting_auc"
                ),
                "memory_state_count": _get(summary, "result", "memory", "state_count"),
                "memory_tensor_bytes": _get(summary, "result", "memory", "tensor_bytes"),
                "memory_contains_raw_events": _get(
                    summary, "result", "memory", "contains_raw_events"
                ),
                "runtime_seconds": summary.get("runtime_seconds"),
            }
        )
    if not rows:
        raise FileNotFoundError(f"No overlap summaries found under {root}")
    order = {method: index for index, method in enumerate(METHOD_ORDER)}
    rows.sort(key=lambda row: order.get(str(row["method"]), len(order)))
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "overlap_baselines.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def show(value) -> str:
        return "-" if value is None else f"{float(value):.6f}"

    first = rows[0]
    lines = [
        "# Exact-overlap Cross-platform CVR Baselines",
        "",
        f"Dataset: {first['dataset']}; source: {first['source_domain']}; "
        f"target: {first['target_domain']}; shots: {first['shots']}.",
        "",
        "| Method | Target AUC | NLL | PR-AUC | Item MAE | Source AUC after target | Source forgetting | Target forgetting after return |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['method']} | {show(row['target_auc'])} | "
            f"{show(row['target_nll'])} | {show(row['target_pr_auc'])} | "
            f"{show(row['item_mae'])} | {show(row['source_auc'])} | "
            f"{show(row['source_forgetting_auc'])} | "
            f"{show(row['target_return_forgetting_auc'])} |"
        )
    continual_rows = [
        row for row in rows if row["source_forgetting_auc"] is not None
    ]
    if continual_rows:
        lines.extend(
            [
                "",
                "## Continual adaptation dynamics",
                "",
                "| Method | Target AUC before adaptation (FWT) | Source AUC before target | Source AUC after target | Source forgetting | Source AUC after return | Source recovery | Target AUC after target | Target AUC after return | Target forgetting | Mean bidirectional forgetting |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for row in continual_rows:
            lines.append(
                f"| {row['method']} | {show(row['target_forward_auc'])} | "
                f"{show(row['source_auc_before_target'])} | "
                f"{show(row['source_auc'])} | "
                f"{show(row['source_forgetting_auc'])} | "
                f"{show(row['source_auc_after_return'])} | "
                f"{show(row['source_recovery_auc'])} | "
                f"{show(row['target_auc'])} | "
                f"{show(row['target_auc_after_return'])} | "
                f"{show(row['target_return_forgetting_auc'])} | "
                f"{show(row['mean_bidirectional_forgetting_auc'])} |"
            )
    (output_dir / "overlap_baselines.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate exact-overlap baselines")
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = aggregate(args.root, args.output_dir)
    print(json.dumps({"rows": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
