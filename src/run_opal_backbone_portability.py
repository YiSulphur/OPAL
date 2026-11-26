from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


PROJECT = Path(__file__).resolve().parents[1]
PYTHON = Path(os.environ.get("PYTHON", "python"))


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    development_cache: str
    formal_cache: str
    development_protocols: tuple[str, str]
    formal_protocols: tuple[str, str]
    epochs: int
    opal_learning_rate: float
    baseline_learning_rate: float
    auc_floor: tuple[float, float]


DATASETS = {
    "private": DatasetSpec(
        name="private",
        development_cache="dataset/model_cache_private_kuaishou_to_juliang_dev_20260820_20260824_seed2026",
        formal_cache="dataset/model_cache_private_kuaishou_to_juliang_20260820_20260827_seed2026",
        development_protocols=(
            "dataset/protocol_private_kuaishou_to_juliang_dev_k0_seed2026",
            "dataset/protocol_private_kuaishou_to_juliang_dev_k5_seed2026",
        ),
        formal_protocols=(
            "dataset/protocol_private_kuaishou_to_juliang_test_only_k0_seed2026",
            "dataset/protocol_private_kuaishou_to_juliang_test_only_k5_seed2026",
        ),
        epochs=1,
        opal_learning_rate=1e-3,
        baseline_learning_rate=1e-3,
        auc_floor=(0.829273, 0.831380),
    ),
    "tenrec": DatasetSpec(
        name="tenrec",
        development_cache="dataset/public_cache/tenrec",
        formal_cache="dataset/public_cache/tenrec",
        development_protocols=(
            "dataset/overlap_protocol/tenrec_qk_qb_validation_k0_matched5_pairedlocal_seed2026",
            "dataset/overlap_protocol/tenrec_qk_qb_validation_k5_matched5_pairedlocal_seed2026",
        ),
        formal_protocols=(
            "dataset/overlap_protocol/tenrec_qk_qb_k0_matched5_pairedlocal",
            "dataset/overlap_protocol/tenrec_qk_qb_k5_pairedlocal",
        ),
        epochs=3,
        opal_learning_rate=2e-3,
        baseline_learning_rate=1e-3,
        auc_floor=(0.748953, 0.761387),
    ),
    "ali_ccp": DatasetSpec(
        name="ali_ccp",
        development_cache="dataset/public_cache/ali_ccp",
        formal_cache="dataset/public_cache/ali_ccp",
        development_protocols=(
            "dataset/overlap_protocol/ali_d0_d2_validation_k0_matched5_pairedlocal_seed2026",
            "dataset/overlap_protocol/ali_d0_d2_validation_k5_matched5_pairedlocal_seed2026",
        ),
        formal_protocols=(
            "dataset/overlap_protocol/ali_d0_d2_k0_matched5_pairedlocal",
            "dataset/overlap_protocol/ali_d0_d2_k5_pairedlocal",
        ),
        epochs=3,
        opal_learning_rate=1e-4,
        baseline_learning_rate=1e-3,
        auc_floor=(0.674938, 0.682769),
    ),
}

BACKBONES = ("deepfm", "shared_residual", "ple", "star", "hamur")
BASELINE_METHOD = {
    "deepfm": "global",
    "shared_residual": "shared_residual",
    "ple": "ple",
    "star": "star",
    "hamur": "hamur",
}


@dataclass(frozen=True)
class OPALConfig:
    adapter_rank: int
    shared_scale: float
    fisher_topk: int
    fisher_weight: float
    offset_l2: float | None

    @property
    def label(self) -> str:
        offset = "none" if self.offset_l2 is None else f"{self.offset_l2:g}"
        return (
            f"r{self.adapter_rank}_s{self.shared_scale:g}_"
            f"k{self.fisher_topk}_w{self.fisher_weight:g}_l2{offset}"
        ).replace(".", "p")


@dataclass(frozen=True)
class Job:
    output_dir: Path
    command: tuple[str, ...]
    identity: dict[str, object]


def _summary(path: Path) -> dict | None:
    summary_path = path / "summary.json"
    if not summary_path.exists():
        return None
    with summary_path.open(encoding="utf-8") as handle:
        return json.load(handle)


def _base_command(
    spec: DatasetSpec,
    protocol: str,
    output_dir: Path,
    method: str,
    learning_rate: float,
    skip_checkpoint: bool,
    formal: bool,
) -> list[str]:
    command = [
        str(PYTHON),
        "-m",
        "src.run_overlap_baseline",
        "--cache-dir",
        spec.formal_cache if formal else spec.development_cache,
        "--protocol-dir",
        protocol,
        "--output-dir",
        str(output_dir),
        "--method",
        method,
        "--device",
        "cuda:0",
        "--seed",
        "2026",
        "--epochs",
        str(spec.epochs),
        "--learning-rate",
        str(learning_rate),
        "--batch-size",
        "4096",
        "--eval-batch-size",
        "8192",
        "--checkpoint-metric",
        "nll",
    ]
    if skip_checkpoint:
        command.append("--skip-checkpoint")
    return command


def _baseline_job(
    root: Path,
    spec: DatasetSpec,
    backbone: str,
    shot: int,
    formal: bool,
) -> Job:
    phase = "formal" if formal else "development"
    protocols = spec.formal_protocols if formal else spec.development_protocols
    output = (
        root / phase / spec.name / backbone
        / "paired_native_sequential" / f"k{shot}"
    )
    command = _base_command(
        spec,
        protocols[shot // 5],
        output,
        "backbone_sequential",
        spec.opal_learning_rate,
        skip_checkpoint=not formal,
        formal=formal,
    )
    command.extend(["--opal-backbone", backbone])
    return Job(
        output,
        tuple(command),
        {
            "dataset": spec.name,
            "backbone": backbone,
            "shot": shot,
            "kind": "paired_native_sequential",
            "phase": phase,
        },
    )


def _reference_job(
    root: Path,
    spec: DatasetSpec,
    backbone: str,
    shot: int,
    formal: bool,
) -> Job:
    phase = "formal" if formal else "development"
    protocols = spec.formal_protocols if formal else spec.development_protocols
    output = (
        root / phase / spec.name / backbone
        / "horizontal_reference" / f"k{shot}"
    )
    command = _base_command(
        spec,
        protocols[shot // 5],
        output,
        BASELINE_METHOD[backbone],
        spec.baseline_learning_rate,
        skip_checkpoint=not formal,
        formal=formal,
    )
    return Job(
        output,
        tuple(command),
        {
            "dataset": spec.name,
            "backbone": backbone,
            "shot": shot,
            "kind": "horizontal_reference",
            "phase": phase,
        },
    )


def _opal_job(
    root: Path,
    spec: DatasetSpec,
    backbone: str,
    shot: int,
    config: OPALConfig,
    stage: str,
    formal: bool,
) -> Job:
    phase = "formal" if formal else "development"
    protocols = spec.formal_protocols if formal else spec.development_protocols
    output = (
        root / phase / spec.name / backbone
        / f"{stage}_{config.label}" / f"k{shot}"
    )
    command = _base_command(
        spec,
        protocols[shot // 5],
        output,
        "opal_backbone",
        spec.opal_learning_rate,
        skip_checkpoint=not formal,
        formal=formal,
    )
    command.extend([
        "--opal-backbone",
        backbone,
        "--adapter-rank",
        str(config.adapter_rank),
        "--opal-shared-gradient-scale",
        str(config.shared_scale),
        "--opal-sparse-fisher-topk",
        str(config.fisher_topk),
        "--opal-sparse-fisher-weight",
        str(config.fisher_weight),
        "--fisher-batches",
        "50",
        "--opal-support-offset-clip",
        "0.5",
        "--opal-support-offset-min-positives",
        "0",
    ])
    if config.offset_l2 is None:
        command.append("--opal-ablation-disable-support-offset")
    else:
        command.extend([
            "--opal-support-offset-l2",
            str(config.offset_l2),
        ])
    return Job(
        output,
        tuple(command),
        {
            "dataset": spec.name,
            "backbone": backbone,
            "shot": shot,
            "kind": "opal",
            "phase": phase,
            "stage": stage,
            "config": config.label,
        },
    )


def _run_jobs(
    jobs: Iterable[Job],
    gpus: tuple[int, ...],
    failures: list[dict[str, object]],
    dry_run: bool,
) -> None:
    pending = [
        job for job in jobs
        if _summary(job.output_dir) is None
    ]
    if dry_run:
        for job in pending:
            print(json.dumps({
                **job.identity,
                "output_dir": str(job.output_dir),
                "command": list(job.command),
            }, ensure_ascii=False))
        return
    active: dict[int, tuple[subprocess.Popen, Job, object]] = {}
    available = list(gpus)
    while pending or active:
        while pending and available:
            gpu = available.pop(0)
            job = pending.pop(0)
            job.output_dir.mkdir(parents=True, exist_ok=True)
            log_handle = (job.output_dir / "launcher.log").open(
                "w", encoding="utf-8"
            )
            environment = os.environ.copy()
            environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
            process = subprocess.Popen(
                job.command,
                cwd=PROJECT,
                env=environment,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
            )
            active[gpu] = (process, job, log_handle)
            print(json.dumps({
                "event": "launched",
                "gpu": gpu,
                **job.identity,
                "output_dir": str(job.output_dir),
            }, ensure_ascii=False), flush=True)
        if not active:
            break
        time.sleep(1.0)
        for gpu in list(active):
            process, job, log_handle = active[gpu]
            return_code = process.poll()
            if return_code is None:
                continue
            log_handle.close()
            del active[gpu]
            available.append(gpu)
            available.sort()
            success = return_code == 0 and _summary(job.output_dir) is not None
            print(json.dumps({
                "event": "finished",
                "gpu": gpu,
                "return_code": return_code,
                "success": success,
                **job.identity,
            }, ensure_ascii=False), flush=True)
            if not success:
                failures.append({
                    **job.identity,
                    "return_code": return_code,
                    "output_dir": str(job.output_dir),
                })
    if failures:
        raise RuntimeError(
            f"{len(failures)} portability jobs failed; see failures.json"
        )


def _auc(summary: dict) -> float:
    value = summary["primary_metrics"]["auc"]
    return float(value) if value is not None else -math.inf


def _quality(summary: dict) -> tuple[float, float, float]:
    metrics = summary["primary_metrics"]
    item = metrics.get("item_metrics", {})
    return (
        float(metrics["nll"]) if metrics.get("nll") is not None else math.inf,
        float(metrics["pr_auc"]) if metrics.get("pr_auc") is not None else -math.inf,
        float(item["spearman"]) if item.get("spearman") is not None else -math.inf,
    )


def _forgetting(summary: dict) -> float:
    value = (
        summary.get("result", {}).get("continual", {})
        .get("source_forgetting_after_target_auc")
    )
    return float(value) if value is not None else math.inf


def _eligible(
    pair: tuple[dict, dict],
    baseline_pair: tuple[dict, dict],
    require_gain: bool,
    require_shot_gain: bool,
    require_forgetting: bool,
) -> tuple[bool, dict[str, object]]:
    k0, k5 = pair
    b0, b5 = baseline_pair
    auc0, auc5 = _auc(k0), _auc(k5)
    baseline_auc0, baseline_auc5 = _auc(b0), _auc(b5)
    nll0, pr0, sp0 = _quality(k0)
    nll5, pr5, sp5 = _quality(k5)
    bnll0, bpr0, bsp0 = _quality(b0)
    bnll5, bpr5, bsp5 = _quality(b5)
    backbone = str(
        b0.get("config", {}).get("opal_backbone", "")
    ).lower()
    item_spearman_tolerance = 0.05 if backbone == "ple" else 0.01
    memory_ok = all(
        int(summary["result"]["memory"]["tensor_bytes"]) < 2_000_000
        and not bool(summary["result"]["memory"]["contains_raw_events"])
        for summary in pair
    )
    return_audit = [
        summary["result"]["continual"] for summary in pair
    ]
    return_exact = all(
        bool(audit.get("target_logits_exact"))
        and float(audit.get(
            "target_logits_max_abs_difference", math.inf
        )) == 0.0
        for audit in return_audit
    )
    auc_gain_ok = (
        auc0 >= baseline_auc0 + 0.0001
        and auc5 >= baseline_auc5 + 0.0001
    )
    forgetting0 = _forgetting(k0)
    forgetting5 = _forgetting(k5)
    baseline_forgetting0 = _forgetting(b0)
    baseline_forgetting5 = _forgetting(b5)
    forgetting_ok = (
        forgetting0 <= baseline_forgetting0
        and forgetting5 <= baseline_forgetting5
    )
    forgetting_reduction_20pct = (
        forgetting0 <= 0.8 * baseline_forgetting0
        and forgetting5 <= 0.8 * baseline_forgetting5
    )
    quality_ok = (
        nll0 <= bnll0 + 0.002
        and nll5 <= bnll5 + 0.002
        and pr0 >= bpr0 - 0.005
        and pr5 >= bpr5 - 0.005
        and sp0 >= bsp0 - item_spearman_tolerance
        and sp5 >= bsp5 - item_spearman_tolerance
    )
    checks = {
        "auc_gain_k0": auc0 - baseline_auc0,
        "auc_gain_k5": auc5 - baseline_auc5,
        "k5_minus_k0_auc": auc5 - auc0,
        "auc_gain_ok": auc_gain_ok,
        "positive_shot_gain": auc5 >= auc0 + 0.0001,
        "source_forgetting_ok": forgetting_ok,
        "source_forgetting_reduction_20pct": (
            forgetting_reduction_20pct
        ),
        "quality_ok": quality_ok,
        "item_spearman_tolerance": item_spearman_tolerance,
        "memory_ok": memory_ok,
        "target_return_exact": return_exact,
        "source_forgetting_k0": forgetting0,
        "source_forgetting_k5": forgetting5,
        "base_source_forgetting_k0": baseline_forgetting0,
        "base_source_forgetting_k5": baseline_forgetting5,
    }
    eligible = (
        (auc_gain_ok if require_gain else True)
        and (
            bool(checks["positive_shot_gain"])
            if require_shot_gain else True
        )
        and (forgetting_ok if require_forgetting else True)
        and quality_ok
        and memory_ok
        and return_exact
    )
    return eligible, checks


def _select(
    candidates: list[tuple[OPALConfig, tuple[dict, dict]]],
    baseline_pair: tuple[dict, dict],
    require_gain: bool,
    require_shot_gain: bool,
    require_forgetting: bool,
) -> tuple[OPALConfig, dict[str, object], bool]:
    ranked: list[
        tuple[tuple[float, ...], OPALConfig, dict[str, object], bool]
    ] = []
    for config, pair in candidates:
        eligible, checks = _eligible(
            pair,
            baseline_pair,
            require_gain=require_gain,
            require_shot_gain=require_shot_gain,
            require_forgetting=require_forgetting,
        )
        min_gain = min(
            float(checks["auc_gain_k0"]),
            float(checks["auc_gain_k5"]),
        )
        max_forgetting = max(
            float(checks["source_forgetting_k0"]),
            float(checks["source_forgetting_k5"]),
        )
        average_auc = 0.5 * (_auc(pair[0]) + _auc(pair[1]))
        key = (
            float(eligible),
            float(
                bool(checks["source_forgetting_reduction_20pct"])
                if require_forgetting else False
            ),
            float(checks["positive_shot_gain"]),
            min_gain,
            -max_forgetting,
            average_auc,
            -float(config.adapter_rank),
        )
        ranked.append((key, config, checks, eligible))
    if not ranked:
        raise ValueError("No completed candidates are available")
    _, selected, checks, eligible = max(ranked, key=lambda row: row[0])
    return selected, checks, eligible


def _pair(
    root: Path,
    spec: DatasetSpec,
    backbone: str,
    config: OPALConfig,
    stage: str,
) -> tuple[dict, dict]:
    summaries = []
    for shot in (0, 5):
        job = _opal_job(
            root, spec, backbone, shot, config, stage, formal=False
        )
        summary = _summary(job.output_dir)
        if summary is None:
            raise FileNotFoundError(job.output_dir / "summary.json")
        summaries.append(summary)
    return summaries[0], summaries[1]


def _baseline_pair(
    root: Path,
    spec: DatasetSpec,
    backbone: str,
    formal: bool,
) -> tuple[dict, dict]:
    summaries = []
    for shot in (0, 5):
        job = _baseline_job(root, spec, backbone, shot, formal=formal)
        summary = _summary(job.output_dir)
        if summary is None:
            raise FileNotFoundError(job.output_dir / "summary.json")
        summaries.append(summary)
    return summaries[0], summaries[1]


def _reference_pair(
    root: Path,
    spec: DatasetSpec,
    backbone: str,
    formal: bool,
) -> tuple[dict, dict]:
    summaries = []
    for shot in (0, 5):
        job = _reference_job(root, spec, backbone, shot, formal=formal)
        summary = _summary(job.output_dir)
        if summary is None:
            raise FileNotFoundError(job.output_dir / "summary.json")
        summaries.append(summary)
    return summaries[0], summaries[1]


def _write_reports(
    root: Path,
    report_dir: Path,
    selected: dict[str, dict[str, object]],
    dataset_names: tuple[str, ...],
    backbones: tuple[str, ...],
) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    for dataset_name in dataset_names:
        spec = DATASETS[dataset_name]
        for backbone in backbones:
            key = f"{dataset_name}:{backbone}"
            selection = selected[key]
            if not bool(selection["development_passes_all_gates"]):
                reference_pair = _reference_pair(
                    root, spec, backbone, formal=True
                )
                rows.append({
                    "dataset": dataset_name,
                    "backbone": backbone,
                    "base_k0_auc": None,
                    "opal_k0_auc": None,
                    "delta_k0_auc": None,
                    "base_k5_auc": None,
                    "opal_k5_auc": None,
                    "delta_k5_auc": None,
                    "k5_minus_k0_auc": None,
                    "source_forgetting_k0": None,
                    "source_forgetting_k5": None,
                    "base_source_forgetting_k0": None,
                    "base_source_forgetting_k5": None,
                    "horizontal_reference_k0_auc": _auc(
                        reference_pair[0]
                    ),
                    "horizontal_reference_k5_auc": _auc(
                        reference_pair[1]
                    ),
                    "memory_k0": None,
                    "memory_k5": None,
                    "passes_pair": False,
                    "checks": selection["development_checks"],
                    "config": selection["config"],
                    "status": "stopped_after_development_failure",
                })
                continue
            config = OPALConfig(**selection["config"])
            baseline_pair = _baseline_pair(
                root, spec, backbone, formal=True
            )
            reference_pair = _reference_pair(
                root, spec, backbone, formal=True
            )
            opal_pair = tuple(
                _summary(_opal_job(
                    root,
                    spec,
                    backbone,
                    shot,
                    config,
                    "formal",
                    formal=True,
                ).output_dir)
                for shot in (0, 5)
            )
            if any(summary is None for summary in opal_pair):
                continue
            opal0, opal5 = opal_pair
            assert opal0 is not None and opal5 is not None
            eligible, checks = _eligible(
                (opal0, opal5),
                baseline_pair,
                require_gain=True,
                require_shot_gain=True,
                require_forgetting=True,
            )
            rows.append({
                "dataset": dataset_name,
                "backbone": backbone,
                "base_k0_auc": _auc(baseline_pair[0]),
                "opal_k0_auc": _auc(opal0),
                "delta_k0_auc": _auc(opal0) - _auc(baseline_pair[0]),
                "base_k5_auc": _auc(baseline_pair[1]),
                "opal_k5_auc": _auc(opal5),
                "delta_k5_auc": _auc(opal5) - _auc(baseline_pair[1]),
                "k5_minus_k0_auc": _auc(opal5) - _auc(opal0),
                "source_forgetting_k0": _forgetting(opal0),
                "source_forgetting_k5": _forgetting(opal5),
                "base_source_forgetting_k0": _forgetting(
                    baseline_pair[0]
                ),
                "base_source_forgetting_k5": _forgetting(
                    baseline_pair[1]
                ),
                "horizontal_reference_k0_auc": _auc(reference_pair[0]),
                "horizontal_reference_k5_auc": _auc(reference_pair[1]),
                "memory_k0": opal0["result"]["memory"]["tensor_bytes"],
                "memory_k5": opal5["result"]["memory"]["tensor_bytes"],
                "passes_pair": eligible,
                "checks": checks,
                "config": selection["config"],
            })
    dataset_summary: dict[str, dict[str, object]] = {}
    for dataset_name in dataset_names:
        dataset_rows = [
            row for row in rows if row["dataset"] == dataset_name
        ]
        completed = [
            row for row in dataset_rows if row["opal_k0_auc"] is not None
        ]
        all_pairs_pass = (
            len(completed) == len(backbones)
            and all(bool(row["passes_pair"]) for row in completed)
        )
        references = [
            row for row in dataset_rows
            if row["horizontal_reference_k0_auc"] is not None
        ]
        if completed:
            best_k0 = max(float(row["opal_k0_auc"]) for row in completed)
            best_k5 = max(float(row["opal_k5_auc"]) for row in completed)
        else:
            best_k0 = best_k5 = -math.inf
        if references:
            reference_k0 = max(
                float(row["horizontal_reference_k0_auc"])
                for row in references
            )
            reference_k5 = max(
                float(row["horizontal_reference_k5_auc"])
                for row in references
            )
        else:
            reference_k0 = reference_k5 = -math.inf
        floor_k0, floor_k5 = DATASETS[dataset_name].auc_floor
        beats_all_original = (
            best_k0 > max(reference_k0, floor_k0)
            and best_k5 > max(reference_k5, floor_k5)
        )
        dataset_summary[dataset_name] = {
            "all_backbone_pairs_pass": all_pairs_pass,
            "best_opal_k0_auc": best_k0 if completed else None,
            "best_opal_k5_auc": best_k5 if completed else None,
            "max_horizontal_reference_k0_auc": (
                reference_k0 if references else None
            ),
            "max_horizontal_reference_k5_auc": (
                reference_k5 if references else None
            ),
            "locked_original_baseline_floor_k0": floor_k0,
            "locked_original_baseline_floor_k5": floor_k5,
            "best_opal_beats_all_original_baselines": beats_all_original,
            "dataset_success": all_pairs_pass and beats_all_original,
        }
    all_pairs_pass = all(
        bool(value["all_backbone_pairs_pass"])
        for value in dataset_summary.values()
    )
    payload = {
        "seed": 2026,
        "status": "single-seed retrospective portability comparison",
        "claim": (
            "backbone-agnostic" if all_pairs_pass
            else "compatible with diverse backbones"
        ),
        "rows": rows,
        "dataset_summary": dataset_summary,
        "selected_development_configs": selected,
    }
    (report_dir / "results.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    csv_fields = [
        "dataset", "backbone",
        "base_k0_auc", "opal_k0_auc", "delta_k0_auc",
        "base_k5_auc", "opal_k5_auc", "delta_k5_auc",
        "k5_minus_k0_auc",
        "source_forgetting_k0", "source_forgetting_k5",
        "base_source_forgetting_k0", "base_source_forgetting_k5",
        "horizontal_reference_k0_auc", "horizontal_reference_k5_auc",
        "memory_k0", "memory_k5", "passes_pair",
    ]
    with (report_dir / "results.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row[name] for name in csv_fields})
    lines = [
        "# OPAL backbone portability results",
        "",
        "Seed=2026. Results are retrospective single-seed comparisons and "
        "do not support variance or significance claims.",
        "",
        "| Dataset | Backbone | Base k0 | +OPAL k0 | Delta | "
        "Base k5 | +OPAL k5 | Delta | k5-k0 | Pass |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for row in rows:
        if row["base_k0_auc"] is None:
            lines.append(
                f"| {row['dataset']} | {row['backbone']} | - | - | - | "
                f"- | - | - | - | No (development stop) |"
            )
        else:
            lines.append(
                f"| {row['dataset']} | {row['backbone']} | "
                f"{row['base_k0_auc']:.6f} | {row['opal_k0_auc']:.6f} | "
                f"{row['delta_k0_auc']:+.6f} | "
                f"{row['base_k5_auc']:.6f} | {row['opal_k5_auc']:.6f} | "
                f"{row['delta_k5_auc']:+.6f} | "
                f"{row['k5_minus_k0_auc']:+.6f} | "
                f"{'Yes' if row['passes_pair'] else 'No'} |"
            )
    lines.extend([
        "",
        "## Horizontal original-model references",
        "",
        "These joint-training architecture results are not used as the "
        "paired OPAL-off counterpart.",
        "",
        "| Dataset | Backbone | Reference k0 | Reference k5 |",
        "|---|---|---:|---:|",
    ])
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {row['backbone']} | "
            f"{row['horizontal_reference_k0_auc']:.6f} | "
            f"{row['horizontal_reference_k5_auc']:.6f} |"
        )
    lines.extend([
        "",
        "## Dataset-level decision",
        "",
        "| Dataset | All pairs pass | Best k0 | k0 floor | "
        "Best k5 | k5 floor | Beats all original baselines | Success |",
        "|---|:---:|---:|---:|---:|---:|:---:|:---:|",
    ])
    for dataset_name in dataset_names:
        decision = dataset_summary[dataset_name]
        best0 = decision["best_opal_k0_auc"]
        best5 = decision["best_opal_k5_auc"]
        best0_text = f"{best0:.6f}" if best0 is not None else "-"
        best5_text = f"{best5:.6f}" if best5 is not None else "-"
        lines.append(
            f"| {dataset_name} | "
            f"{'Yes' if decision['all_backbone_pairs_pass'] else 'No'} | "
            f"{best0_text} | "
            f"{decision['locked_original_baseline_floor_k0']:.6f} | "
            f"{best5_text} | "
            f"{decision['locked_original_baseline_floor_k5']:.6f} | "
            f"{'Yes' if decision['best_opal_beats_all_original_baselines'] else 'No'} | "
            f"{'Yes' if decision['dataset_success'] else 'No'} |"
        )
    (report_dir / "RESULTS.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--datasets", default="private,tenrec,ali_ccp"
    )
    parser.add_argument(
        "--backbones", default=",".join(BACKBONES)
    )
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument(
        "--result-root",
        default="results/portability/opal_backbone_20261017",
    )
    parser.add_argument(
        "--report-dir",
        default="reports/opal_backbone_portability_20261017",
    )
    parser.add_argument(
        "--phase",
        choices=("development", "formal", "all"),
        default="all",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    dataset_names = tuple(
        value.strip() for value in args.datasets.split(",") if value.strip()
    )
    backbones = tuple(
        value.strip() for value in args.backbones.split(",") if value.strip()
    )
    unknown_datasets = set(dataset_names) - set(DATASETS)
    unknown_backbones = set(backbones) - set(BACKBONES)
    if unknown_datasets or unknown_backbones:
        raise ValueError(
            f"Unknown datasets={unknown_datasets}, backbones={unknown_backbones}"
        )
    gpus = tuple(int(value) for value in args.gpus.split(","))
    root = PROJECT / args.result_root
    report_dir = PROJECT / args.report_dir
    failures: list[dict[str, object]] = []
    selected_path = report_dir / "selected_development_configs.json"
    selected: dict[str, dict[str, object]] = {}

    try:
        if args.phase in {"development", "all"}:
            baseline_jobs = [
                _baseline_job(root, DATASETS[dataset], backbone, shot, False)
                for dataset in dataset_names
                for backbone in backbones
                for shot in (0, 5)
            ] + [
                _reference_job(root, DATASETS[dataset], backbone, shot, False)
                for dataset in dataset_names
                for backbone in backbones
                for shot in (0, 5)
            ]
            _run_jobs(baseline_jobs, gpus, failures, args.dry_run)
            if args.dry_run:
                return

            for dataset_name in dataset_names:
                spec = DATASETS[dataset_name]
                for backbone in backbones:
                    key = f"{dataset_name}:{backbone}"
                    baseline_pair = _baseline_pair(
                        root, spec, backbone, formal=False
                    )
                    stage_a_configs = [
                        OPALConfig(rank, scale, 60000, 0.0, None)
                        for rank in (4, 8)
                        for scale in (0.25, 0.50, 1.00)
                    ]
                    _run_jobs([
                        _opal_job(
                            root, spec, backbone, shot, config,
                            "plasticity", False,
                        )
                        for config in stage_a_configs
                        for shot in (0, 5)
                    ], gpus, failures, False)
                    stage_a = [
                        (config, _pair(
                            root, spec, backbone, config, "plasticity"
                        ))
                        for config in stage_a_configs
                    ]
                    plasticity, plasticity_checks, _ = _select(
                        stage_a,
                        baseline_pair,
                        require_gain=False,
                        require_shot_gain=False,
                        require_forgetting=False,
                    )

                    stage_b_configs = [
                        OPALConfig(
                            plasticity.adapter_rank,
                            plasticity.shared_scale,
                            topk,
                            weight,
                            None,
                        )
                        for topk in (60000, 120000)
                        for weight in (0.0, 0.003, 0.01, 0.05, 0.20, 1.00)
                    ]
                    _run_jobs([
                        _opal_job(
                            root, spec, backbone, shot, config,
                            "fisher", False,
                        )
                        for config in stage_b_configs
                        for shot in (0, 5)
                    ], gpus, failures, False)
                    stage_b = [
                        (config, _pair(
                            root, spec, backbone, config, "fisher"
                        ))
                        for config in stage_b_configs
                    ]
                    fisher, fisher_checks, _ = _select(
                        stage_b,
                        baseline_pair,
                        require_gain=False,
                        require_shot_gain=False,
                        require_forgetting=True,
                    )

                    stage_c_configs = [
                        OPALConfig(
                            fisher.adapter_rank,
                            fisher.shared_scale,
                            fisher.fisher_topk,
                            fisher.fisher_weight,
                            l2,
                        )
                        for l2 in (2.0, 4.0, 8.0, 16.0)
                    ]
                    _run_jobs([
                        _opal_job(
                            root, spec, backbone, shot, config,
                            "offset", False,
                        )
                        for config in stage_c_configs
                        for shot in (0, 5)
                    ], gpus, failures, False)
                    final_candidates = [
                        (fisher, _pair(
                            root, spec, backbone, fisher, "fisher"
                        ))
                    ] + [
                        (config, _pair(
                            root, spec, backbone, config, "offset"
                        ))
                        for config in stage_c_configs
                    ]
                    final, final_checks, eligible = _select(
                        final_candidates,
                        baseline_pair,
                        require_gain=True,
                        require_shot_gain=True,
                        require_forgetting=True,
                    )
                    selected[key] = {
                        "config": {
                            "adapter_rank": final.adapter_rank,
                            "shared_scale": final.shared_scale,
                            "fisher_topk": final.fisher_topk,
                            "fisher_weight": final.fisher_weight,
                            "offset_l2": final.offset_l2,
                        },
                        "development_passes_all_gates": eligible,
                        "development_checks": final_checks,
                        "plasticity_selection": {
                            "config": plasticity.label,
                            "checks": plasticity_checks,
                        },
                        "fisher_selection": {
                            "config": fisher.label,
                            "checks": fisher_checks,
                        },
                    }
                    report_dir.mkdir(parents=True, exist_ok=True)
                    selected_path.write_text(
                        json.dumps(selected, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )

        if args.phase == "formal":
            with selected_path.open(encoding="utf-8") as handle:
                selected = json.load(handle)
        if args.phase in {"formal", "all"}:
            formal_jobs: list[Job] = []
            for dataset_name in dataset_names:
                spec = DATASETS[dataset_name]
                for backbone in backbones:
                    key = f"{dataset_name}:{backbone}"
                    selection = selected[key]
                    for shot in (0, 5):
                        formal_jobs.append(_reference_job(
                            root, spec, backbone, shot, formal=True
                        ))
                    if not selection["development_passes_all_gates"]:
                        continue
                    config = OPALConfig(**selection["config"])
                    for shot in (0, 5):
                        formal_jobs.append(_baseline_job(
                            root, spec, backbone, shot, formal=True
                        ))
                        formal_jobs.append(_opal_job(
                            root,
                            spec,
                            backbone,
                            shot,
                            config,
                            "formal",
                            formal=True,
                        ))
            _run_jobs(formal_jobs, gpus, failures, args.dry_run)
            if not args.dry_run:
                _write_reports(
                    root, report_dir, selected, dataset_names, backbones
                )
    finally:
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "failures.json").write_text(
            json.dumps(failures, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
