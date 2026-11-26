from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .public_experiment import METHODS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run and aggregate the public CVR baseline suite")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--finetune-epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--eval-batch-size", type=int, default=8192)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-6)
    parser.add_argument("--embedding-dim", type=int, default=16)
    parser.add_argument("--hidden-dims", default="256,128,64")
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--num-experts", type=int, default=4)
    parser.add_argument("--adapter-rank", type=int, default=8)
    parser.add_argument("--target-domain", type=int)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--replay-size", type=int, default=50_000)
    parser.add_argument("--ewc-lambda", type=float, default=0.1)
    parser.add_argument("--ewc-gamma", type=float, default=1.0)
    parser.add_argument("--fisher-batches", type=int, default=100)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--max-train-samples-per-domain", type=int, default=0)
    parser.add_argument("--sdsp-proto-count", type=int, default=10)
    parser.add_argument("--sdsp-proto-gamma", type=float, default=1e-4)
    parser.add_argument("--sdsp-proto-momentum", type=float, default=0.9)
    parser.add_argument("--sdsp-warmup-epochs", type=int, default=1)
    parser.add_argument("--sdsp-search-interval", type=int, default=1)
    parser.add_argument("--sdsp-epsilon", type=float, default=1.0)
    parser.add_argument("--sdsp-min-epsilon", type=float, default=0.1)
    parser.add_argument("--sdsp-epsilon-decay", type=float, default=0.9)
    parser.add_argument("--balance-train-domains", action="store_true")
    parser.add_argument("--balanced-rows-per-domain", type=int, default=0)
    parser.add_argument("--checkpoint-scope", choices=("pooled", "target"), default="pooled")
    parser.add_argument("--balance-sdsp-validation", action="store_true")
    parser.add_argument("--multidomain-use-fm-residual", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def _command(args: argparse.Namespace, method: str, gpu: str, method_dir: Path) -> list[str]:
    command = [
        sys.executable, "-m", "src.run_public_baseline",
        "--cache-dir", args.cache_dir,
        "--output-dir", str(method_dir),
        "--method", method,
        "--device", "cuda:0" if gpu.lower() != "cpu" else "cpu",
        "--seed", str(args.seed),
        "--epochs", str(args.epochs),
        "--finetune-epochs", str(args.finetune_epochs),
        "--batch-size", str(args.batch_size),
        "--eval-batch-size", str(args.eval_batch_size),
        "--learning-rate", str(args.learning_rate),
        "--weight-decay", str(args.weight_decay),
        "--embedding-dim", str(args.embedding_dim),
        "--hidden-dims", args.hidden_dims,
        "--dropout", str(args.dropout),
        "--num-experts", str(args.num_experts),
        "--adapter-rank", str(args.adapter_rank),
        "--patience", str(args.patience),
        "--replay-size", str(args.replay_size),
        "--ewc-lambda", str(args.ewc_lambda),
        "--ewc-gamma", str(args.ewc_gamma),
        "--fisher-batches", str(args.fisher_batches),
        "--num-workers", str(args.num_workers),
        "--max-train-samples-per-domain", str(args.max_train_samples_per_domain),
        "--sdsp-proto-count", str(args.sdsp_proto_count),
        "--sdsp-proto-gamma", str(args.sdsp_proto_gamma),
        "--sdsp-proto-momentum", str(args.sdsp_proto_momentum),
        "--sdsp-warmup-epochs", str(args.sdsp_warmup_epochs),
        "--sdsp-search-interval", str(args.sdsp_search_interval),
        "--sdsp-epsilon", str(args.sdsp_epsilon),
        "--sdsp-min-epsilon", str(args.sdsp_min_epsilon),
        "--sdsp-epsilon-decay", str(args.sdsp_epsilon_decay),
        "--balanced-rows-per-domain", str(args.balanced_rows_per_domain),
        "--checkpoint-scope", args.checkpoint_scope,
    ]
    if args.balance_train_domains:
        command.append("--balance-train-domains")
    if args.balance_sdsp_validation:
        command.append("--balance-sdsp-validation")
    if args.multidomain_use_fm_residual:
        command.append("--multidomain-use-fm-residual")
    if args.target_domain is not None:
        command.extend(("--target-domain", str(args.target_domain)))
    return command


def _run_one(args: argparse.Namespace, method: str, gpu: str, root: Path) -> tuple[str, int]:
    method_dir = root / method
    method_dir.mkdir(parents=True, exist_ok=True)
    summary_path = method_dir / "summary.json"
    if summary_path.exists() and not args.force:
        return method, 0
    with (method_dir / "run.log").open("w", encoding="utf-8") as log:
        environment = os.environ.copy()
        if gpu.lower() != "cpu":
            environment["CUDA_VISIBLE_DEVICES"] = gpu
        process = subprocess.run(
            _command(args, method, gpu, method_dir),
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
            env=environment,
        )
    return method, process.returncode


def _run_gpu_queue(
    args: argparse.Namespace,
    gpu: str,
    methods: list[str],
    root: Path,
) -> list[tuple[str, int]]:
    """Keep one sequential worker per GPU so devices are never oversubscribed."""
    return [_run_one(args, method, gpu, root) for method in methods]


def _aggregate(root: Path, methods: list[str]) -> list[dict]:
    rows: list[dict] = []
    for method in methods:
        path = root / method / "summary.json"
        if not path.exists():
            continue
        summary = json.loads(path.read_text(encoding="utf-8"))
        primary = summary.get("primary_metrics") or {}
        global_metrics = summary.get("metrics", {}).get("global", {})
        macro = summary.get("metrics", {}).get("macro", {})
        rows.append({
            "dataset": summary.get("dataset"),
            "method": method,
            "target_domain": summary.get("target_domain"),
            "target_auc": primary.get("auc"),
            "target_nll": primary.get("nll"),
            "target_pr_auc": primary.get("pr_auc"),
            "global_auc": global_metrics.get("auc"),
            "global_nll": global_metrics.get("nll"),
            "global_pr_auc": global_metrics.get("pr_auc"),
            "macro_auc": macro.get("auc"),
            "macro_nll": macro.get("nll"),
            "macro_pr_auc": macro.get("pr_auc"),
            "mean_forgetting_auc": summary.get("metrics", {}).get("forgetting", {}).get("mean_auc"),
            "runtime_seconds": summary.get("runtime_seconds"),
            "synthetic": summary.get("synthetic"),
        })
    if not rows:
        return rows
    fields = list(rows[0])
    with (root / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "| Method | Target AUC | Target NLL | Target PR-AUC | Macro AUC | Forgetting AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    def show(value: object) -> str:
        return "-" if value is None else f"{float(value):.6f}"
    for row in rows:
        lines.append(
            f"| {row['method']} | {show(row['target_auc'])} | {show(row['target_nll'])} | "
            f"{show(row['target_pr_auc'])} | {show(row['macro_auc'])} | "
            f"{show(row['mean_forgetting_auc'])} |"
        )
    (root / "comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return rows


def main() -> None:
    args = parse_args()
    methods = [value.strip() for value in args.methods.split(",") if value.strip()]
    unknown = sorted(set(methods) - set(METHODS))
    if unknown:
        raise SystemExit(f"Unknown methods: {unknown}")
    gpus = [value.strip() for value in args.gpus.split(",") if value.strip()]
    if not gpus:
        raise SystemExit("At least one GPU id or 'cpu' is required")
    root = Path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    failures: dict[str, int] = {}
    gpu_queues = {
        gpu: methods[index::len(gpus)] for index, gpu in enumerate(gpus)
    }
    with ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        futures = {
            pool.submit(_run_gpu_queue, args, gpu, queue, root): gpu
            for gpu, queue in gpu_queues.items() if queue
        }
        for future in as_completed(futures):
            for method, returncode in future.result():
                if returncode:
                    failures[method] = returncode
    rows = _aggregate(root, methods)
    print(json.dumps({"completed": len(rows), "requested": len(methods), "failures": failures}, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
