from __future__ import annotations

import argparse
import json
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .aggregate_overlap_baselines import aggregate
from .run_overlap_baseline import OPAL_METHODS


def _csv_strings(value: str) -> tuple[str, ...]:
    return tuple(part.strip() for part in value.split(",") if part.strip())


def _csv_ints(value: str) -> tuple[int, ...]:
    return tuple(int(part) for part in _csv_strings(value))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run paired private OPAL-CVR experiments")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--protocol-k0", type=Path, required=True)
    parser.add_argument("--protocol-k5", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--devices", default="cuda:0,cuda:1,cuda:2,cuda:3,cuda:4,cuda:5,cuda:6,cuda:7")
    parser.add_argument("--seeds", type=_csv_ints, default=(2026,))
    parser.add_argument(
        "--methods", type=_csv_strings,
        default=("opal_base", "opal_logit_kd", "opal_repr_kd", "opal_heterogeneity", "opal_cvr"),
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--eval-batch-size", type=int, default=8192)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--adapter-rank", type=int, default=8)
    parser.add_argument("--fisher-batches", type=int, default=50)
    parser.add_argument("--opal-logit-weight", type=float, default=0.1)
    parser.add_argument("--opal-representation-weight", type=float, default=0.05)
    parser.add_argument("--opal-alignment-weight", type=float, default=0.01)
    parser.add_argument("--opal-heterogeneity-weight", type=float, default=0.01)
    parser.add_argument("--opal-orthogonal-weight", type=float, default=0.001)
    parser.add_argument("--opal-temperature", type=float, default=2.0)
    parser.add_argument("--opal-isolate-adaptation", action="store_true")
    parser.add_argument("--opal-shared-gradient-scale", type=float, default=1.0)
    parser.add_argument("--opal-side-width", type=int, default=64)
    parser.add_argument("--opal-side-bottleneck", type=int, default=32)
    parser.add_argument("--opal-support-posterior", action="store_true")
    parser.add_argument("--opal-support-prior", type=float, default=20.0)
    parser.add_argument("--opal-support-bias-clip", type=float, default=2.0)
    parser.add_argument("--opal-shared-lr-multiplier", type=float, default=0.0)
    parser.add_argument("--opal-function-anchor-weight", type=float, default=0.0)
    parser.add_argument("--opal-sparse-fisher-topk", type=int, default=120000)
    parser.add_argument("--opal-sparse-fisher-weight", type=float, default=0.0)
    parser.add_argument(
        "--opal-support-fisher-release-fraction",
        type=float,
        default=0.0,
    )
    parser.add_argument("--opal-support-offset-l2", type=float, default=8.0)
    parser.add_argument("--opal-support-offset-clip", type=float, default=0.5)
    parser.add_argument(
        "--opal-support-offset-min-positives", type=int, default=0
    )
    parser.add_argument(
        "--opal-ablation-disable-sparse-fisher", action="store_true"
    )
    parser.add_argument(
        "--opal-ablation-disable-platform-adapter", action="store_true"
    )
    parser.add_argument(
        "--opal-ablation-disable-support-offset", action="store_true"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    invalid = sorted(set(args.methods) - OPAL_METHODS)
    if invalid:
        raise ValueError(f"Only OPAL methods are accepted: {invalid}")
    devices = _csv_strings(args.devices)
    if not devices:
        raise ValueError("At least one CUDA device is required")
    paired_background_audit = None
    if "opal_pairedlocalguard" in args.methods:
        k0_target = np.asarray(
            np.load(args.protocol_k0 / "train_target.npy", mmap_mode="r"),
            dtype=np.int64,
        )
        k0_support = np.asarray(
            np.load(args.protocol_k0 / "support_target.npy", mmap_mode="r"),
            dtype=np.int64,
        )
        k5_target = np.asarray(
            np.load(args.protocol_k5 / "train_target.npy", mmap_mode="r"),
            dtype=np.int64,
        )
        k5_support = np.asarray(
            np.load(args.protocol_k5 / "support_target.npy", mmap_mode="r"),
            dtype=np.int64,
        )
        k5_background = k5_target[~np.isin(k5_target, k5_support)]
        paired_background_audit = {
            "k0_target_rows": int(len(k0_target)),
            "k0_support_rows": int(len(k0_support)),
            "k5_target_rows": int(len(k5_target)),
            "k5_support_rows": int(len(k5_support)),
            "k5_background_rows": int(len(k5_background)),
            "background_exact": bool(np.array_equal(k0_target, k5_background)),
        }
        if len(k0_support) or not paired_background_audit["background_exact"]:
            raise ValueError(
                "PairedLocalGuard requires empty k0 support and exact paired "
                "target-background arrays"
            )
    args.output_root.mkdir(parents=True, exist_ok=True)
    device_pool: queue.Queue[str] = queue.Queue()
    for device in devices:
        device_pool.put(device)
    tasks = [
        (seed, shots, method, protocol)
        for seed in args.seeds
        for shots, protocol in ((0, args.protocol_k0), (5, args.protocol_k5))
        for method in args.methods
    ]

    def execute(task: tuple[int, int, str, Path]) -> dict:
        seed, shots, method, protocol = task
        run_dir = args.output_root / f"seed{seed}" / f"k{shots}" / method
        if (run_dir / "summary.json").exists():
            return {"seed": seed, "shots": shots, "method": method, "status": "skipped_complete"}
        run_dir.mkdir(parents=True, exist_ok=True)
        device = device_pool.get()
        command = [
            sys.executable, "-m", "src.run_overlap_baseline",
            "--cache-dir", str(args.cache_dir),
            "--protocol-dir", str(protocol),
            "--output-dir", str(run_dir),
            "--method", method,
            "--device", device,
            "--seed", str(seed),
            "--epochs", str(args.epochs),
            "--finetune-epochs", str(args.epochs),
            "--batch-size", str(args.batch_size),
            "--eval-batch-size", str(args.eval_batch_size),
            "--embedding-dim", "16",
            "--learning-rate", str(args.learning_rate),
            "--adapter-rank", str(args.adapter_rank),
            "--fisher-batches", str(args.fisher_batches),
            "--record-epochs", "3,4,5",
            "--opal-logit-weight", str(args.opal_logit_weight),
            "--opal-representation-weight", str(args.opal_representation_weight),
            "--opal-alignment-weight", str(args.opal_alignment_weight),
            "--opal-heterogeneity-weight", str(args.opal_heterogeneity_weight),
            "--opal-orthogonal-weight", str(args.opal_orthogonal_weight),
            "--opal-temperature", str(args.opal_temperature),
            "--opal-shared-gradient-scale", str(args.opal_shared_gradient_scale),
        ]
        if args.opal_isolate_adaptation:
            command.append("--opal-isolate-adaptation")
        if method == "opal_functionguard":
            command.extend([
                "--opal-shared-lr-multiplier", str(args.opal_shared_lr_multiplier),
                "--opal-function-anchor-weight", str(args.opal_function_anchor_weight),
            ])
        if method in {
            "opal_sparsefisherguard",
            "opal_supportreleaseguard",
            "opal_pairedlocalguard",
        }:
            command.extend([
                "--opal-sparse-fisher-topk", str(args.opal_sparse_fisher_topk),
                "--opal-sparse-fisher-weight", str(args.opal_sparse_fisher_weight),
            ])
        if method == "opal_supportreleaseguard":
            command.extend([
                "--opal-support-fisher-release-fraction",
                str(args.opal_support_fisher_release_fraction),
            ])
        if method == "opal_pairedlocalguard":
            command.extend([
                "--opal-support-offset-l2", str(args.opal_support_offset_l2),
                "--opal-support-offset-clip", str(args.opal_support_offset_clip),
                "--opal-support-offset-min-positives",
                str(args.opal_support_offset_min_positives),
            ])
            if args.opal_ablation_disable_sparse_fisher:
                command.append("--opal-ablation-disable-sparse-fisher")
            if args.opal_ablation_disable_platform_adapter:
                command.append("--opal-ablation-disable-platform-adapter")
            if args.opal_ablation_disable_support_offset:
                command.append("--opal-ablation-disable-support-offset")
        if method == "opal_sideguard":
            command.extend([
                "--opal-side-width", str(args.opal_side_width),
                "--opal-side-bottleneck", str(args.opal_side_bottleneck),
                "--opal-support-prior", str(args.opal_support_prior),
                "--opal-support-bias-clip", str(args.opal_support_bias_clip),
                "--opal-shared-lr-multiplier", str(args.opal_shared_lr_multiplier),
            ])
            if args.opal_support_posterior:
                command.append("--opal-support-posterior")
        started = time.time()
        try:
            with (run_dir / "run.log").open("a", encoding="utf-8") as log:
                completed = subprocess.run(
                    command,
                    cwd=Path(__file__).resolve().parents[1],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            if completed.returncode:
                raise RuntimeError(
                    f"seed{seed}/k{shots}/{method} failed with exit code {completed.returncode}"
                )
            return {
                "seed": seed, "shots": shots, "method": method,
                "device": device, "status": "completed",
                "runtime_seconds": time.time() - started,
            }
        finally:
            device_pool.put(device)

    results, failures = [], []
    with ThreadPoolExecutor(max_workers=len(devices)) as executor:
        futures = {executor.submit(execute, task): task for task in tasks}
        for future in as_completed(futures):
            try:
                result = future.result()
                results.append(result)
                print(json.dumps(result, ensure_ascii=False), flush=True)
            except Exception as error:
                seed, shots, method, _ = futures[future]
                failure = {
                    "seed": seed, "shots": shots, "method": method, "error": str(error)
                }
                failures.append(failure)
                print(json.dumps(failure, ensure_ascii=False), flush=True)
    if not failures:
        for seed in args.seeds:
            for shots in (0, 5):
                aggregate(
                    args.output_root / f"seed{seed}" / f"k{shots}",
                    args.output_root / "reports" / f"seed{seed}" / f"k{shots}",
                )
    suite = {
        "results": results,
        "failures": failures,
        "seeds": list(args.seeds),
        "methods": list(args.methods),
        "adapter_rank": args.adapter_rank,
        "sideguard": {
            "side_width": args.opal_side_width,
            "side_bottleneck": args.opal_side_bottleneck,
            "support_posterior": args.opal_support_posterior,
            "support_prior": args.opal_support_prior,
            "support_bias_clip": args.opal_support_bias_clip,
            "shared_lr_multiplier": args.opal_shared_lr_multiplier,
        },
        "functionguard": {
            "shared_lr_multiplier": args.opal_shared_lr_multiplier,
            "function_anchor_weight": args.opal_function_anchor_weight,
        },
        "sparsefisherguard": {
            "topk": args.opal_sparse_fisher_topk,
            "weight": args.opal_sparse_fisher_weight,
            "fisher_batches": args.fisher_batches,
            "shared_gradient_scale": args.opal_shared_gradient_scale,
        },
        "supportreleaseguard": {
            "topk": args.opal_sparse_fisher_topk,
            "weight": args.opal_sparse_fisher_weight,
            "fisher_batches": args.fisher_batches,
            "shared_gradient_scale": args.opal_shared_gradient_scale,
            "release_fraction": args.opal_support_fisher_release_fraction,
        },
        "pairedlocalguard": {
            "topk": args.opal_sparse_fisher_topk,
            "support_offset_min_positives": args.opal_support_offset_min_positives,
            "weight": args.opal_sparse_fisher_weight,
            "fisher_batches": args.fisher_batches,
            "shared_gradient_scale": args.opal_shared_gradient_scale,
            "support_offset_l2": args.opal_support_offset_l2,
            "support_offset_clip": args.opal_support_offset_clip,
            "paired_background": paired_background_audit,
            "ablation_disable_sparse_fisher": (
                args.opal_ablation_disable_sparse_fisher
            ),
            "ablation_disable_platform_adapter": (
                args.opal_ablation_disable_platform_adapter
            ),
            "ablation_disable_support_offset": (
                args.opal_ablation_disable_support_offset
            ),
        },
    }
    (args.output_root / "suite_summary.json").write_text(
        json.dumps(suite, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
