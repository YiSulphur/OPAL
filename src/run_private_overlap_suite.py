from __future__ import annotations

import argparse
import json
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from .aggregate_overlap_baselines import aggregate
from .run_overlap_baseline import METHODS


BASELINE_METHODS = tuple(method for method in METHODS if not method.startswith("opal_"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the private k0/k5 overlap baseline suite")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--protocol-k0", type=Path, required=True)
    parser.add_argument("--protocol-k5", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--devices", default="cuda:0,cuda:1,cuda:2,cuda:3,cuda:4,cuda:5,cuda:6,cuda:7")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--methods", default=",".join(BASELINE_METHODS))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--replay-size", type=int, default=50000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    devices = [value.strip() for value in args.devices.split(",") if value.strip()]
    if not devices:
        raise ValueError("At least one CUDA device is required")
    args.output_root.mkdir(parents=True, exist_ok=True)
    methods = tuple(value.strip() for value in args.methods.split(",") if value.strip())
    invalid = sorted(set(methods) - set(BASELINE_METHODS))
    if invalid:
        raise ValueError(f"Unknown/non-baseline methods: {invalid}")
    device_pool: queue.Queue[str] = queue.Queue()
    for device in devices:
        device_pool.put(device)
    tasks = [
        (shots, method, protocol)
        for shots, protocol in ((0, args.protocol_k0), (5, args.protocol_k5))
        for method in methods
    ]

    def execute(task: tuple[int, str, Path]) -> dict:
        shots, method, protocol = task
        run_dir = args.output_root / f"k{shots}" / method
        summary_path = run_dir / "summary.json"
        if summary_path.exists():
            return {"shots": shots, "method": method, "status": "skipped_complete"}
        run_dir.mkdir(parents=True, exist_ok=True)
        device = device_pool.get()
        command = [
            sys.executable, "-m", "src.run_overlap_baseline",
            "--cache-dir", str(args.cache_dir),
            "--protocol-dir", str(protocol),
            "--output-dir", str(run_dir),
            "--method", method,
            "--device", device,
            "--seed", str(args.seed),
            "--epochs", str(args.epochs),
            "--finetune-epochs", str(args.epochs),
            "--batch-size", "4096",
            "--eval-batch-size", "8192",
            "--embedding-dim", "16",
            "--learning-rate", "0.001",
            "--record-epochs", "3,4,5",
            "--replay-size", str(args.replay_size),
        ]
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
                    f"k{shots}/{method} failed with exit code {completed.returncode}"
                )
            return {
                "shots": shots, "method": method, "device": device,
                "status": "completed", "runtime_seconds": time.time() - started,
            }
        finally:
            device_pool.put(device)

    results = []
    failures = []
    with ThreadPoolExecutor(max_workers=len(devices)) as executor:
        futures = {executor.submit(execute, task): task for task in tasks}
        for future in as_completed(futures):
            try:
                result = future.result()
                results.append(result)
                print(json.dumps(result, ensure_ascii=False), flush=True)
            except Exception as error:
                shots, method, _ = futures[future]
                failure = {"shots": shots, "method": method, "error": str(error)}
                failures.append(failure)
                print(json.dumps(failure, ensure_ascii=False), flush=True)
    report_root = args.output_root / "reports"
    if not failures:
        for shots in (0, 5):
            aggregate(args.output_root / f"k{shots}", report_root / f"k{shots}")
    suite = {
        "results": results, "failures": failures, "seed": args.seed,
        "methods": list(methods), "epochs": args.epochs,
        "replay_size": args.replay_size,
    }
    (args.output_root / "suite_summary.json").write_text(
        json.dumps(suite, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
