from __future__ import annotations

import argparse
import json

from .public_experiment import ExperimentConfig, METHODS, run_experiment


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one public CVR baseline")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--device", default="cuda:0")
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
    return parser.parse_args()


def main() -> None:
    args = vars(parse_args())
    args["hidden_dims"] = tuple(int(value) for value in args["hidden_dims"].split(",") if value)
    summary = run_experiment(ExperimentConfig(**args))
    print(json.dumps({
        "dataset": summary["dataset"],
        "method": summary["method"],
        "target_domain": summary["target_domain"],
        "primary_metrics": summary["primary_metrics"],
        "runtime_seconds": summary["runtime_seconds"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
