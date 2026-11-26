from __future__ import annotations

import argparse
import json
from pathlib import Path

from .public_data import (
    prepare_aliccp_processed,
    prepare_aliccp_raw,
    prepare_fixture,
    prepare_tenrec,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare click->conversion public benchmarks")
    parser.add_argument("--dataset", choices=("ali_ccp", "tenrec", "fixture"), required=True)
    parser.add_argument("--raw-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hash-size", type=int, default=50_000)
    parser.add_argument("--ali-format", choices=("auto", "raw", "processed"), default="auto")
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--train-fraction", type=float, default=0.7)
    parser.add_argument("--fixture-domains", type=int, default=3)
    parser.add_argument("--fixture-rows-per-domain", type=int, default=4_000)
    parser.add_argument("--fixture-fields", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2026)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dataset != "fixture" and args.raw_dir is None:
        raise SystemExit("--raw-dir is required for Ali-CCP and Tenrec")
    if args.dataset == "fixture":
        manifest = prepare_fixture(
            args.output_dir,
            num_domains=args.fixture_domains,
            rows_per_domain=args.fixture_rows_per_domain,
            num_fields=args.fixture_fields,
            hash_size=args.hash_size,
            seed=args.seed,
        )
    elif args.dataset == "tenrec":
        manifest = prepare_tenrec(
            args.raw_dir,
            args.output_dir,
            hash_size=args.hash_size,
            train_fraction=args.train_fraction,
            validation_fraction=args.validation_fraction,
        )
    else:
        raw_files_present = (args.raw_dir / "sample_skeleton_train.csv").exists()
        use_raw = args.ali_format == "raw" or (args.ali_format == "auto" and raw_files_present)
        if use_raw:
            manifest = prepare_aliccp_raw(
                args.raw_dir,
                args.output_dir,
                hash_size=args.hash_size,
                validation_fraction=args.validation_fraction,
            )
        else:
            manifest = prepare_aliccp_processed(args.raw_dir, args.output_dir, args.hash_size)
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

