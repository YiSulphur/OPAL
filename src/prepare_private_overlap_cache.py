from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


SOURCE_DOMAIN = "快手"
TARGET_DOMAIN = "巨量"
DOMAIN_NAMES = (SOURCE_DOMAIN, TARGET_DOMAIN)
HASH_SIZE = 50_000
TRAIN_DATES = ("2026-08-20", "2026-08-21", "2026-08-22", "2026-08-23", "2026-08-24")
EMBARGO_DATES = ("2026-08-25",)
TEST_DATES = ("2026-08-26", "2026-08-27")
CATEGORICAL_COLUMNS = (
    "scene_id", "ad_position_id", "ad_position_type", "province_id", "city_id",
    "provider", "is_mnp", "package_name", "flow_pool", "app_name",
    "source_ad_position_id", "source_ad_position_type", "product_channel",
    "product_company_type", "net_type", "platform", "alliance_source",
    "app_platform", "billing_method", "mobile_model", "support_mnp",
    "learning_phase", "second_confirm_status", "solo_ad_type", "traffic_field",
    "req_delivery_chain", "hit_delivery_chain", "is_head_layer_traffic",
    "page_template_id", "api_name", "request_method", "c_site", "delivery_level",
    "media_material_type", "creative_id",
)
FEATURE_NAMES = (
    "entity_product_id",
    "entity_ad_id",
    "bucket_cpa_bid_q64",
    "bucket_final_cpa_bid_q64",
    "bucket_jump_times_clip10",
    "bucket_recommend_times_clip10",
    "bucket_ad_rank_list_len_log2",
    "hour_0_23",
    *tuple(f"cat__{name}" for name in CATEGORICAL_COLUMNS),
)
SOURCE_COLUMNS = (
    "event_ts", "event_date", "source_row_number", "label", "entity_product_id", "entity_ad_id",
    "domain", "num__cpa_bid", "num__final_cpa_bid", "num__jump_times",
    "num__recommend_times", "num__ad_rank_list_len",
    *tuple(f"cat__{name}" for name in CATEGORICAL_COLUMNS),
)
VOCAB_SOURCES = {
    "entity_ad_id": "entity_ad_id",
    **{f"cat__{name}": f"cat__{name}" for name in CATEGORICAL_COLUMNS},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare the pair-specific private exact-overlap model cache"
    )
    parser.add_argument("--events-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-rows", type=int, default=250_000)
    parser.add_argument(
        "--max-rows-per-split", type=int, default=0,
        help="Deterministic smoke-test limit; zero keeps the complete split",
    )
    parser.add_argument(
        "--train-dates", type=_date_list, default=TRAIN_DATES,
        help="Comma-separated train-prefix event dates",
    )
    parser.add_argument(
        "--embargo-dates", type=_date_list, default=EMBARGO_DATES,
        help="Comma-separated excluded dates between train and evaluation",
    )
    parser.add_argument(
        "--test-dates", type=_date_list, default=TEST_DATES,
        help="Comma-separated evaluation event dates",
    )
    return parser.parse_args()


def _date_list(value: str) -> tuple[str, ...]:
    dates = tuple(part.strip() for part in value.split(",") if part.strip())
    if not dates:
        raise argparse.ArgumentTypeError("At least one date is required")
    try:
        np.asarray(dates, dtype="datetime64[D]")
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    return dates


def _paths(events_dir: Path, dates: Iterable[str]) -> list[Path]:
    paths = [events_dir / f"source_date={date}" / "part-00000.parquet" for date in dates]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing event partitions: {missing}")
    return paths


def _selected_tables(
    paths: list[Path],
    columns: tuple[str, ...],
    batch_rows: int,
    max_rows: int,
    event_dates: tuple[str, ...],
):
    emitted = 0
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(
            batch_size=batch_rows, columns=list(columns), use_threads=True
        ):
            table = pa.Table.from_batches([batch])
            domains = np.asarray(
                table.column("domain").combine_chunks().to_numpy(zero_copy_only=False)
            )
            dates = np.asarray(
                table.column("event_date").combine_chunks().to_numpy(zero_copy_only=False)
            ).astype("datetime64[D]")
            allowed_dates = np.asarray(event_dates, dtype="datetime64[D]")
            mask = (
                ((domains == SOURCE_DOMAIN) | (domains == TARGET_DOMAIN))
                & np.isin(dates, allowed_dates)
            )
            if not bool(mask.any()):
                continue
            selected = table.filter(pa.array(mask))
            if max_rows > 0:
                remaining = max_rows - emitted
                if remaining <= 0:
                    return
                if len(selected) > remaining:
                    selected = selected.slice(0, remaining)
            emitted += len(selected)
            yield path, selected
            if max_rows > 0 and emitted >= max_rows:
                return


def _strings(table: pa.Table, name: str) -> pa.Array:
    return table.column(name).combine_chunks()


def _numbers(table: pa.Table, name: str, dtype=np.float32) -> np.ndarray:
    return np.asarray(
        table.column(name).combine_chunks().to_numpy(zero_copy_only=False), dtype=dtype
    )


def _quantile_boundaries(chunks: list[np.ndarray]) -> np.ndarray:
    values = np.concatenate(chunks).astype(np.float32, copy=False)
    return np.quantile(values, np.linspace(0.0, 1.0, 65)[1:-1]).astype(np.float32)


def _encode(array: pa.Array, vocabulary: pa.Array) -> tuple[np.ndarray, int]:
    matched = np.asarray(
        pc.fill_null(
            pc.index_in(array, value_set=vocabulary), -1
        ).to_numpy(zero_copy_only=False),
        dtype=np.int32,
    )
    oov = matched < 0
    encoded = matched + 1
    encoded[oov] = 0
    return encoded, int(oov.sum())


def _rank_buckets(values: np.ndarray) -> np.ndarray:
    values = np.maximum(values, 0)
    result = np.ones(len(values), dtype=np.int32)
    positive = values > 0
    result[positive] = np.minimum(
        np.floor(np.log2(values[positive])).astype(np.int32) + 2, 10
    )
    return result


def _open_arrays(output_dir: Path, split: str, rows: int) -> dict[str, np.memmap]:
    specs = {
        "features": (np.int32, (rows, len(FEATURE_NAMES))),
        "labels": (np.float32, (rows,)),
        "domains": (np.int16, (rows,)),
        "entities": (np.int32, (rows,)),
        "event_ts": (np.int64, (rows,)),
        "source_order": (np.int64, (rows,)),
    }
    return {
        name: np.lib.format.open_memmap(
            output_dir / f".{split}_{name}.npy.inprogress",
            mode="w+", dtype=dtype, shape=shape,
        )
        for name, (dtype, shape) in specs.items()
    }


def _finalize_arrays(output_dir: Path, split: str, arrays: dict[str, np.memmap]) -> None:
    for name, array in arrays.items():
        array.flush()
        del array
        (output_dir / f".{split}_{name}.npy.inprogress").replace(
            output_dir / f"{split}_{name}.npy"
        )


def prepare(args: argparse.Namespace) -> dict:
    started = time.time()
    events_dir = args.events_dir.resolve()
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing cache: {output_dir}")
    if args.batch_rows <= 0 or args.max_rows_per_split < 0:
        raise ValueError("batch-rows must be positive and max-rows-per-split non-negative")
    train_dates = tuple(args.train_dates)
    embargo_dates = tuple(args.embargo_dates)
    test_dates = tuple(args.test_dates)
    if set(train_dates) & set(embargo_dates) or set(train_dates) & set(test_dates) or set(embargo_dates) & set(test_dates):
        raise ValueError("Train, embargo, and test dates must be disjoint")
    all_paths = _paths(events_dir, (*train_dates, *embargo_dates, *test_dates))
    split_paths = {"train": all_paths, "test": all_paths}
    split_dates = {"train": train_dates, "test": test_dates}

    vocab_sets = {name: set() for name in VOCAB_SOURCES}
    product_values: set[str] = set()
    bid_chunks: dict[str, list[np.ndarray]] = {
        "num__cpa_bid": [], "num__final_cpa_bid": []
    }
    rows = Counter()
    positives = Counter()
    domain_rows: dict[str, Counter[str]] = {"train": Counter(), "test": Counter()}
    for split, paths in split_paths.items():
        for _, table in _selected_tables(
            paths,
            SOURCE_COLUMNS,
            args.batch_rows,
            args.max_rows_per_split,
            split_dates[split],
        ):
            rows[split] += len(table)
            labels = _numbers(table, "label", np.int8)
            positives[split] += int(labels.sum())
            domains = np.asarray(_strings(table, "domain").to_pylist(), dtype=object)
            domain_rows[split].update({
                name: int((domains == name).sum()) for name in DOMAIN_NAMES
            })
            if split != "train":
                continue
            product_values.update(_strings(table, "entity_product_id").unique().to_pylist())
            for feature, source in VOCAB_SOURCES.items():
                vocab_sets[feature].update(_strings(table, source).unique().to_pylist())
            for name in bid_chunks:
                bid_chunks[name].append(_numbers(table, name))

    if not rows["train"] or not rows["test"]:
        raise ValueError(f"Empty selected split: {dict(rows)}")
    product_vocab = pa.array(sorted(str(value) for value in product_values))
    vocabularies = {
        name: pa.array(sorted(str(value) for value in values))
        for name, values in vocab_sets.items()
    }
    oversized = {
        name: len(values) + 1
        for name, values in vocabularies.items()
        if len(values) + 1 > HASH_SIZE
    }
    if oversized:
        raise ValueError(f"Per-field vocabulary exceeds hash_size={HASH_SIZE}: {oversized}")
    bid_boundaries = {
        name: _quantile_boundaries(chunks) for name, chunks in bid_chunks.items()
    }

    output_dir.mkdir(parents=True, exist_ok=False)
    oov_counts: dict[str, Counter[str]] = {"train": Counter(), "test": Counter()}
    for split, paths in split_paths.items():
        arrays = _open_arrays(output_dir, split, int(rows[split]))
        offset = 0
        for path, table in _selected_tables(
            paths,
            SOURCE_COLUMNS,
            args.batch_rows,
            args.max_rows_per_split,
            split_dates[split],
        ):
            size = len(table)
            stop = offset + size
            features = np.empty((size, len(FEATURE_NAMES)), dtype=np.int32)
            entities, oov = _encode(_strings(table, "entity_product_id"), product_vocab)
            features[:, 0] = entities
            oov_counts[split]["entity_product_id"] += oov
            encoded, oov = _encode(_strings(table, "entity_ad_id"), vocabularies["entity_ad_id"])
            features[:, 1] = encoded
            oov_counts[split]["entity_ad_id"] += oov
            features[:, 2] = np.searchsorted(
                bid_boundaries["num__cpa_bid"], _numbers(table, "num__cpa_bid"), side="right"
            ).astype(np.int32) + 1
            features[:, 3] = np.searchsorted(
                bid_boundaries["num__final_cpa_bid"],
                _numbers(table, "num__final_cpa_bid"), side="right"
            ).astype(np.int32) + 1
            features[:, 4] = np.minimum(
                np.maximum(_numbers(table, "num__jump_times"), 0).astype(np.int32), 10
            ) + 1
            features[:, 5] = np.minimum(
                np.maximum(_numbers(table, "num__recommend_times"), 0).astype(np.int32), 10
            ) + 1
            features[:, 6] = _rank_buckets(_numbers(table, "num__ad_rank_list_len"))
            event_ts = _numbers(table, "event_ts", np.int64)
            features[:, 7] = ((event_ts // 3600) % 24).astype(np.int32) + 1
            for feature_index, name in enumerate(CATEGORICAL_COLUMNS, 8):
                feature = f"cat__{name}"
                encoded, oov = _encode(_strings(table, feature), vocabularies[feature])
                features[:, feature_index] = encoded
                oov_counts[split][feature] += oov
            domain_text = np.asarray(_strings(table, "domain").to_pylist(), dtype=object)
            domain_values = np.where(domain_text == SOURCE_DOMAIN, 0, 1).astype(np.int16)
            source_rows = _numbers(table, "source_row_number", np.int64)
            if bool((source_rows >= 10_000_000_000).any()):
                raise ValueError("source_row_number exceeds source-order encoding capacity")
            date = path.parent.name.split("=", 1)[1]
            date_ordinal = int(np.datetime64(date, "D").astype(np.int64))
            arrays["features"][offset:stop] = features
            arrays["labels"][offset:stop] = _numbers(table, "label", np.float32)
            arrays["domains"][offset:stop] = domain_values
            arrays["entities"][offset:stop] = entities
            arrays["event_ts"][offset:stop] = event_ts
            arrays["source_order"][offset:stop] = date_ordinal * 10_000_000_000 + source_rows
            offset = stop
        if offset != rows[split]:
            raise AssertionError(f"Encoded {offset} {split} rows; expected {rows[split]}")
        _finalize_arrays(output_dir, split, arrays)

    empty_specs = {
        "features": np.empty((0, len(FEATURE_NAMES)), dtype=np.int32),
        "labels": np.empty(0, dtype=np.float32),
        "domains": np.empty(0, dtype=np.int16),
        "entities": np.empty(0, dtype=np.int32),
        "event_ts": np.empty(0, dtype=np.int64),
        "source_order": np.empty(0, dtype=np.int64),
    }
    for name, values in empty_specs.items():
        np.save(output_dir / f"val_{name}.npy", values)

    split_summary = {
        split: {
            "rows": int(rows.get(split, 0)),
            "positives": int(positives.get(split, 0)),
            "positive_rate": (
                float(positives[split] / rows[split]) if rows.get(split, 0) else None
            ),
            "domain_counts": {
                str(index): int(domain_rows.get(split, Counter()).get(name, 0))
                for index, name in enumerate(DOMAIN_NAMES)
            },
        }
        for split in ("train", "val", "test")
    }
    manifest = {
        "dataset": "private_rank_kuaishou_to_juliang",
        "task": "post_click_conversion",
        "label_definition": "convert == 1 among click == 1 events",
        "feature_names": list(FEATURE_NAMES),
        "num_fields": len(FEATURE_NAMES),
        "hash_size": HASH_SIZE,
        "domain_names": list(DOMAIN_NAMES),
        "num_domains": 2,
        "target_domain": 1,
        "entity_field_index": 0,
        "entity_vocab_size": len(product_vocab) + 1,
        "entity_definition": "exact train-prefix llg_product_id; OOV is 0; never hashed",
        "split_definition": {
            "basis": "event_date derived from click_at with time_at fallback",
            "train": list(train_dates),
            "embargo_excluded": list(embargo_dates),
            "validation": [],
            "test": list(test_dates),
        },
        "splits": split_summary,
        "feature_encoding": {
            "categorical": "per-field train-only exact lexical vocabulary; missing/OOV=0",
            "vocabulary_cardinality_including_oov": {
                "entity_product_id": len(product_vocab) + 1,
                **{name: len(values) + 1 for name, values in vocabularies.items()},
            },
            "oov_counts": {
                split: dict(sorted(values.items())) for split, values in oov_counts.items()
            },
            "bid_quantile_bins": {
                name: [float(value) for value in values]
                for name, values in bid_boundaries.items()
            },
            "jump_times": "floor to non-negative integer; clip at 10; add 1",
            "recommend_times": "floor to non-negative integer; clip at 10; add 1",
            "ad_rank_list_len": "0,1,2-3,4-7,8-15,16-31,32-63,64-127,128-255,256+",
            "hour": "event_ts hour 0-23 encoded as 1-24",
            "raw_vocabulary_values_persisted": False,
        },
        "excluded_features": {
            "constant": ["num__request_number", "cat__project_type", "cat__material_id"],
            "duplicate": ["cat__ad_delivery_chain (duplicates cat__hit_delivery_chain)"],
            "replaced": ["num__hour_sin", "num__hour_cos"],
            "metadata_only": ["event_ts", "source_date", "source_row_number"],
        },
        "ordering": {
            "event_timestamp": "*_event_ts.npy",
            "source_order": "source_date ordinal * 1e10 + source_row_number",
        },
        "source_events_dir": str(events_dir),
        "configuration": {
            "batch_rows": args.batch_rows,
            "max_rows_per_split": args.max_rows_per_split,
            "train_dates": list(train_dates),
            "embargo_dates": list(embargo_dates),
            "test_dates": list(test_dates),
        },
        "runtime_seconds": time.time() - started,
    }
    temporary = output_dir / "manifest.json.inprogress"
    temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(output_dir / "manifest.json")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return manifest


if __name__ == "__main__":
    prepare(parse_args())
