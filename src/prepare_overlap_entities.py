from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .public_data import CacheMetadata, TENREC_FILES


FIELD_SEPARATOR = "\x01"
ID_SEPARATOR = "\x02"
VALUE_SEPARATOR = "\x03"


def _sparse_value(text: str, wanted: str) -> str | None:
    for token in text.split(FIELD_SEPARATOR):
        field, separator, remainder = token.partition(ID_SEPARATOR)
        if separator and field == wanted:
            return remainder.partition(VALUE_SEPARATOR)[0]
    return None


def _memmaps(metadata: CacheMetadata) -> dict[str, np.memmap]:
    return {
        split: np.lib.format.open_memmap(
            metadata.root / f"{split}_entities.npy",
            mode="w+",
            dtype=np.int32,
            shape=(int(metadata.manifest["splits"][split]["rows"]),),
        )
        for split in ("train", "val", "test")
    }


def _entity_id(mapping: dict[int, int], key: int, allow_new: bool) -> int:
    value = mapping.get(key)
    if value is None and allow_new:
        value = len(mapping) + 1
        mapping[key] = value
    return int(value or 0)


def prepare_aliccp(
    raw_dir: Path, metadata: CacheMetadata
) -> tuple[int, dict[str, int | float]]:
    arrays = _memmaps(metadata)
    mapping: dict[int, int] = {}
    train_rows = int(metadata.manifest["splits"]["train"]["rows"])
    val_rows = int(metadata.manifest["splits"]["val"]["rows"])
    missing_item = 0
    started = time.time()

    official_train = raw_dir / "sample_skeleton_train.csv"
    clicked_position = 0
    with official_train.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = line.rstrip("\n").split(",", 5)
            if len(parts) < 6 or parts[1].strip() != "1":
                continue
            raw_item = _sparse_value(parts[5], "205")
            if raw_item is None:
                entity = 0
                missing_item += 1
            else:
                entity = _entity_id(
                    mapping, int(raw_item), clicked_position < train_rows
                )
            if clicked_position < train_rows:
                arrays["train"][clicked_position] = entity
            else:
                arrays["val"][clicked_position - train_rows] = entity
            clicked_position += 1
    if clicked_position != train_rows + val_rows:
        raise ValueError(
            f"Ali train/val entity rows {clicked_position} != cache "
            f"{train_rows + val_rows}"
        )

    test_position = 0
    official_test = raw_dir / "sample_skeleton_test.csv"
    with official_test.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            parts = line.rstrip("\n").split(",", 5)
            if len(parts) < 6 or parts[1].strip() != "1":
                continue
            raw_item = _sparse_value(parts[5], "205")
            if raw_item is None:
                entity = 0
                missing_item += 1
            else:
                entity = _entity_id(mapping, int(raw_item), False)
            arrays["test"][test_position] = entity
            test_position += 1
    expected_test = int(metadata.manifest["splits"]["test"]["rows"])
    if test_position != expected_test:
        raise ValueError(
            f"Ali test entity rows {test_position} != cache {expected_test}"
        )
    for array in arrays.values():
        array.flush()
    return len(mapping) + 1, {
        "train_vocabulary_items": len(mapping),
        "missing_item_rows": missing_item,
        "runtime_seconds": time.time() - started,
    }


def _tenrec_path(raw_dir: Path, filename: str) -> Path:
    variants = (
        filename,
        filename.replace("-", "_"),
        filename.replace("article", "artilce"),
    )
    path = next((raw_dir / value for value in variants if (raw_dir / value).exists()), None)
    if path is None:
        raise FileNotFoundError(f"Missing Tenrec file; tried {variants}")
    return path


def _tenrec_key(raw_item: str, domain_name: str) -> int:
    value = int(raw_item)
    return value if domain_name.endswith("video") else -value - 1


def _clicked_rows(path: Path):
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        first = True
        for line in handle:
            if first:
                first = False
                if line.lower().startswith("user_id,"):
                    continue
            parts = line.rstrip("\n").split(",", 4)
            click = parts[2].strip().lower() if len(parts) >= 3 else ""
            if click in {"1", "1.0", "true"}:
                yield parts


def prepare_tenrec(
    raw_dir: Path, metadata: CacheMetadata
) -> tuple[int, dict[str, int | float]]:
    arrays = _memmaps(metadata)
    mapping: dict[int, int] = {}
    domain_names = list(metadata.manifest["domain_names"])
    started = time.time()

    # First pass reads only each train prefix. This fixes the entity vocabulary
    # before validation/test and still allows QK/QB videos to share an ID.
    for domain, (filename, expected_name) in enumerate(TENREC_FILES):
        if domain_names[domain] != expected_name:
            raise ValueError("Tenrec cache domain order differs from the raw protocol")
        train_rows = int(
            metadata.manifest["splits"]["train"]["domain_counts"][str(domain)]
        )
        for position, parts in enumerate(
            _clicked_rows(_tenrec_path(raw_dir, filename))
        ):
            if position >= train_rows:
                break
            _entity_id(
                mapping, _tenrec_key(parts[1].strip(), expected_name), True
            )

    offsets = {split: 0 for split in ("train", "val", "test")}
    oov_counts = {split: 0 for split in ("train", "val", "test")}
    for domain, (filename, domain_name) in enumerate(TENREC_FILES):
        counts = {
            split: int(
                metadata.manifest["splits"][split]["domain_counts"][str(domain)]
            )
            for split in ("train", "val", "test")
        }
        boundaries = (counts["train"], counts["train"] + counts["val"])
        written = {split: 0 for split in counts}
        for position, parts in enumerate(
            _clicked_rows(_tenrec_path(raw_dir, filename))
        ):
            if position < boundaries[0]:
                split = "train"
            elif position < boundaries[1]:
                split = "val"
            else:
                split = "test"
            entity = _entity_id(
                mapping,
                _tenrec_key(parts[1].strip(), domain_name),
                False,
            )
            if entity == 0:
                oov_counts[split] += 1
            arrays[split][offsets[split] + written[split]] = entity
            written[split] += 1
        if written != counts:
            raise ValueError(
                f"Tenrec {domain_name} entity rows {written} != cache {counts}"
            )
        for split in offsets:
            offsets[split] += counts[split]
    for split, array in arrays.items():
        if offsets[split] != len(array):
            raise ValueError(f"Tenrec {split} offsets do not fill entity cache")
        array.flush()
    return len(mapping) + 1, {
        "train_vocabulary_items": len(mapping),
        "oov_rows": oov_counts,
        "runtime_seconds": time.time() - started,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Attach exact train-prefix product IDs to a public CVR cache"
    )
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--raw-dir", type=Path, required=True)
    args = parser.parse_args()
    metadata = CacheMetadata.load(args.cache_dir)
    dataset = metadata.manifest["dataset"]
    if dataset == "ali_ccp":
        vocabulary_size, diagnostics = prepare_aliccp(args.raw_dir, metadata)
        entity_field_index = list(metadata.manifest["feature_names"]).index("205")
        raw_entity_field = "205"
    elif dataset == "tenrec":
        vocabulary_size, diagnostics = prepare_tenrec(args.raw_dir, metadata)
        entity_field_index = list(metadata.manifest["feature_names"]).index("item_id")
        raw_entity_field = "item_id"
    else:
        raise ValueError(f"Exact product entities are unsupported for {dataset}")
    manifest = dict(metadata.manifest)
    manifest.update(
        {
            "entity_field": raw_entity_field,
            "entity_field_index": entity_field_index,
            "entity_vocab_size": vocabulary_size,
            "entity_mapping_definition": (
                "continuous IDs fitted only on official/domain train prefixes; "
                "validation/test-only products map to 0"
            ),
            "entity_cache_diagnostics": diagnostics,
        }
    )
    (args.cache_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
