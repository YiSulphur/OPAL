from __future__ import annotations

import csv
import json
import re
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


ALICCP_FIELDS = (
    "101", "121", "122", "124", "125", "126", "127", "128", "129",
    "205", "206", "207", "216", "508", "509", "702", "853", "301",
)
TENREC_COLUMNS = (
    "user_id", "item_id", "click", "follow", "like", "share", "short_v",
    "play_times", "gender", "age",
)
TENREC_FEATURES = (
    "user_id", "item_id", "content_category_primary", "content_category_secondary",
    "gender", "age", "domain",
)
TENREC_FILES = (
    ("QK-video.csv", "QK-video"),
    ("QK-article.csv", "QK-article"),
    ("QB-video.csv", "QB-video"),
)
TOKEN_SPLIT = re.compile("\x01|\x02|\x03")


def _stable_bucket(value: object, bucket_size: int) -> int:
    if value is None:
        return 0
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return 0
    try:
        number = int(float(text))
        return abs(number) % (bucket_size - 1) + 1
    except ValueError:
        return zlib.crc32(text.encode("utf-8")) % (bucket_size - 1) + 1


def _binary_series(series: pd.Series) -> pd.Series:
    text = series.astype(str).str.strip().str.lower()
    numeric = pd.to_numeric(series, errors="coerce")
    boolean = text.map({"true": 1.0, "false": 0.0, "yes": 1.0, "no": 0.0})
    return numeric.fillna(boolean).fillna(0).clip(0, 1).astype(np.float32)


def _sparse_dict(text: str) -> dict[str, str]:
    if not text:
        return {}
    tokens = TOKEN_SPLIT.split(text)
    usable = len(tokens) - len(tokens) % 3
    return {tokens[i]: tokens[i + 1] for i in range(0, usable, 3)}


def _save_cache(
    output_dir: Path,
    dataset_name: str,
    feature_names: Sequence[str],
    domain_names: Sequence[str],
    hash_size: int,
    arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
    extra: dict | None = None,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    split_summary: dict[str, dict] = {}
    for split, (features, labels, domains) in arrays.items():
        features = np.asarray(features, dtype=np.int32)
        labels = np.asarray(labels, dtype=np.float32)
        domains = np.asarray(domains, dtype=np.int16)
        if not (len(features) == len(labels) == len(domains)):
            raise ValueError(f"Mismatched {split} arrays")
        np.save(output_dir / f"{split}_features.npy", features)
        np.save(output_dir / f"{split}_labels.npy", labels)
        np.save(output_dir / f"{split}_domains.npy", domains)
        domain_counts = {
            str(domain): int((domains == domain).sum()) for domain in range(len(domain_names))
        }
        domain_positives = {
            str(domain): int(labels[domains == domain].sum()) for domain in range(len(domain_names))
        }
        split_summary[split] = {
            "rows": int(len(labels)),
            "positives": int(labels.sum()),
            "positive_rate": float(labels.mean()) if len(labels) else None,
            "domain_counts": domain_counts,
            "domain_positives": domain_positives,
        }
    manifest = {
        "dataset": dataset_name,
        "task": "post_click_conversion",
        "feature_names": list(feature_names),
        "num_fields": len(feature_names),
        "hash_size": int(hash_size),
        "domain_names": list(domain_names),
        "num_domains": len(domain_names),
        "target_domain": len(domain_names) - 1,
        "splits": split_summary,
    }
    if extra:
        manifest.update(extra)
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return manifest


def _concat_or_empty(chunks: list[np.ndarray], width: int, dtype: np.dtype) -> np.ndarray:
    if chunks:
        return np.concatenate(chunks, axis=0).astype(dtype, copy=False)
    shape = (0, width) if width else (0,)
    return np.empty(shape, dtype=dtype)


def _read_aliccp_processed(
    path: Path,
    hash_size: int,
    domain_map: dict[str, int],
    chunksize: int = 250_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feature_chunks: list[np.ndarray] = []
    label_chunks: list[np.ndarray] = []
    domain_chunks: list[np.ndarray] = []
    for frame in pd.read_csv(path, chunksize=chunksize, low_memory=False):
        click_name = "click"
        label_name = "purchase" if "purchase" in frame else "conversion"
        if click_name not in frame or label_name not in frame or "301" not in frame:
            raise ValueError(f"{path} must contain click, purchase/conversion, and 301")
        frame = frame[pd.to_numeric(frame[click_name], errors="coerce").fillna(0) == 1]
        if frame.empty:
            continue
        labels = pd.to_numeric(frame[label_name], errors="coerce").fillna(0).clip(0, 1)
        domain_raw = frame["301"].astype(str)
        for value in domain_raw.unique():
            if value not in domain_map:
                domain_map[value] = len(domain_map)
        domains = domain_raw.map(domain_map).to_numpy(np.int16)
        values = np.empty((len(frame), len(ALICCP_FIELDS)), dtype=np.int32)
        for index, field in enumerate(ALICCP_FIELDS):
            source = frame[field] if field in frame else pd.Series("0", index=frame.index)
            values[:, index] = np.fromiter(
                (_stable_bucket(v, hash_size) for v in source), dtype=np.int32, count=len(frame)
            )
        feature_chunks.append(values)
        label_chunks.append(labels.to_numpy(np.float32))
        domain_chunks.append(domains)
    return (
        _concat_or_empty(feature_chunks, len(ALICCP_FIELDS), np.int32),
        _concat_or_empty(label_chunks, 0, np.float32),
        _concat_or_empty(domain_chunks, 0, np.int16),
    )


def prepare_aliccp_processed(
    raw_dir: str | Path,
    output_dir: str | Path,
    hash_size: int = 50_000,
) -> dict:
    """Prepare official/derived Ali-CCP CSV splits, retaining clicked samples only."""
    raw_dir, output_dir = Path(raw_dir), Path(output_dir)
    candidates = {
        "train": ("ali_ccp_train.csv", "ali_ccp_train_sample.csv", "ctr_cvr.train"),
        "val": ("ali_ccp_val.csv", "ali_ccp_val_sample.csv", "ctr_cvr.validation"),
        "test": ("ali_ccp_test.csv", "ali_ccp_test_sample.csv", "ctr_cvr.test"),
    }
    resolved: dict[str, Path] = {}
    for split, names in candidates.items():
        resolved_path = next((raw_dir / name for name in names if (raw_dir / name).exists()), None)
        if resolved_path is None:
            raise FileNotFoundError(f"Missing Ali-CCP {split} split under {raw_dir}; tried {names}")
        resolved[split] = resolved_path
    domain_map: dict[str, int] = {}
    arrays = {
        split: _read_aliccp_processed(path, hash_size, domain_map)
        for split, path in resolved.items()
    }
    domain_names = [None] * len(domain_map)
    for raw, encoded in domain_map.items():
        domain_names[encoded] = f"scenario_{raw}"
    return _save_cache(
        output_dir,
        "ali_ccp",
        ALICCP_FIELDS,
        domain_names,
        hash_size,
        arrays,
        {
            "label_definition": "purchase_or_conversion_given_click_equals_1",
            "domain_definition": "Ali-CCP field 301",
            "source_files": {split: str(path) for split, path in resolved.items()},
        },
    )


def _load_common_features(
    path: Path, hash_size: int
) -> dict[str, tuple[tuple[int, ...], str | None]]:
    common: dict[str, tuple[tuple[int, ...], str | None]] = {}
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, 1):
            parts = line.rstrip("\n").split(",", 2)
            if len(parts) < 3:
                continue
            if line_number == 1 and not parts[0].strip().isdigit():
                continue
            sparse = _sparse_dict(parts[2])
            encoded = tuple(
                _stable_bucket(sparse.get(field, "0"), hash_size) for field in ALICCP_FIELDS
            )
            common[parts[0]] = (encoded, sparse.get("301"))
    return common


def _read_aliccp_raw_split(
    skeleton_path: Path,
    common_path: Path,
    hash_size: int,
    domain_map: dict[str, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    common = _load_common_features(common_path, hash_size)
    features: list[tuple[int, ...]] = []
    labels: list[float] = []
    domains: list[int] = []
    field_positions = {field: index for index, field in enumerate(ALICCP_FIELDS)}
    with skeleton_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, 1):
            parts = line.rstrip("\n").split(",", 5)
            if len(parts) < 6:
                continue
            if line_number == 1 and parts[1].strip().lower() in {"click", "clk"}:
                continue
            click, conversion = parts[1].strip(), parts[2].strip()
            if click != "1":
                continue
            common_entry = common.get(parts[3])
            base = list(common_entry[0] if common_entry else (0,) * len(ALICCP_FIELDS))
            ad_sparse = _sparse_dict(parts[5])
            for field, value in ad_sparse.items():
                position = field_positions.get(field)
                if position is not None:
                    base[position] = _stable_bucket(value, hash_size)
            raw_domain = ad_sparse.get("301") or (common_entry[1] if common_entry else None)
            raw_domain = raw_domain or "0"
            if raw_domain not in domain_map:
                domain_map[raw_domain] = len(domain_map)
            features.append(tuple(base))
            labels.append(float(conversion == "1"))
            domains.append(domain_map[raw_domain])
    return (
        np.asarray(features, dtype=np.int32),
        np.asarray(labels, dtype=np.float32),
        np.asarray(domains, dtype=np.int16),
    )


def prepare_aliccp_raw(
    raw_dir: str | Path,
    output_dir: str | Path,
    hash_size: int = 50_000,
    validation_fraction: float = 0.1,
) -> dict:
    """Prepare the original Tianchi sample_skeleton/common_features files."""
    raw_dir, output_dir = Path(raw_dir), Path(output_dir)
    required = {
        "train_skeleton": raw_dir / "sample_skeleton_train.csv",
        "train_common": raw_dir / "common_features_train.csv",
        "test_skeleton": raw_dir / "sample_skeleton_test.csv",
        "test_common": raw_dir / "common_features_test.csv",
    }
    missing = [str(path) for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing original Ali-CCP files: {missing}")
    domain_map: dict[str, int] = {}
    all_train = _read_aliccp_raw_split(
        required["train_skeleton"], required["train_common"], hash_size, domain_map
    )
    test = _read_aliccp_raw_split(
        required["test_skeleton"], required["test_common"], hash_size, domain_map
    )
    cut = int(len(all_train[1]) * (1.0 - validation_fraction))
    arrays = {
        "train": tuple(array[:cut] for array in all_train),
        "val": tuple(array[cut:] for array in all_train),
        "test": test,
    }
    domain_names = [None] * len(domain_map)
    for raw, encoded in domain_map.items():
        domain_names[encoded] = f"scenario_{raw}"
    return _save_cache(
        output_dir,
        "ali_ccp",
        ALICCP_FIELDS,
        domain_names,
        hash_size,
        arrays,
        {
            "label_definition": "conversion_given_click_equals_1",
            "domain_definition": "Ali-CCP field 301",
            "validation_split": "last_fraction_of_official_train_file",
            "validation_fraction": validation_fraction,
        },
    )


def _tenrec_reader(path: Path, chunksize: int) -> Iterable[pd.DataFrame]:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        first = next(csv.reader([handle.readline()]))
    normalized = {value.strip().lower() for value in first}
    has_header = "user_id" in normalized or "click" in normalized
    kwargs = {"chunksize": chunksize, "low_memory": False}
    if not has_header:
        kwargs["header"] = None
        kwargs["names"] = list(TENREC_COLUMNS[: len(first)])
    yield from pd.read_csv(path, **kwargs)


def _read_tenrec_domain(
    path: Path,
    domain_id: int,
    hash_size: int,
    chunksize: int = 500_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    features: list[np.ndarray] = []
    labels: list[np.ndarray] = []
    domains: list[np.ndarray] = []
    for frame in _tenrec_reader(path, chunksize):
        frame.columns = [str(column).strip().lower().replace("-", "_") for column in frame.columns]
        if "click" not in frame or "like" not in frame:
            raise ValueError(f"{path} must contain click and like columns; got {list(frame.columns)}")
        frame = frame[_binary_series(frame["click"]) == 1]
        if frame.empty:
            continue
        values = np.empty((len(frame), len(TENREC_FEATURES)), dtype=np.int32)
        aliases = {
            "content_category_primary": ("video_category", "category_first", "short_v"),
            "content_category_secondary": ("category_second",),
        }
        for index, field in enumerate(TENREC_FEATURES[:-1]):
            candidates = aliases.get(field, (field,))
            source_name = next((name for name in candidates if name in frame), None)
            source = frame[source_name] if source_name else pd.Series("0", index=frame.index)
            values[:, index] = np.fromiter(
                (_stable_bucket(v, hash_size) for v in source), dtype=np.int32, count=len(frame)
            )
        values[:, -1] = domain_id + 1
        features.append(values)
        labels.append(_binary_series(frame["like"]).to_numpy(np.float32))
        domains.append(np.full(len(frame), domain_id, dtype=np.int16))
    return (
        _concat_or_empty(features, len(TENREC_FEATURES), np.int32),
        _concat_or_empty(labels, 0, np.float32),
        _concat_or_empty(domains, 0, np.int16),
    )


def prepare_tenrec(
    raw_dir: str | Path,
    output_dir: str | Path,
    hash_size: int = 50_000,
    train_fraction: float = 0.7,
    validation_fraction: float = 0.1,
) -> dict:
    """Build a three-domain click->like benchmark from official Tenrec CSV files."""
    raw_dir, output_dir = Path(raw_dir), Path(output_dir)
    domain_arrays: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    domain_names: list[str] = []
    for domain_id, (filename, name) in enumerate(TENREC_FILES):
        variants = (filename, filename.replace("-", "_"), filename.replace("article", "artilce"))
        path = next((raw_dir / candidate for candidate in variants if (raw_dir / candidate).exists()), None)
        if path is None:
            raise FileNotFoundError(f"Missing Tenrec domain {name}; tried {variants} under {raw_dir}")
        domain_arrays.append(_read_tenrec_domain(path, domain_id, hash_size))
        domain_names.append(name)

    split_chunks: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {
        "train": [], "val": [], "test": []
    }
    for arrays in domain_arrays:
        rows = len(arrays[1])
        train_end = int(rows * train_fraction)
        val_end = int(rows * (train_fraction + validation_fraction))
        split_chunks["train"].append(tuple(array[:train_end] for array in arrays))
        split_chunks["val"].append(tuple(array[train_end:val_end] for array in arrays))
        split_chunks["test"].append(tuple(array[val_end:] for array in arrays))
    combined: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for split, groups in split_chunks.items():
        combined[split] = tuple(np.concatenate([group[i] for group in groups], axis=0) for i in range(3))
    return _save_cache(
        output_dir,
        "tenrec",
        TENREC_FEATURES,
        domain_names,
        hash_size,
        combined,
        {
            "label_definition": "like_given_click_equals_1",
            "domain_definition": "official Tenrec scenario file",
            "domain_incremental_order": domain_names,
            "split_definition": "within-domain original row order 70/10/20",
            "excluded_post_click_features": [
                "follow", "share", "play_times", "watching_times", "read", "read_time",
                "favorite", "exposure_count", "click_count", "like_count", "comment_count",
                "read_percentage", "item_score1", "item_score2", "item_score3",
            ],
            "excluded_scenario": {
                "QB-article": "no row-level like label; like_count would leak aggregate outcomes"
            },
        },
    )


def prepare_fixture(
    output_dir: str | Path,
    num_domains: int = 3,
    rows_per_domain: int = 4_000,
    num_fields: int = 8,
    hash_size: int = 256,
    seed: int = 2026,
) -> dict:
    """Create a deterministic synthetic cache used only for integration tests."""
    rng = np.random.default_rng(seed)
    chunks = []
    for domain in range(num_domains):
        x = rng.integers(1, hash_size, size=(rows_per_domain, num_fields), dtype=np.int32)
        x[:, -1] = domain + 1
        signal = (
            0.7 * (x[:, 0] % 7 == domain % 7)
            + 0.4 * (x[:, 1] % 5 == 0)
            - 0.25 * domain
            + rng.normal(0, 0.5, rows_per_domain)
        )
        probability = 1.0 / (1.0 + np.exp(-signal))
        y = (rng.random(rows_per_domain) < probability).astype(np.float32)
        d = np.full(rows_per_domain, domain, dtype=np.int16)
        chunks.append((x, y, d))
    arrays: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for split, start, end in (("train", 0.0, 0.7), ("val", 0.7, 0.85), ("test", 0.85, 1.0)):
        parts = []
        for group in chunks:
            left, right = int(rows_per_domain * start), int(rows_per_domain * end)
            parts.append(tuple(array[left:right] for array in group))
        arrays[split] = tuple(np.concatenate([part[i] for part in parts], axis=0) for i in range(3))
    return _save_cache(
        Path(output_dir),
        "fixture",
        [f"field_{i}" for i in range(num_fields)],
        [f"domain_{i}" for i in range(num_domains)],
        hash_size,
        arrays,
        {"synthetic": True, "seed": seed},
    )


@dataclass(frozen=True)
class CacheMetadata:
    root: Path
    manifest: dict

    @classmethod
    def load(cls, root: str | Path) -> "CacheMetadata":
        root = Path(root)
        return cls(root, json.loads((root / "manifest.json").read_text(encoding="utf-8")))


class CachedSplitDataset(Dataset):
    def __init__(self, cache: CacheMetadata, split: str, indices: np.ndarray | None = None):
        self.features = np.load(cache.root / f"{split}_features.npy", mmap_mode="r")
        self.labels = np.load(cache.root / f"{split}_labels.npy", mmap_mode="r")
        self.domains = np.load(cache.root / f"{split}_domains.npy", mmap_mode="r")
        entity_path = cache.root / f"{split}_entities.npy"
        self.entities = (
            np.load(entity_path, mmap_mode="r") if entity_path.exists() else None
        )
        self.entity_field_index = cache.manifest.get("entity_field_index")
        if self.entities is not None and len(self.entities) != len(self.labels):
            raise ValueError(f"Mismatched {split} entity cache")
        self.indices = None if indices is None else np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.labels) if self.indices is None else len(self.indices)

    def _index(self, index: int) -> int:
        return index if self.indices is None else int(self.indices[index])

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        actual = self._index(index)
        values = np.asarray(self.features[actual], dtype=np.int64).copy()
        if self.entities is not None and self.entity_field_index is not None:
            values[int(self.entity_field_index)] = int(self.entities[actual])
        x = torch.from_numpy(values)
        y = torch.tensor(float(self.labels[actual]), dtype=torch.float32)
        d = torch.tensor(int(self.domains[actual]), dtype=torch.long)
        return x, y, d

    def domain_indices(self, domain: int) -> np.ndarray:
        base = np.arange(len(self.labels), dtype=np.int64) if self.indices is None else self.indices
        return base[np.asarray(self.domains[base]) == domain]

    def materialize(self, indices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        indices = np.asarray(indices, dtype=np.int64)
        return (
            self.batch_features(indices).astype(np.int32, copy=False),
            np.asarray(self.labels[indices], dtype=np.float32),
            np.asarray(self.domains[indices], dtype=np.int16),
        )

    def batch_features(self, indices: np.ndarray) -> np.ndarray:
        indices = np.asarray(indices, dtype=np.int64)
        values = np.asarray(self.features[indices], dtype=np.int64)
        if self.entities is None or self.entity_field_index is None:
            return values
        values = values.copy()
        values[:, int(self.entity_field_index)] = np.asarray(
            self.entities[indices], dtype=np.int64
        )
        return values
