from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .public_data import CacheMetadata


def _entity_fold(entities: np.ndarray) -> np.ndarray:
    values = np.asarray(entities, dtype=np.uint64)
    return ((values * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)) % 10


def _indices_for_entities(
    entities: np.ndarray,
    domains: np.ndarray,
    domain: int,
    selected_entities: np.ndarray,
) -> np.ndarray:
    if not len(selected_entities):
        return np.empty(0, dtype=np.int64)
    return np.flatnonzero(
        (np.asarray(domains) == domain)
        & np.isin(np.asarray(entities), selected_entities)
    ).astype(np.int64)


def _first_k_support(
    target_indices: np.ndarray,
    entities: np.ndarray,
    cohort: np.ndarray,
    shots: int,
) -> np.ndarray:
    if shots <= 0 or not len(cohort):
        return np.empty(0, dtype=np.int64)
    selected = set(int(value) for value in cohort)
    counts: dict[int, int] = {}
    support: list[int] = []
    for index in target_indices:
        entity = int(entities[index])
        if entity not in selected:
            continue
        observed = counts.get(entity, 0)
        if observed < shots:
            support.append(int(index))
            counts[entity] = observed + 1
    return np.asarray(support, dtype=np.int64)


def _chronological_indices(
    indices: np.ndarray,
    event_ts: np.ndarray | None,
    source_order: np.ndarray | None,
) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64)
    if event_ts is None or source_order is None or not len(indices):
        return indices
    order = np.lexsort((
        np.asarray(source_order[indices], dtype=np.int64),
        np.asarray(event_ts[indices], dtype=np.int64),
    ))
    return indices[order]


def _cap_source_history(
    source_indices: np.ndarray,
    entities: np.ndarray,
    cohort: np.ndarray,
    budget: int,
    seed: int,
) -> np.ndarray:
    if budget <= 0 or len(source_indices) <= budget:
        return source_indices
    source_entities = np.asarray(entities[source_indices], dtype=np.int32)
    unique_entities, first_positions = np.unique(source_entities, return_index=True)
    first_by_entity = {
        int(entity): int(source_indices[position])
        for entity, position in zip(unique_entities, first_positions)
    }
    guaranteed = np.asarray(
        [first_by_entity[int(entity)] for entity in cohort if int(entity) in first_by_entity],
        dtype=np.int64,
    )
    guaranteed = np.unique(guaranteed)
    if len(guaranteed) >= budget:
        return np.sort(guaranteed[:budget])
    rng = np.random.default_rng(seed)
    needed = budget - len(guaranteed)
    remaining = source_indices[~np.isin(source_indices, guaranteed)]
    if needed > len(remaining):
        raise ValueError("Source budget exceeds available non-guaranteed history")
    sampled = rng.choice(remaining, size=needed, replace=False)
    return np.sort(np.concatenate((guaranteed, sampled))).astype(np.int64)


def _statistics(
    indices: np.ndarray,
    labels: np.ndarray,
    entities: np.ndarray,
) -> dict[str, int | float | None]:
    selected_labels = np.asarray(labels[indices], dtype=np.float32)
    selected_entities = np.asarray(entities[indices], dtype=np.int32)
    return {
        "rows": int(len(indices)),
        "positives": int(selected_labels.sum()),
        "positive_rate": float(selected_labels.mean()) if len(indices) else None,
        "unique_entities": int(len(np.unique(selected_entities[selected_entities > 0]))),
    }


def prepare(
    cache_dir: Path,
    output_dir: Path,
    source_domain: int,
    target_domain: int,
    shots: int,
    cohort_min_shots: int,
    source_budget: int,
    seed: int,
    cohort_mode: str = "disjoint_val_test",
) -> dict:
    metadata = CacheMetadata.load(cache_dir)
    if "entity_vocab_size" not in metadata.manifest:
        raise ValueError("Run prepare_overlap_entities before building a protocol")
    train_entities = np.load(cache_dir / "train_entities.npy", mmap_mode="r")
    val_entities = np.load(cache_dir / "val_entities.npy", mmap_mode="r")
    test_entities = np.load(cache_dir / "test_entities.npy", mmap_mode="r")
    train_domains = np.load(cache_dir / "train_domains.npy", mmap_mode="r")
    val_domains = np.load(cache_dir / "val_domains.npy", mmap_mode="r")
    test_domains = np.load(cache_dir / "test_domains.npy", mmap_mode="r")
    train_labels = np.load(cache_dir / "train_labels.npy", mmap_mode="r")
    val_labels = np.load(cache_dir / "val_labels.npy", mmap_mode="r")
    test_labels = np.load(cache_dir / "test_labels.npy", mmap_mode="r")
    if cohort_mode not in {"disjoint_val_test", "test_only"}:
        raise ValueError(f"Unknown cohort mode: {cohort_mode}")
    event_ts_path = cache_dir / "train_event_ts.npy"
    source_order_path = cache_dir / "train_source_order.npy"
    train_event_ts = (
        np.load(event_ts_path, mmap_mode="r") if event_ts_path.exists() else None
    )
    train_source_order = (
        np.load(source_order_path, mmap_mode="r")
        if source_order_path.exists()
        else None
    )

    source_all = np.flatnonzero(train_domains == source_domain).astype(np.int64)
    target_all = np.flatnonzero(train_domains == target_domain).astype(np.int64)
    source_train_entities = np.unique(
        np.asarray(train_entities[source_all], dtype=np.int32)
    )
    source_train_entities = source_train_entities[source_train_entities > 0]

    target_counts = np.bincount(
        np.asarray(train_entities[target_all], dtype=np.int64),
        minlength=int(metadata.manifest["entity_vocab_size"]),
    )
    val_candidates = np.unique(
        np.asarray(val_entities[val_domains == target_domain], dtype=np.int32)
    )
    test_candidates = np.unique(
        np.asarray(test_entities[test_domains == target_domain], dtype=np.int32)
    )
    val_candidates = val_candidates[
        (val_candidates > 0)
        & np.isin(val_candidates, source_train_entities)
        & (target_counts[val_candidates] >= cohort_min_shots)
    ]
    test_candidates = test_candidates[
        (test_candidates > 0)
        & np.isin(test_candidates, source_train_entities)
        & (target_counts[test_candidates] >= cohort_min_shots)
    ]
    if cohort_mode == "test_only":
        val_cohort = np.empty(0, dtype=np.int32)
        test_cohort = test_candidates.astype(np.int32, copy=False)
    else:
        val_cohort = val_candidates[_entity_fold(val_candidates) < 2]
        test_cohort = test_candidates[_entity_fold(test_candidates) >= 2]
    # Hash folds make validation and test products disjoint even when the same
    # entity occurs in both official event splits.
    if np.intersect1d(val_cohort, test_cohort).size:
        raise AssertionError("Validation and test product cohorts overlap")
    all_cohort = np.union1d(val_cohort, test_cohort).astype(np.int32)

    ordered_target = _chronological_indices(
        target_all, train_event_ts, train_source_order
    )
    support = _first_k_support(ordered_target, train_entities, all_cohort, shots)
    target_background = target_all[
        ~np.isin(np.asarray(train_entities[target_all]), all_cohort)
    ]
    train_target = np.sort(
        np.concatenate((target_background, support))
    ).astype(np.int64)
    train_source = _cap_source_history(
        source_all,
        train_entities,
        all_cohort,
        source_budget,
        seed,
    )

    arrays = {
        "train_source": train_source,
        "train_target": train_target,
        "val_target": _indices_for_entities(
            val_entities, val_domains, target_domain, val_cohort
        ),
        "test_target": _indices_for_entities(
            test_entities, test_domains, target_domain, test_cohort
        ),
        "val_source": _indices_for_entities(
            val_entities, val_domains, source_domain, val_cohort
        ),
        "test_source": _indices_for_entities(
            test_entities, test_domains, source_domain, test_cohort
        ),
        "val_entities": val_cohort.astype(np.int32),
        "test_entities": test_cohort.astype(np.int32),
        "support_target": support,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, array in arrays.items():
        np.save(output_dir / f"{name}.npy", array)

    split_sources = {
        "train_source": (train_labels, train_entities),
        "train_target": (train_labels, train_entities),
        "val_target": (val_labels, val_entities),
        "test_target": (test_labels, test_entities),
        "val_source": (val_labels, val_entities),
        "test_source": (test_labels, test_entities),
    }
    statistics = {
        name: _statistics(arrays[name], *split_sources[name])
        for name in split_sources
    }
    manifest = {
        "dataset": metadata.manifest["dataset"],
        "cache_dir": str(cache_dir),
        "source_domain": source_domain,
        "source_domain_name": metadata.manifest["domain_names"][source_domain],
        "target_domain": target_domain,
        "target_domain_name": metadata.manifest["domain_names"][target_domain],
        "shots": shots,
        "cohort_min_shots": cohort_min_shots,
        "source_budget": source_budget,
        "seed": seed,
        "cohort_mode": cohort_mode,
        "cohort_definition": (
            "source-train-seen exact products present in target test with at least "
            "cohort_min_shots target-train events; no validation fold; all eligible "
            "products form the test cohort; support uses earliest event_ts then "
            "source_date/source_row_number order"
            if cohort_mode == "test_only"
            else "source-train-seen exact products; validation uses entity hash folds "
            "0-1 and test uses folds 2-9; target train contains at most k cohort rows"
        ),
        "validation_entities": int(len(val_cohort)),
        "test_entities": int(len(test_cohort)),
        "statistics": statistics,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build entity-disjoint cross-platform CVR overlap slices"
    )
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-domain", type=int, required=True)
    parser.add_argument("--target-domain", type=int, required=True)
    parser.add_argument("--shots", type=int, default=0)
    parser.add_argument(
        "--cohort-min-shots",
        type=int,
        default=None,
        help="Eligibility threshold independent of exposed support; defaults to shots",
    )
    parser.add_argument("--source-budget", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--cohort-mode",
        choices=("disjoint_val_test", "test_only"),
        default="disjoint_val_test",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            prepare(
                args.cache_dir,
                args.output_dir,
                args.source_domain,
                args.target_domain,
                args.shots,
                args.shots if args.cohort_min_shots is None else args.cohort_min_shots,
                args.source_budget,
                args.seed,
                args.cohort_mode,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
