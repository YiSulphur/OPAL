from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .public_data import CacheMetadata, CachedSplitDataset
from .public_experiment import binary_metrics
from .run_overlap_baseline import (
    OverlapBaselineConfig,
    _entity_values,
    _evaluation_logits,
    _item_metrics,
    _load_indices,
    _new_model,
    _view,
)


def _probabilities(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float64), -60.0, 60.0)))


def _metrics(labels: np.ndarray, probabilities: np.ndarray, entities: np.ndarray, mask: np.ndarray) -> dict:
    mask = np.asarray(mask, dtype=bool)
    return {
        **binary_metrics(labels[mask], probabilities[mask]),
        "item_metrics": _item_metrics(labels[mask], probabilities[mask], entities[mask]),
    }


def _rank_buckets(entity_values: np.ndarray, scores: np.ndarray, parts: int, prefix: str) -> list[tuple[str, np.ndarray, dict]]:
    entity_values = np.asarray(entity_values, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    order = np.lexsort((entity_values, scores))
    result = []
    for index, selected in enumerate(np.array_split(order, parts), 1):
        selected_entities = entity_values[selected]
        selected_scores = scores[selected]
        result.append((
            f"{prefix}{index}",
            selected_entities,
            {
                "entities": int(len(selected_entities)),
                "score_min": float(selected_scores.min()) if len(selected_scores) else None,
                "score_max": float(selected_scores.max()) if len(selected_scores) else None,
                "score_mean": float(selected_scores.mean()) if len(selected_scores) else None,
            },
        ))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze OPAL performance by item frequency and heterogeneity")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    summary = json.loads((args.run_dir / "summary.json").read_text())
    raw_config = summary["config"]
    allowed = set(OverlapBaselineConfig.__dataclass_fields__)
    config = OverlapBaselineConfig(**{
        key: value for key, value in raw_config.items() if key in allowed
    })
    config.device = args.device
    metadata = CacheMetadata.load(config.cache_dir)
    protocol_dir = Path(config.protocol_dir)
    protocol = json.loads((protocol_dir / "manifest.json").read_text())
    source_domain = int(protocol["source_domain"])
    target_domain = int(protocol["target_domain"])
    base = config.experiment_config(target_domain)
    base.device = args.device

    model = _new_model("opal", base, metadata)
    checkpoint = torch.load(args.run_dir / "model_final.pt", map_location=args.device)
    model.load_state_dict(checkpoint["state_dict"])
    test = CachedSplitDataset(metadata, "test")
    train = CachedSplitDataset(metadata, "train")
    test_target = _view(test, _load_indices(protocol_dir, "test_target"))
    train_source_indices = _load_indices(protocol_dir, "train_source")
    support_path = protocol_dir / "support_target.npy"
    support_indices = (
        _load_indices(protocol_dir, "support_target")
        if support_path.exists() else np.empty(0, dtype=np.int64)
    )

    entities = _entity_values(test_target).astype(np.int64)
    labels = np.asarray(test.labels[test_target.indices], dtype=np.float32)
    final_logits = _evaluation_logits(model, test_target, base)
    final_probabilities = _probabilities(final_logits)
    if hasattr(model, "support_posterior_bias") and model.support_posterior_bias.numel():
        saved_offsets = model.support_posterior_bias.detach().clone()
        model.support_posterior_bias.zero_()
        base_logits = _evaluation_logits(model, test_target, base)
        model.support_posterior_bias.copy_(saved_offsets)
    else:
        base_logits = final_logits.copy()
    base_probabilities = _probabilities(base_logits)

    vocabulary_size = int(metadata.manifest["entity_vocab_size"])
    source_entities = np.asarray(train.entities[train_source_indices], dtype=np.int64)
    source_labels = np.asarray(train.labels[train_source_indices], dtype=np.float64)
    source_counts = np.bincount(source_entities, minlength=vocabulary_size)
    source_positives = np.bincount(source_entities, weights=source_labels, minlength=vocabulary_size)
    evaluation_entities = np.unique(entities[entities > 0])

    frequency = {}
    for name, bucket_entities, description in _rank_buckets(
        evaluation_entities,
        source_counts[evaluation_entities],
        4,
        "Q",
    ):
        mask = np.isin(entities, bucket_entities)
        frequency[name] = {
            **description,
            "final": _metrics(labels, final_probabilities, entities, mask),
            "base_without_local_offset": _metrics(labels, base_probabilities, entities, mask),
        }

    support_entities = (
        np.unique(np.asarray(train.entities[support_indices], dtype=np.int64))
        if len(support_indices) else np.empty(0, dtype=np.int64)
    )
    supported_mask = np.isin(entities, support_entities)
    offset_analysis = {
        "support_rows": int(len(support_indices)),
        "support_entities": int(len(support_entities)),
        "supported_query": _metrics(labels, final_probabilities, entities, supported_mask),
        "supported_query_base": _metrics(labels, base_probabilities, entities, supported_mask),
        "unsupported_query": _metrics(labels, final_probabilities, entities, ~supported_mask),
        "unsupported_logits_exact": bool(np.array_equal(final_logits[~supported_mask], base_logits[~supported_mask])),
        "unsupported_logits_max_abs_difference": float(np.max(np.abs(final_logits[~supported_mask] - base_logits[~supported_mask]))) if bool((~supported_mask).any()) else 0.0,
    }

    heterogeneity = {}
    if len(support_indices):
        support_entities_rows = np.asarray(train.entities[support_indices], dtype=np.int64)
        support_labels = np.asarray(train.labels[support_indices], dtype=np.float64)
        support_counts = np.bincount(support_entities_rows, minlength=vocabulary_size)
        support_positives = np.bincount(support_entities_rows, weights=support_labels, minlength=vocabulary_size)
        prior = float(config.source_prior_strength)
        source_global = float(source_labels.mean())
        support_global = float(support_labels.mean())
        source_rates = (source_positives + prior * source_global) / (source_counts + prior)
        support_rates = (support_positives + prior * support_global) / (support_counts + prior)
        valid_entities = support_entities[(source_counts[support_entities] > 0)]
        epsilon = 1e-6
        source_logit = np.log(np.clip(source_rates[valid_entities], epsilon, 1 - epsilon) / np.clip(1 - source_rates[valid_entities], epsilon, 1 - epsilon))
        support_logit = np.log(np.clip(support_rates[valid_entities], epsilon, 1 - epsilon) / np.clip(1 - support_rates[valid_entities], epsilon, 1 - epsilon))
        gaps = np.abs(source_logit - support_logit)
        for name, bucket_entities, description in _rank_buckets(valid_entities, gaps, 3, "T"):
            mask = np.isin(entities, bucket_entities)
            heterogeneity[name] = {
                **description,
                "final": _metrics(labels, final_probabilities, entities, mask),
                "base_without_local_offset": _metrics(labels, base_probabilities, entities, mask),
            }

    result = {
        "run_dir": str(args.run_dir),
        "dataset": summary["dataset"],
        "source_domain": summary["source_domain"],
        "target_domain": summary["target_domain"],
        "shots": summary["shots"],
        "seed": config.seed,
        "overall_final": _metrics(labels, final_probabilities, entities, np.ones(len(labels), dtype=bool)),
        "overall_base_without_local_offset": _metrics(labels, base_probabilities, entities, np.ones(len(labels), dtype=bool)),
        "frequency_quartiles": frequency,
        "support_offset_analysis": offset_analysis,
        "support_source_heterogeneity_tertiles": heterogeneity,
        "analysis_only": True,
        "query_labels_used_for_training_or_selection": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({
        "output": str(args.output),
        "overall_auc": result["overall_final"]["auc"],
        "base_auc": result["overall_base_without_local_offset"]["auc"],
        "support_entities": offset_analysis["support_entities"],
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
