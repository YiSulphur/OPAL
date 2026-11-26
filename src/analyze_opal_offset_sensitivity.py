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
    _solve_support_offsets,
    _view,
)


def _probabilities(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float64), -60.0, 60.0)))


def _metrics(labels: np.ndarray, logits: np.ndarray, entities: np.ndarray) -> dict:
    probabilities = _probabilities(logits)
    return {
        **binary_metrics(labels, probabilities),
        "item_metrics": _item_metrics(labels, probabilities, entities),
    }


def _apply(logits: np.ndarray, entities: np.ndarray, domain: int, vocabulary_size: int, memory) -> np.ndarray:
    result = logits.copy()
    if not memory.state_count:
        return result
    keys = domain * vocabulary_size + entities.astype(np.int64)
    positions = np.searchsorted(memory.routed_key, keys)
    valid = positions < memory.state_count
    matched = np.zeros(len(keys), dtype=bool)
    matched[valid] = memory.routed_key[positions[valid]] == keys[valid]
    result[matched] += memory.logit_offset[positions[matched]].astype(np.float32)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-hoc development-only sensitivity of OPAL local MAP calibration")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--l2-values", default="2,4,8,16,32")
    parser.add_argument("--clip-values", default="0.5")
    parser.add_argument("--min-positives", type=int, default=0)
    parser.add_argument("--protocol-dir", type=Path)
    args = parser.parse_args()

    summary = json.loads((args.run_dir / "summary.json").read_text())
    allowed = set(OverlapBaselineConfig.__dataclass_fields__)
    config = OverlapBaselineConfig(**{
        key: value for key, value in summary["config"].items() if key in allowed
    })
    config.device = args.device
    metadata = CacheMetadata.load(config.cache_dir)
    protocol_dir = args.protocol_dir or Path(config.protocol_dir)
    protocol = json.loads((protocol_dir / "manifest.json").read_text())
    target_domain = int(protocol["target_domain"])
    vocabulary_size = int(metadata.manifest["entity_vocab_size"])
    base = config.experiment_config(target_domain)
    base.device = args.device
    model_name = "opal"
    if summary.get("method") == "opal_backbone_pairedlocal":
        model_name = (
            "hamur" if config.opal_backbone == "hamur" else "deepfm"
        )
    elif summary.get("method") in {"hamur", "ple", "star", "sdsp"}:
        model_name = str(summary["method"])
    elif summary.get("method") in {"global", "target_only"}:
        model_name = "deepfm"
    model = _new_model(model_name, base, metadata)
    checkpoint = torch.load(args.run_dir / "model_final.pt", map_location=args.device)
    model.load_state_dict(checkpoint["state_dict"])
    if hasattr(model, "support_posterior_bias") and model.support_posterior_bias.numel():
        model.support_posterior_bias.zero_()

    train = CachedSplitDataset(metadata, "train")
    evaluation_split = str(protocol.get("evaluation_split", "test"))
    if evaluation_split not in {"val", "test"}:
        raise ValueError("evaluation_split must be either 'val' or 'test'")
    evaluation = CachedSplitDataset(metadata, evaluation_split)
    support = _view(train, _load_indices(protocol_dir, "support_target"))
    query = _view(evaluation, _load_indices(protocol_dir, "test_target"))
    support_logits = _evaluation_logits(model, support, base)
    query_logits = _evaluation_logits(model, query, base)
    support_labels = np.asarray(train.labels[support.indices], dtype=np.float32)
    support_entities = _entity_values(support)
    query_labels = np.asarray(evaluation.labels[query.indices], dtype=np.float32)
    query_entities = _entity_values(query)

    l2_values = tuple(float(value) for value in args.l2_values.split(","))
    clip_values = tuple(float(value) for value in args.clip_values.split(","))
    settings = [
        (f"l2_{l2:g}_clip_{clip:g}", l2, clip)
        for l2 in l2_values for clip in clip_values
    ]
    rows = []
    base_metrics = _metrics(query_labels, query_logits, query_entities)
    for label, l2, clip in settings:
        memory, offset_summary = _solve_support_offsets(
            support_logits,
            support_labels,
            support_entities,
            vocabulary_size,
            target_domain,
            l2,
            clip,
            args.min_positives,
        )
        calibrated = _apply(
            query_logits,
            query_entities,
            target_domain,
            vocabulary_size,
            memory,
        )
        metrics = _metrics(query_labels, calibrated, query_entities)
        rows.append({
            "label": label,
            "l2": l2,
            "clip": clip,
            "min_positives": args.min_positives,
            "metrics": metrics,
            "auc_gain_over_base": float(metrics["auc"] - base_metrics["auc"]),
            "offset_summary": offset_summary,
        })
    result = {
        "run_dir": str(args.run_dir),
        "dataset": summary["dataset"],
        "seed": config.seed,
        "shots": summary["shots"],
        "base_without_offset": base_metrics,
        "settings": rows,
        "analysis_only": True,
        "development_only": True,
        "configuration_selection_changed": evaluation_split == "val",
        "query_labels_used_for_training": False,
        "evaluation_split": evaluation_split,
        "development_selection": evaluation_split == "val",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps({
        row["label"]: row["auc_gain_over_base"] for row in rows
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
