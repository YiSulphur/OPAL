from __future__ import annotations

import argparse
import copy
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import ConcatDataset, Dataset, TensorDataset

from .public_data import CacheMetadata, CachedSplitDataset
from .public_experiment import (
    ExperimentConfig,
    _loader,
    _IndexedCachedDataset,
    _model_config,
    _save_checkpoint,
    binary_metrics,
    estimate_fisher,
    ewc_penalty,
    fit_model,
    predict,
    set_seed,
)
from .public_models import build_model
from .opal_memory import (
    OPALBatchRegularizer,
    OPALFunctionAnchorRegularizer,
    ProductFunctionAnchorMemory,
    ProductStageStatistics,
    ProductStateMemory,
    SparseFisherMemory,
    SparseFisherRegularizer,
    SupportOffsetMemory,
)


METHODS = (
    "source_product_cvr",
    "target_only",
    "global",
    "shared_residual",
    "pretrain_finetune",
    "ple",
    "star",
    "hamur",
    "sdsp",
    "naive_sequential",
    "ewc",
    "experience_replay",
    "opal_base",
    "opal_logit_kd",
    "opal_repr_kd",
    "opal_heterogeneity",
    "opal_cvr",
    "opal_sideguard",
    "opal_functionguard",
    "opal_sparsefisherguard",
    "opal_supportreleaseguard",
    "opal_pairedlocalguard",
    "opal_backbone_pairedlocal",
    "backbone_sequential",
    "opal_backbone",
)
CONTINUAL_METHODS = {"naive_sequential", "ewc", "experience_replay"}
OPAL_METHODS = {
    "opal_base", "opal_logit_kd", "opal_repr_kd",
    "opal_heterogeneity", "opal_cvr", "opal_sideguard", "opal_functionguard",
    "opal_sparsefisherguard",
    "opal_supportreleaseguard",
    "opal_pairedlocalguard",
}
OPAL_PLASTIC_PREFIXES = (
    "product_domain_residual", "product_domain_linear",
    "heterogeneity_gate", "domain_adapter_down", "domain_adapter_up",
    "domain_side_tower",
)


@dataclass
class OverlapBaselineConfig:
    cache_dir: str
    protocol_dir: str
    output_dir: str
    method: str
    device: str = "cuda:0"
    seed: int = 2026
    epochs: int = 3
    finetune_epochs: int = 2
    batch_size: int = 4096
    eval_batch_size: int = 8192
    learning_rate: float = 1e-3
    weight_decay: float = 1e-6
    embedding_dim: int = 16
    hidden_dims: tuple[int, ...] = (256, 128, 64)
    dropout: float = 0.1
    num_experts: int = 4
    adapter_rank: int = 8
    patience: int = 2
    checkpoint_metric: str = "nll"
    skip_checkpoint: bool = False
    replay_size: int = 50_000
    ewc_lambda: float = 0.1
    ewc_gamma: float = 1.0
    fisher_batches: int = 50
    sdsp_proto_count: int = 10
    sdsp_proto_gamma: float = 1e-4
    sdsp_proto_momentum: float = 0.9
    sdsp_warmup_epochs: int = 1
    sdsp_search_interval: int = 1
    sdsp_epsilon: float = 1.0
    sdsp_min_epsilon: float = 0.1
    sdsp_epsilon_decay: float = 0.9
    multidomain_use_fm_residual: bool = False
    source_prior_strength: float = 20.0
    record_epochs: tuple[int, ...] = (3, 4, 5)
    opal_logit_weight: float = 0.1
    opal_representation_weight: float = 0.05
    opal_alignment_weight: float = 0.01
    opal_heterogeneity_weight: float = 0.01
    opal_orthogonal_weight: float = 0.001
    opal_temperature: float = 2.0
    opal_isolate_adaptation: bool = False
    opal_shared_gradient_scale: float = 1.0
    opal_side_width: int = 0
    opal_function_anchor_weight: float = 0.0
    opal_side_bottleneck: int = 0
    opal_support_offset_min_positives: int = 0
    opal_support_posterior: bool = False
    opal_support_prior: float = 20.0
    opal_support_bias_clip: float = 2.0
    opal_shared_lr_multiplier: float = 0.0
    opal_sparse_fisher_topk: int = 120_000
    opal_sparse_fisher_weight: float = 0.0
    opal_support_fisher_release_fraction: float = 0.0
    opal_support_offset_l2: float = 8.0
    opal_support_offset_clip: float = 0.5
    opal_support_training_mode: str = "local_offset"
    opal_backbone: str = "hamur"
    opal_ablation_disable_sparse_fisher: bool = False
    opal_ablation_disable_platform_adapter: bool = False
    opal_ablation_disable_support_offset: bool = False

    def experiment_config(self, target_domain: int) -> ExperimentConfig:
        return ExperimentConfig(
            cache_dir=self.cache_dir,
            output_dir=self.output_dir,
            method=self.method,
            device=self.device,
            seed=self.seed,
            epochs=self.epochs,
            finetune_epochs=self.finetune_epochs,
            batch_size=self.batch_size,
            eval_batch_size=self.eval_batch_size,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            embedding_dim=self.embedding_dim,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
            num_experts=self.num_experts,
            adapter_rank=self.adapter_rank,
            opal_side_width=self.opal_side_width,
            opal_side_bottleneck=self.opal_side_bottleneck,
            opal_support_posterior=(
                self.opal_support_posterior
                or self.method == "opal_pairedlocalguard"
            ),
            target_domain=target_domain,
            patience=self.patience,
            checkpoint_metric=self.checkpoint_metric,
            replay_size=self.replay_size,
            ewc_lambda=self.ewc_lambda,
            ewc_gamma=self.ewc_gamma,
            fisher_batches=self.fisher_batches,
            sdsp_proto_count=self.sdsp_proto_count,
            sdsp_proto_gamma=self.sdsp_proto_gamma,
            sdsp_proto_momentum=self.sdsp_proto_momentum,
            sdsp_warmup_epochs=self.sdsp_warmup_epochs,
            sdsp_search_interval=self.sdsp_search_interval,
            sdsp_epsilon=self.sdsp_epsilon,
            sdsp_min_epsilon=self.sdsp_min_epsilon,
            sdsp_epsilon_decay=self.sdsp_epsilon_decay,
            multidomain_use_fm_residual=self.multidomain_use_fm_residual,
        )


def _load_indices(protocol_dir: Path, name: str) -> np.ndarray:
    return np.asarray(np.load(protocol_dir / f"{name}.npy", mmap_mode="r"), dtype=np.int64)


def _validate_support_indices(
    train_target_indices: np.ndarray,
    support_indices: np.ndarray,
) -> None:
    train_target_indices = np.asarray(train_target_indices, dtype=np.int64)
    support_indices = np.asarray(support_indices, dtype=np.int64)
    if support_indices.ndim != 1:
        raise ValueError("support_target indices must be one-dimensional")
    if len(np.unique(support_indices)) != len(support_indices):
        raise ValueError("support_target indices must be unique")
    missing = np.setdiff1d(
        support_indices,
        train_target_indices,
        assume_unique=False,
    )
    if len(missing):
        raise ValueError(
            "support_target must be empty or a subset of train_target"
        )


def _paired_target_background_indices(
    train_target_indices: np.ndarray,
    support_indices: np.ndarray,
) -> np.ndarray:
    train_target_indices = np.asarray(train_target_indices, dtype=np.int64)
    support_indices = np.asarray(support_indices, dtype=np.int64)
    _validate_support_indices(train_target_indices, support_indices)
    return train_target_indices[
        ~np.isin(train_target_indices, support_indices)
    ].astype(np.int64, copy=False)


def _portable_target_training_dataset(
    train_target: Dataset,
    target_background: Dataset,
    mode: str,
) -> Dataset:
    if mode == "local_offset":
        return target_background
    if mode == "protected_update":
        return train_target
    raise ValueError(
        "opal_support_training_mode must be local_offset or protected_update"
    )


def _view(base: CachedSplitDataset, indices: np.ndarray) -> _IndexedCachedDataset:
    return _IndexedCachedDataset(base, indices)


def _new_model(
    name: str,
    config: ExperimentConfig,
    metadata: CacheMetadata,
) -> nn.Module:
    return build_model(name, _model_config(config, metadata)).to(config.device)


def _entity_values(dataset: _IndexedCachedDataset) -> np.ndarray:
    if dataset.base.entities is None:
        raise ValueError("Overlap evaluation requires exact entity arrays")
    return np.asarray(dataset.base.entities[dataset.indices], dtype=np.int32)


def _item_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    entities: np.ndarray,
    prior_strength: float = 20.0,
) -> dict[str, float | int | None]:
    valid = entities > 0
    labels = np.asarray(labels[valid], dtype=np.float64)
    probabilities = np.asarray(probabilities[valid], dtype=np.float64)
    entities = np.asarray(entities[valid], dtype=np.int64)
    if not len(labels):
        return {"items": 0, "mae": None, "rmse": None, "spearman": None}
    unique, inverse = np.unique(entities, return_inverse=True)
    counts = np.bincount(inverse).astype(np.float64)
    positives = np.bincount(inverse, weights=labels)
    predicted = np.bincount(inverse, weights=probabilities) / counts
    global_rate = float(labels.mean())
    observed = (
        positives + prior_strength * global_rate
    ) / (counts + prior_strength)
    error = predicted - observed
    predicted_rank = np.argsort(np.argsort(predicted)).astype(np.float64)
    observed_rank = np.argsort(np.argsort(observed)).astype(np.float64)
    spearman = (
        float(np.corrcoef(predicted_rank, observed_rank)[0, 1])
        if len(unique) > 1
        else None
    )
    return {
        "items": int(len(unique)),
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "spearman": spearman,
    }


def _evaluate(
    model: nn.Module,
    dataset: _IndexedCachedDataset,
    config: ExperimentConfig,
    prior_strength: float,
) -> dict:
    labels, probabilities, _ = predict(model, dataset, config)
    return {
        **binary_metrics(labels, probabilities),
        "item_metrics": _item_metrics(
            labels,
            probabilities,
            _entity_values(dataset),
            prior_strength,
        ),
    }


def _source_product_predictions(
    train: CachedSplitDataset,
    source_indices: np.ndarray,
    query: _IndexedCachedDataset,
    vocabulary_size: int,
    prior_strength: float,
) -> tuple[np.ndarray, np.ndarray]:
    if train.entities is None or query.base.entities is None:
        raise ValueError("Source-product CVR requires exact entities")
    source_entities = np.asarray(train.entities[source_indices], dtype=np.int64)
    source_labels = np.asarray(train.labels[source_indices], dtype=np.float64)
    counts = np.bincount(source_entities, minlength=vocabulary_size).astype(np.float64)
    positives = np.bincount(
        source_entities, weights=source_labels, minlength=vocabulary_size
    )
    source_rate = float(source_labels.mean())
    probabilities = (
        positives + prior_strength * source_rate
    ) / (counts + prior_strength)
    query_entities = np.asarray(
        query.base.entities[query.indices], dtype=np.int64
    )
    return (
        np.asarray(query.base.labels[query.indices], dtype=np.float32),
        probabilities[query_entities],
    )


def _tensor_memory(
    train: CachedSplitDataset,
    indices: np.ndarray,
) -> TensorDataset | None:
    if not len(indices):
        return None
    features, labels, domains = train.materialize(indices)
    return TensorDataset(
        torch.from_numpy(features.astype(np.int64)),
        torch.from_numpy(labels),
        torch.from_numpy(domains.astype(np.int64)),
    )


def _sample_memory(indices: np.ndarray, size: int, seed: int) -> np.ndarray:
    if size <= 0 or not len(indices):
        return np.empty(0, dtype=np.int64)
    rng = np.random.default_rng(seed)
    return np.sort(
        rng.choice(indices, size=min(size, len(indices)), replace=False)
    ).astype(np.int64)


def _update_ewc(
    model: nn.Module,
    current: Dataset,
    config: ExperimentConfig,
    accumulated: dict[str, torch.Tensor],
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    current_fisher = estimate_fisher(model, current, config)
    if accumulated:
        accumulated = {
            name: config.ewc_gamma * accumulated[name] + current_fisher[name]
            for name in current_fisher
        }
    else:
        accumulated = current_fisher
    anchor = {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
    }
    return accumulated, anchor


def _run_continual(
    method: str,
    model: nn.Module,
    train: CachedSplitDataset,
    train_source: _IndexedCachedDataset,
    train_target: _IndexedCachedDataset,
    val_source: _IndexedCachedDataset,
    val_target: _IndexedCachedDataset,
    test_source: _IndexedCachedDataset,
    test_target: _IndexedCachedDataset,
    config: ExperimentConfig,
    prior_strength: float,
    record_epochs: tuple[int, ...],
) -> tuple[dict, list[dict]]:
    stages: list[dict] = []
    accumulated_fisher: dict[str, torch.Tensor] = {}
    anchor: dict[str, torch.Tensor] = {}
    source_memory = np.empty(0, dtype=np.int64)
    target_memory = np.empty(0, dtype=np.int64)
    sequence = (
        ("source", train_source, val_source),
        ("target", train_target, val_target),
        ("source_revisit", train_source, val_source),
    )
    for stage_index, (name, current, validation) in enumerate(sequence):
        training_data: Dataset = current
        if method == "experience_replay":
            replay_indices = np.concatenate((source_memory, target_memory))
            memory = _tensor_memory(train, replay_indices)
            if memory is not None:
                training_data = ConcatDataset((current, memory))
        penalty = None
        if method == "ewc" and accumulated_fisher:
            device = next(model.parameters()).device
            penalty = ewc_penalty(
                {key: value.to(device) for key, value in anchor.items()},
                {key: value.to(device) for key, value in accumulated_fisher.items()},
                config.ewc_lambda,
            )
        validation_data: Dataset | None = validation if len(validation) else None
        history = fit_model(
            model,
            training_data,
            validation_data,
            config,
            penalty=penalty,
            epoch_evaluation_data=test_target,
            record_epoch_metrics=record_epochs,
        )
        stages.append(
            {
                "stage": name,
                "history": history,
                "source_overlap": _evaluate(
                    model, test_source, config, prior_strength
                ),
                "target_overlap": _evaluate(
                    model, test_target, config, prior_strength
                ),
                "replay_rows": int(len(source_memory) + len(target_memory)),
            }
        )
        if method == "ewc" and stage_index < len(sequence) - 1:
            accumulated_fisher, anchor = _update_ewc(
                model, current, config, accumulated_fisher
            )
        if method == "experience_replay":
            quota = max(1, config.replay_size // 2)
            if name == "source":
                source_memory = _sample_memory(
                    train_source.indices, quota, config.seed
                )
            elif name == "target":
                source_memory = _sample_memory(
                    train_source.indices, quota, config.seed
                )
                target_memory = _sample_memory(
                    train_target.indices, quota, config.seed + 1
                )
    source_before = stages[0]["source_overlap"].get("auc")
    source_after_target = stages[1]["source_overlap"].get("auc")
    target_after_target = stages[1]["target_overlap"].get("auc")
    target_after_return = stages[2]["target_overlap"].get("auc")
    source_forgetting = (
        float(source_before - source_after_target)
        if source_before is not None and source_after_target is not None
        else None
    )
    target_forgetting = (
        float(target_after_target - target_after_return)
        if target_after_target is not None and target_after_return is not None
        else None
    )
    forgetting_values = [
        value for value in (source_forgetting, target_forgetting) if value is not None
    ]
    diagnostics = {
        "source_forgetting_after_target_auc": source_forgetting,
        "target_forgetting_after_source_return_auc": target_forgetting,
        "mean_bidirectional_forgetting_auc": (
            float(np.mean(forgetting_values)) if forgetting_values else None
        ),
        "target_forward_metrics_before_adaptation": stages[0]["target_overlap"],
        "source_recovery_metrics": stages[2]["source_overlap"],
    }
    return {
        "target": stages[1]["target_overlap"],
        "source_after_target": stages[1]["source_overlap"],
        "continual": diagnostics,
    }, stages


def _opal_component_weights(
    method: str, config: OverlapBaselineConfig
) -> dict[str, float]:
    enabled = {
        "opal_base": set(),
        "opal_logit_kd": {"logit"},
        "opal_repr_kd": {"representation"},
        "opal_heterogeneity": {"alignment", "heterogeneity", "orthogonal"},
        "opal_sideguard": {
            "logit", "representation", "alignment", "heterogeneity", "orthogonal"
        },
        "opal_functionguard": {
            "logit", "representation", "alignment", "heterogeneity", "orthogonal"
        },
        "opal_sparsefisherguard": {
            "logit", "representation", "alignment", "heterogeneity", "orthogonal"
        },
        "opal_supportreleaseguard": {
            "logit", "representation", "alignment", "heterogeneity", "orthogonal"
        },
        "opal_pairedlocalguard": {
            "logit", "representation", "alignment", "heterogeneity", "orthogonal"
        },
        "opal_cvr": {
            "logit", "representation", "alignment", "heterogeneity", "orthogonal"
        },
    }[method]
    values = {
        "logit": config.opal_logit_weight,
        "representation": config.opal_representation_weight,
        "alignment": config.opal_alignment_weight,
        "heterogeneity": config.opal_heterogeneity_weight,
        "orthogonal": config.opal_orthogonal_weight,
    }
    return {name: float(value if name in enabled else 0.0) for name, value in values.items()}


def _continual_diagnostics(stages: list[dict]) -> dict:
    source_before = stages[0]["source_overlap"].get("auc")
    source_after_target = stages[1]["source_overlap"].get("auc")
    target_after_target = stages[1]["target_overlap"].get("auc")
    target_after_return = stages[2]["target_overlap"].get("auc")
    source_forgetting = (
        float(source_before - source_after_target)
        if source_before is not None and source_after_target is not None else None
    )
    target_forgetting = (
        float(target_after_target - target_after_return)
        if target_after_target is not None and target_after_return is not None else None
    )
    values = [value for value in (source_forgetting, target_forgetting) if value is not None]
    return {
        "source_forgetting_after_target_auc": source_forgetting,
        "target_forgetting_after_source_return_auc": target_forgetting,
        "mean_bidirectional_forgetting_auc": float(np.mean(values)) if values else None,
        "target_forward_metrics_before_adaptation": stages[0]["target_overlap"],
        "source_recovery_metrics": stages[2]["source_overlap"],
    }


def _configure_opal_stage(model: nn.Module, stage_index: int, isolate: bool) -> int:
    if stage_index == 0:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(not name.startswith((
                "domain_adapter_down", "domain_adapter_up",
            )))
    elif not isolate:
        for parameter in model.parameters():
            parameter.requires_grad_(True)
    else:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name.startswith(OPAL_PLASTIC_PREFIXES))
    return int(sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad))


def _sideguard_bridge_prefixes(model: nn.Module) -> tuple[str, ...]:
    linear_indices = [
        index for index, module in enumerate(model.deep)
        if isinstance(module, nn.Linear)
    ]
    if len(linear_indices) < 2:
        raise ValueError("SideGuard requires at least two deep linear blocks")
    return tuple(f"deep.{index}." for index in linear_indices[-2:])


def _configure_sideguard_stage(
    model: nn.Module,
    stage_index: int,
    current_domain: int,
    shared_lr_multiplier: float,
) -> int:
    bridge_prefixes = _sideguard_bridge_prefixes(model)
    current_private_prefixes = (
        f"domain_adapter_down.{current_domain}.",
        f"domain_adapter_up.{current_domain}.",
        f"domain_side_tower.{current_domain}.",
    )
    for name, parameter in model.named_parameters():
        if stage_index == 0:
            trainable = not name.startswith((
                "domain_adapter_down", "domain_adapter_up", "domain_side_tower",
            ))
        else:
            trainable = (
                name.startswith((
                    "product_domain_residual", "product_domain_linear",
                    "heterogeneity_gate",
                ))
                or name.startswith(current_private_prefixes)
                or (
                    stage_index == 1
                    and shared_lr_multiplier > 0.0
                    and name.startswith(bridge_prefixes)
                )
            )
        parameter.requires_grad_(trainable)
    return int(sum(
        parameter.numel() for parameter in model.parameters()
        if parameter.requires_grad
    ))


def _sideguard_optimizer_groups(
    model: nn.Module,
    base_learning_rate: float,
    weight_decay: float,
    stage_index: int,
    shared_lr_multiplier: float,
) -> tuple[list[dict], list[dict[str, float | int | str]]]:
    named = [
        (name, parameter) for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    specifications: list[tuple[str, list[nn.Parameter], float, float]] = []
    if stage_index == 0:
        specifications.append((
            "source_shared_and_product",
            [parameter for _, parameter in named],
            base_learning_rate,
            weight_decay,
        ))
    else:
        product = [
            parameter for name, parameter in named
            if _opal_parameter_group(name) == "domain_product"
        ]
        private = [
            parameter for name, parameter in named
            if _opal_parameter_group(name) in {"domain_adapter", "domain_side"}
        ]
        bridge = [
            parameter for name, parameter in named
            if _opal_parameter_group(name) == "shared_core"
        ]
        specifications.extend((
            ("domain_product", product, base_learning_rate, 0.0),
            ("domain_private", private, base_learning_rate, weight_decay),
            (
                "shared_bridge",
                bridge,
                base_learning_rate * shared_lr_multiplier,
                weight_decay,
            ),
        ))
    groups: list[dict] = []
    audit: list[dict[str, float | int | str]] = []
    for name, parameters, learning_rate, group_weight_decay in specifications:
        if not parameters:
            continue
        groups.append({
            "params": parameters,
            "lr": float(learning_rate),
            "weight_decay": float(group_weight_decay),
        })
        audit.append({
            "name": name,
            "parameter_tensors": len(parameters),
            "parameters": int(sum(parameter.numel() for parameter in parameters)),
            "learning_rate": float(learning_rate),
            "weight_decay": float(group_weight_decay),
        })
    if not groups:
        raise ValueError("SideGuard stage has no trainable optimizer parameters")
    return groups, audit


def _sideguard_gradient_transform(
    current_domain: int,
    entity_vocab_size: int,
):
    product_names = {
        "product_domain_residual.weight",
        "product_domain_linear.weight",
        "heterogeneity_gate.weight",
    }
    start = int(current_domain) * int(entity_vocab_size)
    stop = start + int(entity_vocab_size)

    def transform(current: nn.Module) -> dict[str, float]:
        active_norm = 0.0
        inactive_norm = 0.0
        masked_tensors = 0
        for name, parameter in current.named_parameters():
            if name not in product_names or parameter.grad is None:
                continue
            gradient = parameter.grad
            active_norm += float(gradient[start:stop].detach().norm())
            inactive_norm += float(gradient[:start].detach().norm())
            inactive_norm += float(gradient[stop:].detach().norm())
            gradient[:start].zero_()
            gradient[stop:].zero_()
            masked_tensors += 1
        return {
            "sideguard_active_product_gradient_norm": active_norm,
            "sideguard_inactive_product_gradient_norm_before_mask": inactive_norm,
            "sideguard_masked_product_tensors": float(masked_tensors),
        }

    return transform


def _set_sideguard_support_posterior(
    model: nn.Module,
    memory: ProductStateMemory,
    statistics: ProductStageStatistics,
    source_domain: int,
    target_domain: int,
    prior_strength: float,
    bias_clip: float,
) -> dict[str, float | int | bool]:
    if prior_strength <= 0.0:
        raise ValueError("opal_support_prior must be positive")
    if bias_clip <= 0.0:
        raise ValueError("opal_support_bias_clip must be positive")
    rate_by_key = {
        int(key): float(rate) for key, rate in zip(memory.keys, memory.rates)
    }
    keys: list[int] = []
    values: list[float] = []
    epsilon = 1e-5
    for key, count, positives in zip(
        statistics.keys, statistics.counts, statistics.positives
    ):
        entity = int(key) % statistics.entity_vocab_size
        domain = int(key) // statistics.entity_vocab_size
        if domain != target_domain or entity <= 0:
            continue
        source_key = source_domain * statistics.entity_vocab_size + entity
        if source_key not in rate_by_key:
            continue
        source_rate = float(np.clip(rate_by_key[source_key], epsilon, 1.0 - epsilon))
        posterior = (
            float(positives) + prior_strength * source_rate
        ) / (float(count) + prior_strength)
        posterior = float(np.clip(posterior, epsilon, 1.0 - epsilon))
        bias = math.log(posterior / (1.0 - posterior))
        bias -= math.log(source_rate / (1.0 - source_rate))
        keys.append(int(key))
        values.append(float(np.clip(bias, -bias_clip, bias_clip)))
    model.set_support_posterior_bias(
        torch.tensor(keys, dtype=torch.long),
        torch.tensor(values, dtype=torch.float32),
    )
    buffer_summary = model.support_posterior_summary()
    return {
        **buffer_summary,
        "matched_target_states": len(keys),
        "prior_strength": float(prior_strength),
        "bias_clip": float(bias_clip),
        "max_abs_bias": float(max((abs(value) for value in values), default=0.0)),
    }


def _opal_gradient_transform(model: nn.Module, scale: float):
    def transform(current: nn.Module) -> dict[str, float]:
        shared_norm = 0.0
        for name, parameter in current.named_parameters():
            if parameter.grad is not None and not name.startswith(OPAL_PLASTIC_PREFIXES):
                shared_norm += float(parameter.grad.detach().norm())
                parameter.grad.mul_(scale)
        return {"opal_shared_gradient_norm_before_scaling": shared_norm}

    return transform


def _opal_parameter_group(name: str) -> str:
    if name.startswith("backbone."):
        return "shared_core"
    if name.startswith(("domain_adapter_down", "domain_adapter_up")):
        return "domain_adapter"
    if name.startswith(("domain_product_residual", "domain_product_gate")):
        return "domain_product"
    if name.startswith("domain_side_tower"):
        return "domain_side"
    if name.startswith((
        "product_domain_residual", "product_domain_linear", "heterogeneity_gate",
    )):
        return "domain_product"
    return "shared_core"


def _opal_parameter_snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().clone()
        for name, parameter in model.named_parameters()
    }


def _opal_parameter_update_diagnostics(
    model: nn.Module,
    before: dict[str, torch.Tensor],
) -> dict[str, dict[str, float | int]]:
    groups: dict[str, dict[str, float | int]] = {}
    for name, parameter in model.named_parameters():
        group = _opal_parameter_group(name)
        diagnostics = groups.setdefault(group, {
            "parameters": 0,
            "trainable_parameters": 0,
            "updated_tensors": 0,
            "update_l2_squared": 0.0,
            "update_max_abs": 0.0,
        })
        diagnostics["parameters"] += parameter.numel()
        if parameter.requires_grad:
            diagnostics["trainable_parameters"] += parameter.numel()
        delta = parameter.detach().cpu() - before[name]
        delta_squared = float(delta.float().square().sum())
        delta_max = float(delta.float().abs().max()) if delta.numel() else 0.0
        diagnostics["update_l2_squared"] += delta_squared
        diagnostics["update_max_abs"] = max(
            float(diagnostics["update_max_abs"]), delta_max
        )
        if delta_max > 0.0:
            diagnostics["updated_tensors"] += 1
    for diagnostics in groups.values():
        diagnostics["update_l2"] = math.sqrt(float(diagnostics.pop("update_l2_squared")))
    return groups


def _configure_functionguard_stage(
    model: nn.Module,
    stage_index: int,
    current_domain: int,
    shared_lr_multiplier: float,
) -> int:
    tail_prefixes = _sideguard_bridge_prefixes(model)
    current_private_prefixes = (
        f"domain_adapter_down.{current_domain}.",
        f"domain_adapter_up.{current_domain}.",
    )
    for name, parameter in model.named_parameters():
        if stage_index == 0:
            trainable = not name.startswith((
                "domain_adapter_down", "domain_adapter_up", "domain_side_tower",
            ))
        else:
            trainable = (
                name.startswith((
                    "product_domain_residual",
                    "product_domain_linear",
                    "heterogeneity_gate",
                ))
                or name.startswith(current_private_prefixes)
                or (
                    stage_index == 1
                    and shared_lr_multiplier > 0.0
                    and name.startswith(tail_prefixes)
                )
            )
        parameter.requires_grad_(trainable)
    return int(sum(
        parameter.numel() for parameter in model.parameters()
        if parameter.requires_grad
    ))


def _functionguard_optimizer_groups(
    model: nn.Module,
    base_learning_rate: float,
    weight_decay: float,
    stage_index: int,
    shared_lr_multiplier: float,
) -> tuple[list[dict], list[dict[str, float | int | str]]]:
    named = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    specifications: list[tuple[str, list[nn.Parameter], float, float]] = []
    if stage_index == 0:
        specifications.append((
            "source_shared_and_product",
            [parameter for _, parameter in named],
            base_learning_rate,
            weight_decay,
        ))
    else:
        specifications.extend((
            (
                "domain_product",
                [
                    parameter for name, parameter in named
                    if _opal_parameter_group(name) == "domain_product"
                ],
                base_learning_rate,
                0.0,
            ),
            (
                "domain_adapter",
                [
                    parameter for name, parameter in named
                    if _opal_parameter_group(name) == "domain_adapter"
                ],
                base_learning_rate,
                weight_decay,
            ),
            (
                "shared_tail",
                [
                    parameter for name, parameter in named
                    if _opal_parameter_group(name) == "shared_core"
                ],
                base_learning_rate * shared_lr_multiplier,
                weight_decay,
            ),
        ))
    groups: list[dict] = []
    audit: list[dict[str, float | int | str]] = []
    for name, parameters, learning_rate, group_weight_decay in specifications:
        if not parameters:
            continue
        groups.append({
            "params": parameters,
            "lr": float(learning_rate),
            "weight_decay": float(group_weight_decay),
        })
        audit.append({
            "name": name,
            "parameter_tensors": len(parameters),
            "parameters": int(sum(
                parameter.numel() for parameter in parameters
            )),
            "learning_rate": float(learning_rate),
            "weight_decay": float(group_weight_decay),
        })
    if not groups:
        raise ValueError(
            "FunctionGuard stage has no trainable optimizer parameters"
        )
    return groups, audit


def _functionguard_gradient_transform(
    current_domain: int,
    entity_vocab_size: int,
):
    sideguard_transform = _sideguard_gradient_transform(
        current_domain, entity_vocab_size
    )

    def transform(current: nn.Module) -> dict[str, float]:
        return {
            name.replace("sideguard", "functionguard"): value
            for name, value in sideguard_transform(current).items()
        }

    return transform


def _sparsefisher_shared_subgroup(name: str) -> str:
    while name.startswith("backbone."):
        name = name[len("backbone."):]
    if name == "features.embedding.weight":
        return "non_product_embedding"
    if name.startswith("features.linear") or name == "features.bias":
        return "linear_bias"
    if name.startswith((
        "features.entity_embedding", "features.entity_linear"
    )):
        return "shared_product"
    if name.startswith(("deep.0.", "deep.3.")):
        return "deep_early"
    if name.startswith(("deep.6.", "deep.9.")):
        return "deep_tail"
    return "other_shared"


def _sparsefisher_group_update_diagnostics(
    model: nn.Module,
    before: dict[str, torch.Tensor],
) -> dict[str, dict[str, float | int]]:
    groups: dict[str, dict[str, float | int]] = {}
    for name, parameter in model.named_parameters():
        if _opal_parameter_group(name) != "shared_core":
            continue
        group = _sparsefisher_shared_subgroup(name)
        values = groups.setdefault(group, {
            "parameters": 0,
            "trainable_parameters": 0,
            "updated_tensors": 0,
            "update_l2_squared": 0.0,
            "update_max_abs": 0.0,
        })
        values["parameters"] += parameter.numel()
        if parameter.requires_grad:
            values["trainable_parameters"] += parameter.numel()
        delta = parameter.detach().cpu() - before[name]
        delta_squared = float(delta.float().square().sum())
        delta_max = float(delta.float().abs().max()) if delta.numel() else 0.0
        values["update_l2_squared"] += delta_squared
        values["update_max_abs"] = max(
            float(values["update_max_abs"]), delta_max
        )
        if delta_max > 0.0:
            values["updated_tensors"] += 1
    for values in groups.values():
        values["update_l2"] = math.sqrt(
            float(values.pop("update_l2_squared"))
        )
    return groups


def _configure_sparsefisher_stage(
    model: nn.Module,
    stage_index: int,
    current_domain: int,
    disable_platform_adapter: bool = False,
) -> int:
    portable = bool(getattr(model, "portable_opal_backbone", False))
    current_adapter_prefixes = (
        f"domain_adapter_down.{current_domain}.",
        f"domain_adapter_up.{current_domain}.",
    )
    current_product_prefixes = (
        f"domain_product_residual.{current_domain}.",
        f"domain_product_gate.{current_domain}.",
    )
    for name, parameter in model.named_parameters():
        group = _opal_parameter_group(name)
        if portable:
            if stage_index == 0:
                trainable = group == "shared_core"
            elif stage_index == 1:
                trainable = (
                    group == "shared_core"
                    or name.startswith(current_adapter_prefixes)
                    or name.startswith(current_product_prefixes)
                )
            else:
                trainable = (
                    name.startswith(current_adapter_prefixes)
                    or name.startswith(current_product_prefixes)
                )
        else:
            if stage_index == 0:
                trainable = group not in {"domain_adapter", "domain_side"}
            elif stage_index == 1:
                trainable = (
                    group == "shared_core"
                    or group == "domain_product"
                    or name.startswith(current_adapter_prefixes)
                )
            else:
                trainable = (
                    group == "domain_product"
                    or name.startswith(current_adapter_prefixes)
                )
        if disable_platform_adapter and group == "domain_adapter":
            trainable = False
        parameter.requires_grad_(trainable)
    return int(sum(
        parameter.numel() for parameter in model.parameters()
        if parameter.requires_grad
    ))


def _sparsefisher_optimizer_groups(
    model: nn.Module,
    learning_rate: float,
    weight_decay: float,
    stage_index: int,
) -> tuple[list[dict], list[dict[str, float | int | str]]]:
    named = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    if stage_index == 0:
        specifications = [(
            "source_shared_and_product",
            [parameter for _, parameter in named],
            learning_rate,
            weight_decay,
        )]
    else:
        specifications = [
            (
                "domain_product_current_rows",
                [
                    parameter for name, parameter in named
                    if _opal_parameter_group(name) == "domain_product"
                ],
                learning_rate,
                0.0,
            ),
            (
                "current_domain_adapter",
                [
                    parameter for name, parameter in named
                    if _opal_parameter_group(name) == "domain_adapter"
                ],
                learning_rate,
                weight_decay,
            ),
            (
                "full_shared_core",
                [
                    parameter for name, parameter in named
                    if _opal_parameter_group(name) == "shared_core"
                ],
                learning_rate,
                weight_decay,
            ),
        ]
    groups: list[dict] = []
    audit: list[dict[str, float | int | str]] = []
    for name, parameters, group_lr, group_decay in specifications:
        if not parameters:
            continue
        groups.append({
            "params": parameters,
            "lr": float(group_lr),
            "weight_decay": float(group_decay),
        })
        audit.append({
            "name": name,
            "parameter_tensors": len(parameters),
            "parameters": int(sum(
                parameter.numel() for parameter in parameters
            )),
            "learning_rate": float(group_lr),
            "weight_decay": float(group_decay),
        })
    if not groups:
        raise ValueError("SparseFisherGuard stage has no trainable parameters")
    return groups, audit


def _sparsefisher_gradient_transform(
    current_domain: int,
    entity_vocab_size: int,
    shared_gradient_scale: float,
    scale_shared: bool,
):
    product_transform = _sideguard_gradient_transform(
        current_domain, entity_vocab_size
    )

    def transform(current: nn.Module) -> dict[str, float]:
        result = {
            name.replace("sideguard", "sparsefisherguard"): value
            for name, value in product_transform(current).items()
        }
        if scale_shared:
            shared_result = _opal_gradient_transform(
                current, shared_gradient_scale
            )(current)
            result.update({
                name.replace("opal_", "sparsefisherguard_"): value
                for name, value in shared_result.items()
            })
        return result

    return transform


def _build_sparse_fisher_memory(
    model: nn.Module,
    dataset: _IndexedCachedDataset,
    base: ExperimentConfig,
    topk: int,
) -> SparseFisherMemory:
    if topk <= 0:
        raise ValueError("opal_sparse_fisher_topk must be positive")
    if base.fisher_batches <= 0:
        raise ValueError("fisher_batches must be positive")
    named_parameters = dict(model.named_parameters())
    candidates = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if _opal_parameter_group(name) == "shared_core"
    ]
    mapping: list[dict] = []
    offset = 0
    for name, parameter in candidates:
        mapping.append({
            "name": name,
            "offset": offset,
            "numel": parameter.numel(),
            "shape": list(parameter.shape),
            "group": _sparsefisher_shared_subgroup(name),
        })
        offset += parameter.numel()
    if offset >= np.iinfo(np.int32).max:
        raise ValueError("Sparse Fisher global index exceeds int32 range")
    requested = min(int(topk), offset)
    previous_requires_grad = {
        name: parameter.requires_grad
        for name, parameter in model.named_parameters()
    }
    was_training = model.training
    fisher = {
        name: torch.zeros_like(parameter, device="cpu", dtype=torch.float32)
        for name, parameter in candidates
    }
    batches = 0
    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
    try:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name in fisher)
        model.eval()
        for features, labels, domains in _loader(
            dataset, base.batch_size, True, base
        ):
            features = features.to(base.device, non_blocking=True)
            labels = labels.to(base.device, non_blocking=True)
            domains = domains.to(base.device, non_blocking=True)
            model.zero_grad(set_to_none=True)
            loss_fn(model(features, domains), labels).backward()
            batch_rows = max(len(labels), 1)
            for name, parameter in candidates:
                if parameter.grad is not None:
                    fisher[name].add_(
                        parameter.grad.detach().float().cpu().square().div(
                            batch_rows
                        )
                    )
            batches += 1
            if batches >= base.fisher_batches:
                break
        for value in fisher.values():
            value.div_(max(batches, 1))
    finally:
        model.zero_grad(set_to_none=True)
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(previous_requires_grad[name])
        model.train(was_training)
    if batches == 0:
        raise ValueError("Sparse Fisher received no source batches")

    importance_chunks: list[torch.Tensor] = []
    index_chunks: list[torch.Tensor] = []
    source_chunks: list[torch.Tensor] = []
    for entry in mapping:
        name = str(entry["name"])
        flat_fisher = fisher[name].reshape(-1)
        local_count = min(requested, flat_fisher.numel())
        values, local_indices = torch.topk(
            flat_fisher, local_count, largest=True, sorted=False
        )
        source = named_parameters[name].detach().reshape(-1)[
            local_indices.to(named_parameters[name].device)
        ].float().cpu()
        importance_chunks.append(values)
        index_chunks.append(
            local_indices.to(torch.int64) + int(entry["offset"])
        )
        source_chunks.append(source)
    all_importance = torch.cat(importance_chunks)
    all_indices = torch.cat(index_chunks)
    all_source = torch.cat(source_chunks)
    selected_importance, selected = torch.topk(
        all_importance, requested, largest=True, sorted=False
    )
    selected_indices = all_indices[selected]
    selected_source = all_source[selected]
    relative = selected_importance / selected_importance.mean().clamp_min(1e-30)
    normalized = relative.clamp(0.01, 100.0)
    normalized = normalized / normalized.mean().clamp_min(1e-30)
    for entry in mapping:
        start = int(entry["offset"])
        stop = start + int(entry["numel"])
        entry["selected_count"] = int(
            ((selected_indices >= start) & (selected_indices < stop)).sum()
        )
    return SparseFisherMemory(
        flat_index=selected_indices.numpy().astype(np.int32),
        source_value=selected_source.numpy().astype(np.float32),
        normalized_importance=normalized.numpy().astype(np.float16),
        parameter_mapping=mapping,
        requested_topk=topk,
        fisher_batches=batches,
    )


def _build_support_release_multiplier(
    model: nn.Module,
    support_dataset: _IndexedCachedDataset,
    base: ExperimentConfig,
    memory: SparseFisherMemory,
    release_fraction: float,
) -> tuple[np.ndarray, dict[str, float | int | bool | list[float]]]:
    if not 0.0 <= release_fraction <= 1.0:
        raise ValueError(
            "opal_support_fisher_release_fraction must be between 0 and 1"
        )
    multiplier = np.ones(memory.state_count, dtype=np.float32)
    empty_summary: dict[str, float | int | bool | list[float]] = {
        "support_rows": int(len(support_dataset)),
        "support_batches": 0,
        "requested_release_fraction": float(release_fraction),
        "effective_release_fraction": 0.0,
        "released_coordinates": 0,
        "selected_coordinates": memory.state_count,
        "support_fisher_nonzero_coordinates": 0,
        "support_to_source_score_quantiles": [],
        "contains_raw_events": False,
        "persistent_tensor_bytes": 0,
    }
    if not len(support_dataset) or release_fraction <= 0.0:
        return multiplier, empty_summary
    if not memory.state_count:
        raise ValueError("Support release requires non-empty Sparse Fisher memory")

    named_parameters = dict(model.named_parameters())
    global_indices = memory.flat_index.astype(np.int64, copy=False)
    entries: list[
        tuple[str, nn.Parameter, np.ndarray, torch.Tensor]
    ] = []
    candidate_names: set[str] = set()
    for mapping in memory.parameter_mapping:
        name = str(mapping["name"])
        offset = int(mapping["offset"])
        stop = offset + int(mapping["numel"])
        selected_positions = np.flatnonzero(
            (global_indices >= offset) & (global_indices < stop)
        )
        if not len(selected_positions):
            continue
        if name not in named_parameters:
            raise ValueError(f"Support Fisher parameter is missing: {name}")
        local_indices = global_indices[selected_positions] - offset
        parameter = named_parameters[name]
        entries.append((
            name,
            parameter,
            selected_positions,
            torch.from_numpy(local_indices).to(
                device=parameter.device, dtype=torch.long
            ),
        ))
        candidate_names.add(name)

    support_fisher = np.zeros(memory.state_count, dtype=np.float32)
    previous_requires_grad = {
        name: parameter.requires_grad
        for name, parameter in model.named_parameters()
    }
    was_training = model.training
    batches = 0
    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
    try:
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(name in candidate_names)
        model.eval()
        for features, labels, domains in _loader(
            support_dataset, base.batch_size, False, base
        ):
            features = features.to(base.device, non_blocking=True)
            labels = labels.to(base.device, non_blocking=True)
            domains = domains.to(base.device, non_blocking=True)
            model.zero_grad(set_to_none=True)
            loss_fn(model(features, domains), labels).backward()
            batch_rows = max(len(labels), 1)
            for _, parameter, selected_positions, local_indices in entries:
                if parameter.grad is None:
                    continue
                values = parameter.grad.detach().reshape(-1)[
                    local_indices
                ].float().square().div(batch_rows).cpu().numpy()
                support_fisher[selected_positions] += values
            batches += 1
        support_fisher /= max(batches, 1)
    finally:
        model.zero_grad(set_to_none=True)
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(previous_requires_grad[name])
        model.train(was_training)
    if batches == 0:
        raise ValueError("Support Fisher received no support batches")

    source_importance = memory.normalized_importance.astype(np.float32)
    epsilon = np.finfo(np.float32).eps
    normalized_support = support_fisher / max(
        float(support_fisher.mean()), epsilon
    )
    normalized_source = source_importance / max(
        float(source_importance.mean()), epsilon
    )
    score = (normalized_support + epsilon) / (
        normalized_source + epsilon
    )
    order = np.lexsort((global_indices, -score))
    released = int(math.floor(memory.state_count * release_fraction))
    if release_fraction == 1.0:
        released = memory.state_count
    multiplier[order[:released]] = 0.0
    quantiles = np.quantile(
        score.astype(np.float64), [0.0, 0.25, 0.5, 0.75, 1.0]
    ).tolist()
    return multiplier, {
        "support_rows": int(len(support_dataset)),
        "support_batches": batches,
        "requested_release_fraction": float(release_fraction),
        "effective_release_fraction": (
            float(released / memory.state_count)
            if memory.state_count else 0.0
        ),
        "released_coordinates": released,
        "selected_coordinates": memory.state_count,
        "support_fisher_nonzero_coordinates": int(
            np.count_nonzero(support_fisher)
        ),
        "support_to_source_score_quantiles": [
            float(value) for value in quantiles
        ],
        "contains_raw_events": False,
        "persistent_tensor_bytes": 0,
    }


def _solve_support_offsets(
    logits: np.ndarray,
    labels: np.ndarray,
    entity_ids: np.ndarray,
    entity_vocab_size: int,
    target_domain: int,
    l2: float,
    clip: float,
    min_positives: int = 0,
) -> tuple[SupportOffsetMemory, dict[str, object]]:
    logits = np.asarray(logits, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    entity_ids = np.asarray(entity_ids, dtype=np.int64)
    if not (logits.ndim == labels.ndim == entity_ids.ndim == 1):
        raise ValueError("Support offset inputs must be one-dimensional")
    if not (len(logits) == len(labels) == len(entity_ids)):
        raise ValueError("Support offset inputs must have equal lengths")
    if l2 <= 0.0 or not math.isfinite(l2):
        raise ValueError("opal_support_offset_l2 must be finite and positive")
    if clip <= 0.0 or not math.isfinite(clip):
        raise ValueError("opal_support_offset_clip must be finite and positive")
    if min_positives < 0 or min_positives > 5:
        raise ValueError("opal_support_offset_min_positives must be in [0, 5]")
    if not np.isfinite(logits).all():
        raise ValueError("Support base logits must be finite")
    if not np.isin(labels, (0.0, 1.0)).all():
        raise ValueError("Support labels must be binary")
    if len(entity_ids) and (
        int(entity_ids.min()) <= 0
        or int(entity_ids.max()) >= int(entity_vocab_size)
    ):
        raise ValueError("Support offsets require in-vocabulary entity IDs")

    unique, inverse, counts = np.unique(
        entity_ids, return_inverse=True, return_counts=True
    )
    if len(unique) and not bool(np.all(counts == 5)):
        raise ValueError("PairedLocalGuard requires exactly five support rows per entity")
    positive_counts = np.bincount(
        inverse, weights=labels, minlength=len(unique)
    )
    eligible_positions = np.flatnonzero(
        positive_counts >= int(min_positives)
    )
    offsets = np.empty(len(eligible_positions), dtype=np.float64)
    clipped = 0

    def sigmoid(values: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(values, -60.0, 60.0)))

    for output_position, position in enumerate(eligible_positions):
        mask = inverse == position
        current_logits = logits[mask]
        current_labels = labels[mask]

        def derivative(delta: float) -> float:
            return float(
                np.sum(sigmoid(current_logits + delta) - current_labels)
                + l2 * delta
            )

        lower, upper = -float(clip), float(clip)
        if derivative(lower) >= 0.0:
            offsets[output_position] = lower
            clipped += 1
            continue
        if derivative(upper) <= 0.0:
            offsets[output_position] = upper
            clipped += 1
            continue
        for _ in range(64):
            midpoint = 0.5 * (lower + upper)
            if derivative(midpoint) < 0.0:
                lower = midpoint
            else:
                upper = midpoint
        offsets[output_position] = 0.5 * (lower + upper)

    routed_keys = (
        int(target_domain) * int(entity_vocab_size) + unique[eligible_positions]
    ).astype(np.int32)
    memory = SupportOffsetMemory(
        routed_key=routed_keys,
        logit_offset=offsets.astype(np.float16),
    )
    stored_offsets = memory.logit_offset.astype(np.float32)
    summary: dict[str, object] = {
        "support_rows": int(len(labels)),
        "support_entities": memory.state_count,
        "total_support_entities": int(len(unique)),
        "min_support_positives": int(min_positives),
        "rows_per_entity": 5 if memory.state_count else 0,
        "l2": float(l2),
        "clip": float(clip),
        "solver": "bounded_bisection_64",
        "clipped_entities": int(clipped),
        "offset_quantiles": (
            [
                float(value) for value in np.quantile(
                    stored_offsets.astype(np.float64),
                    [0.0, 0.25, 0.5, 0.75, 1.0],
                )
            ]
            if memory.state_count else []
        ),
        "contains_raw_events": False,
        "tensor_bytes": memory.tensor_bytes,
    }
    return memory, summary


def _build_support_offset_memory(
    model: nn.Module,
    support_dataset: _IndexedCachedDataset,
    base: ExperimentConfig,
    entity_vocab_size: int,
    target_domain: int,
    l2: float,
    clip: float,
    min_positives: int,
) -> tuple[SupportOffsetMemory, dict[str, object]]:
    if len(support_dataset):
        domains = np.asarray(
            support_dataset.base.domains[support_dataset.indices],
            dtype=np.int64,
        )
        if not bool(np.all(domains == int(target_domain))):
            raise ValueError("Support offsets may only use the target domain")
    logits = _evaluation_logits(model, support_dataset, base)
    labels = np.asarray(
        support_dataset.base.labels[support_dataset.indices], dtype=np.float32
    )
    return _solve_support_offsets(
        logits,
        labels,
        _entity_values(support_dataset),
        entity_vocab_size,
        target_domain,
        l2,
        clip,
        min_positives,
    )


def _evaluate_with_support_offsets(
    model: nn.Module,
    dataset: _IndexedCachedDataset,
    base: ExperimentConfig,
    memory: SupportOffsetMemory,
    entity_vocab_size: int,
    target_domain: int,
    prior_strength: float,
) -> dict:
    logits = _evaluation_logits_with_support_offsets(
        model,
        dataset,
        base,
        memory,
        entity_vocab_size,
        target_domain,
    )
    entities = _entity_values(dataset).astype(np.int64)
    probabilities = 1.0 / (
        1.0 + np.exp(-np.clip(logits, -60.0, 60.0))
    )
    labels = np.asarray(
        dataset.base.labels[dataset.indices], dtype=np.float32
    )
    return {
        **binary_metrics(labels, probabilities),
        "item_metrics": _item_metrics(
            labels, probabilities, entities, prior_strength
        ),
    }


def _evaluation_logits_with_support_offsets(
    model: nn.Module,
    dataset: _IndexedCachedDataset,
    base: ExperimentConfig,
    memory: SupportOffsetMemory,
    entity_vocab_size: int,
    target_domain: int,
) -> np.ndarray:
    logits = _evaluation_logits(model, dataset, base).astype(np.float64)
    entities = _entity_values(dataset).astype(np.int64)
    offsets = np.zeros(len(logits), dtype=np.float64)
    if memory.state_count:
        routed_keys = (
            int(target_domain) * int(entity_vocab_size) + entities
        ).astype(np.int64)
        order = np.argsort(memory.routed_key.astype(np.int64))
        stored_keys = memory.routed_key[order].astype(np.int64)
        positions = np.searchsorted(stored_keys, routed_keys)
        valid = positions < len(stored_keys)
        matched = np.zeros(len(routed_keys), dtype=bool)
        matched[valid] = stored_keys[positions[valid]] == routed_keys[valid]
        offsets[matched] = memory.logit_offset[order][
            positions[matched]
        ].astype(np.float64)
    return logits + offsets


def _save_portable_private_state(
    model: nn.Module,
    output_dir: Path,
) -> dict[str, object]:
    arrays: dict[str, np.ndarray] = {}
    parameter_names: list[str] = []
    for name, parameter in model.named_parameters():
        if _opal_parameter_group(name) == "shared_core":
            continue
        key = name.replace(".", "__")
        arrays[key] = parameter.detach().float().cpu().numpy().astype(np.float16)
        parameter_names.append(name)
    np.savez_compressed(output_dir / "portable_opal_private_state.npz", **arrays)
    tensor_bytes = int(sum(array.nbytes for array in arrays.values()))
    summary: dict[str, object] = {
        "state_count": int(sum(array.size for array in arrays.values())),
        "tensor_bytes": tensor_bytes,
        "contains_raw_events": False,
        "dtype": "float16",
        "parameter_names": parameter_names,
        "stored_fields": [
            "domain_low_rank_adapter",
            "domain_item_conditioned_residual",
            "domain_item_gate",
        ],
    }
    (output_dir / "portable_opal_private_state.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return summary


def _run_backbone_pairedlocal(
    model: nn.Module,
    train_source: _IndexedCachedDataset,
    train_target: _IndexedCachedDataset,
    support_target: _IndexedCachedDataset,
    val_target: _IndexedCachedDataset,
    test_source: _IndexedCachedDataset,
    test_target: _IndexedCachedDataset,
    target_domain: int,
    base: ExperimentConfig,
    config: OverlapBaselineConfig,
    metadata: CacheMetadata,
    output_dir: Path,
) -> tuple[dict, list[dict]]:
    if config.opal_backbone not in {"hamur", "global", "target_only"}:
        raise ValueError(
            "opal_backbone must be one of: hamur, global, target_only"
        )
    support_indices = np.asarray(support_target.indices, dtype=np.int64)
    background_indices = _paired_target_background_indices(
        np.asarray(train_target.indices, dtype=np.int64), support_indices
    )
    target_background = _view(train_target.base, background_indices)
    training_data: Dataset = target_background
    if config.opal_backbone != "target_only":
        training_data = ConcatDataset((train_source, target_background))
    history = fit_model(
        model,
        training_data,
        val_target,
        base,
        epoch_evaluation_data=test_target,
        record_epoch_metrics=config.record_epochs,
    )
    entity_vocab_size = int(metadata.manifest["entity_vocab_size"])
    memory, offset_summary = _build_support_offset_memory(
        model,
        support_target,
        base,
        entity_vocab_size,
        target_domain,
        config.opal_support_offset_l2,
        config.opal_support_offset_clip,
        config.opal_support_offset_min_positives,
    )
    memory_summary = memory.save(output_dir)
    result = {
        "target": _evaluate_with_support_offsets(
            model,
            test_target,
            base,
            memory,
            entity_vocab_size,
            target_domain,
            config.source_prior_strength,
        ),
        "target_before_support_offset": _evaluate(
            model, test_target, base, config.source_prior_strength
        ),
        "source": _evaluate(
            model, test_source, base, config.source_prior_strength
        ),
        "validation_target": _evaluate(
            model, val_target, base, config.source_prior_strength
        ),
        "memory": memory_summary,
        "paired_local": {
            **offset_summary,
            "backbone": config.opal_backbone,
            "target_train_rows": int(len(train_target)),
            "target_background_rows": int(len(target_background)),
            "support_removed_from_backbone_training": True,
        },
    }
    details = [{
        "phase": "paired_background_training",
        "backbone": config.opal_backbone,
        "history": history,
        "support_offset": offset_summary,
    }]
    return result, details


def _run_backbone_sequential(
    model: nn.Module,
    train_source: _IndexedCachedDataset,
    train_target: _IndexedCachedDataset,
    support_target: _IndexedCachedDataset,
    val_source: _IndexedCachedDataset,
    val_target: _IndexedCachedDataset,
    test_source: _IndexedCachedDataset,
    test_target: _IndexedCachedDataset,
    source_domain: int,
    target_domain: int,
    base: ExperimentConfig,
    config: OverlapBaselineConfig,
) -> tuple[dict, list[dict]]:
    supported_backbones = {
        "deepfm", "shared_residual", "ple", "star", "hamur"
    }
    if config.opal_backbone not in supported_backbones:
        raise ValueError(
            "backbone_sequential requires one of: "
            + ", ".join(sorted(supported_backbones))
        )
    if bool(getattr(model, "portable_opal_backbone", False)):
        raise ValueError("backbone_sequential requires the native backbone")

    support_indices = np.asarray(support_target.indices, dtype=np.int64)
    target_indices = np.asarray(train_target.indices, dtype=np.int64)
    background_indices = _paired_target_background_indices(
        target_indices, support_indices
    )
    if len(background_indices) + len(support_indices) != len(target_indices):
        raise ValueError(
            "Sequential backbone support removal produced inconsistent rows"
        )
    target_background = _view(
        train_target.base, background_indices.astype(np.int64)
    )
    stages: list[dict] = []
    target_logits_before_revisit: np.ndarray | None = None
    validation_target_after_adaptation: dict | None = None
    target_return_audit: dict[str, float | bool] = {
        "target_logits_exact": False,
        "target_logits_max_abs_difference": math.inf,
    }
    sequence = (
        ("source", train_source, val_source, source_domain),
        ("target_background", target_background, val_target, target_domain),
        ("source_revisit", train_source, val_source, source_domain),
    )
    for stage_index, (
        stage_name, current, validation, current_domain
    ) in enumerate(sequence):
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        before = _opal_parameter_snapshot(model)
        validation_data: Dataset | None = (
            validation if len(validation) else None
        )
        history = fit_model(
            model,
            current,
            validation_data,
            base,
            epoch_evaluation_data=test_target,
            record_epoch_metrics=config.record_epochs,
        )
        source_metrics = _evaluate(
            model, test_source, base, config.source_prior_strength
        )
        target_metrics = _evaluate(
            model, test_target, base, config.source_prior_strength
        )
        if stage_index == 1:
            target_logits_before_revisit = _evaluation_logits(
                model, test_target, base
            )
            validation_target_after_adaptation = _evaluate(
                model, val_target, base, config.source_prior_strength
            )
        elif stage_index == 2:
            if target_logits_before_revisit is None:
                raise RuntimeError("Missing target logits before revisit")
            target_logits_after_revisit = _evaluation_logits(
                model, test_target, base
            )
            max_difference = (
                float(np.max(np.abs(
                    target_logits_before_revisit - target_logits_after_revisit
                )))
                if len(target_logits_before_revisit) else 0.0
            )
            target_return_audit = {
                "target_logits_exact": bool(np.array_equal(
                    target_logits_before_revisit,
                    target_logits_after_revisit,
                )),
                "target_logits_max_abs_difference": max_difference,
            }
        stages.append({
            "stage": stage_name,
            "history": history,
            "source_overlap": source_metrics,
            "target_overlap": target_metrics,
            "trainable_parameters": int(sum(
                parameter.numel() for parameter in model.parameters()
                if parameter.requires_grad
            )),
            "parameter_updates": _opal_parameter_update_diagnostics(
                model, before
            ),
            "memory_state_count": 0,
            "memory_tensor_bytes": 0,
            "memory_contains_raw_events": False,
            "parameter_routing": {
                "policy": "native_backbone_all_parameters",
                "current_domain": int(current_domain),
                "effective_shared_gradient_scale": 1.0,
            },
        })
    diagnostics = _continual_diagnostics(stages)
    diagnostics.update(target_return_audit)
    return {
        "target": stages[1]["target_overlap"],
        "source_after_target": stages[1]["source_overlap"],
        "validation_target": validation_target_after_adaptation or {},
        "continual": diagnostics,
        "memory": {
            "state_count": 0,
            "tensor_bytes": 0,
            "contains_raw_events": False,
            "stored_fields": [],
        },
        "paired_background": {
            "backbone": config.opal_backbone,
            "target_train_rows": int(len(train_target)),
            "target_background_rows": int(len(target_background)),
            "support_rows": int(len(support_target)),
            "support_removed_from_shared_training": True,
        },
        "model_parameters": int(sum(
            parameter.numel() for parameter in model.parameters()
        )),
    }, stages


def _run_portable_opal(
    model: nn.Module,
    train_source: _IndexedCachedDataset,
    train_target: _IndexedCachedDataset,
    support_target: _IndexedCachedDataset,
    val_source: _IndexedCachedDataset,
    val_target: _IndexedCachedDataset,
    test_source: _IndexedCachedDataset,
    test_target: _IndexedCachedDataset,
    source_domain: int,
    target_domain: int,
    base: ExperimentConfig,
    config: OverlapBaselineConfig,
    metadata: CacheMetadata,
    output_dir: Path,
) -> tuple[dict, list[dict]]:
    supported_backbones = {
        "deepfm", "shared_residual", "ple", "star", "hamur"
    }
    if config.opal_backbone not in supported_backbones:
        raise ValueError(
            "opal_backbone must be one of: "
            + ", ".join(sorted(supported_backbones))
        )
    if not bool(getattr(model, "portable_opal_backbone", False)):
        raise ValueError("opal_backbone requires PortableOPALBackbone")
    if not 0.0 <= config.opal_shared_gradient_scale <= 1.0:
        raise ValueError(
            "opal_shared_gradient_scale must be between 0 and 1"
        )
    if config.opal_sparse_fisher_topk <= 0:
        raise ValueError("opal_sparse_fisher_topk must be positive")
    if config.opal_sparse_fisher_weight < 0.0:
        raise ValueError("opal_sparse_fisher_weight must be non-negative")
    if any((
        config.opal_ablation_disable_sparse_fisher,
        config.opal_ablation_disable_platform_adapter,
    )):
        raise ValueError(
            "Sparse-Fisher and platform-adapter ablation flags are not "
            "valid for opal_backbone"
        )
    support_training_mode = config.opal_support_training_mode
    target_uses_support = support_training_mode == "protected_update"
    support_offset_enabled = (
        support_training_mode == "local_offset"
        and not config.opal_ablation_disable_support_offset
    )

    support_indices = np.asarray(support_target.indices, dtype=np.int64)
    target_indices = np.asarray(train_target.indices, dtype=np.int64)
    background_indices = _paired_target_background_indices(
        target_indices, support_indices
    )
    if len(background_indices) + len(support_indices) != len(target_indices):
        raise ValueError(
            "Portable OPAL support removal produced inconsistent rows"
        )
    target_background = _view(
        train_target.base, background_indices.astype(np.int64)
    )
    target_training = _portable_target_training_dataset(
        train_target,
        target_background,
        support_training_mode,
    )
    entity_vocab_size = int(metadata.manifest["entity_vocab_size"])
    fisher_memory = SparseFisherMemory()
    support_offset_memory = SupportOffsetMemory()
    support_offset_summary: dict[str, object] = {
        "support_rows": 0,
        "support_entities": 0,
        "contains_raw_events": False,
        "tensor_bytes": 0,
    }
    private_parameter_count = int(sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if _opal_parameter_group(name) != "shared_core"
    ))
    private_tensor_bytes = 2 * private_parameter_count
    stages: list[dict] = []
    target_logits_before_revisit: np.ndarray | None = None
    target_private_snapshot: dict[str, torch.Tensor] | None = None
    target_return_audit: dict[str, float | bool] = {
        "target_logits_exact": False,
        "target_logits_max_abs_difference": math.inf,
        "target_private_exact": False,
        "target_private_max_abs_difference": math.inf,
    }
    sequence = (
        ("source", train_source, val_source, source_domain),
        (
            "target_with_support" if target_uses_support
            else "target_background",
            target_training,
            val_target,
            target_domain,
        ),
        ("source_revisit", train_source, val_source, source_domain),
    )
    for stage_index, (
        stage_name, current, validation, current_domain
    ) in enumerate(sequence):
        trainable_parameters = _configure_sparsefisher_stage(
            model, stage_index, current_domain
        )
        optimizer_groups, optimizer_audit = _sparsefisher_optimizer_groups(
            model,
            base.learning_rate,
            base.weight_decay,
            stage_index,
        )
        before = _opal_parameter_snapshot(model)
        fisher_regularizer = (
            SparseFisherRegularizer(
                model,
                fisher_memory,
                next(model.parameters()).device,
                config.opal_sparse_fisher_weight,
            )
            if stage_index == 1 else None
        )
        validation_data: Dataset | None = (
            validation if len(validation) else None
        )
        history = fit_model(
            model,
            current,
            validation_data,
            base,
            batch_regularizer=fisher_regularizer,
            gradient_transform=(
                _sparsefisher_gradient_transform(
                    current_domain,
                    entity_vocab_size,
                    config.opal_shared_gradient_scale,
                    True,
                )
                if stage_index == 1 else None
            ),
            optimizer_parameter_groups=optimizer_groups,
            epoch_evaluation_data=test_target,
            record_epoch_metrics=config.record_epochs,
        )
        parameter_updates = _opal_parameter_update_diagnostics(model, before)
        shared_updates = _sparsefisher_group_update_diagnostics(model, before)

        if stage_index == 0:
            fisher_memory = _build_sparse_fisher_memory(
                model,
                train_source,
                base,
                config.opal_sparse_fisher_topk,
            )
        elif stage_index == 1:
            if support_offset_enabled:
                support_offset_memory, support_offset_summary = (
                    _build_support_offset_memory(
                        model,
                        support_target,
                        base,
                        entity_vocab_size,
                        target_domain,
                        config.opal_support_offset_l2,
                        config.opal_support_offset_clip,
                        config.opal_support_offset_min_positives,
                    )
                )
            else:
                support_offset_summary = {
                    "support_rows": int(len(support_target)),
                    "support_entities": 0,
                    "contains_raw_events": False,
                    "tensor_bytes": 0,
                    "disabled": True,
                    "disabled_reason": (
                        "support_used_in_protected_target_update"
                        if target_uses_support
                        else "support_offset_ablation"
                    ),
                }
            target_logits_before_revisit = (
                _evaluation_logits_with_support_offsets(
                    model,
                    test_target,
                    base,
                    support_offset_memory,
                    entity_vocab_size,
                    target_domain,
                )
            )
            target_prefixes = (
                f"domain_adapter_down.{target_domain}.",
                f"domain_adapter_up.{target_domain}.",
                f"domain_product_residual.{target_domain}.",
                f"domain_product_gate.{target_domain}.",
            )
            target_private_snapshot = {
                name: parameter.detach().cpu().clone()
                for name, parameter in model.named_parameters()
                if name.startswith(target_prefixes)
            }
        elif stage_index == 2:
            if (
                target_logits_before_revisit is None
                or target_private_snapshot is None
            ):
                raise RuntimeError("Missing target state before source revisit")
            target_logits_after_revisit = (
                _evaluation_logits_with_support_offsets(
                    model,
                    test_target,
                    base,
                    support_offset_memory,
                    entity_vocab_size,
                    target_domain,
                )
            )
            logits_max = (
                float(np.max(np.abs(
                    target_logits_before_revisit - target_logits_after_revisit
                )))
                if len(target_logits_before_revisit) else 0.0
            )
            named_parameters = dict(model.named_parameters())
            private_max = max(
                (
                    float((
                        named_parameters[name].detach().cpu() - value
                    ).float().abs().max())
                    for name, value in target_private_snapshot.items()
                ),
                default=0.0,
            )
            target_return_audit = {
                "target_logits_exact": bool(np.array_equal(
                    target_logits_before_revisit,
                    target_logits_after_revisit,
                )),
                "target_logits_max_abs_difference": logits_max,
                "target_private_exact": private_max == 0.0,
                "target_private_max_abs_difference": private_max,
            }

        source_metrics = _evaluate(
            model, test_source, base, config.source_prior_strength
        )
        target_metrics = (
            _evaluate_with_support_offsets(
                model,
                test_target,
                base,
                support_offset_memory,
                entity_vocab_size,
                target_domain,
                config.source_prior_strength,
            )
            if stage_index >= 1 else
            _evaluate(
                model, test_target, base, config.source_prior_strength
            )
        )
        stages.append({
            "stage": stage_name,
            "history": history,
            "source_overlap": source_metrics,
            "target_overlap": target_metrics,
            "trainable_parameters": trainable_parameters,
            "memory_state_count": int(
                fisher_memory.state_count
                + support_offset_memory.state_count
                + private_parameter_count
            ),
            "memory_tensor_bytes": int(
                fisher_memory.tensor_bytes
                + support_offset_memory.tensor_bytes
                + private_tensor_bytes
            ),
            "memory_contains_raw_events": False,
            "parameter_routing": {
                "policy": (
                    "source_native_backbone_only"
                    if stage_index == 0 else (
                        "target_shared_backbone_plus_target_private"
                        if stage_index == 1
                        else "source_private_only"
                    )
                ),
                "current_domain": int(current_domain),
                "effective_shared_gradient_scale": (
                    1.0 if stage_index == 0 else (
                        config.opal_shared_gradient_scale
                        if stage_index == 1 else 0.0
                    )
                ),
                "optimizer_groups": optimizer_audit,
                "groups": parameter_updates,
                "shared_subgroups": shared_updates,
            },
        })

    fisher_summary = fisher_memory.save(output_dir)
    support_summary = support_offset_memory.save(output_dir)
    private_summary = _save_portable_private_state(model, output_dir)
    memory_summary = {
        "state_count": int(
            fisher_memory.state_count
            + support_offset_memory.state_count
            + int(private_summary["state_count"])
        ),
        "tensor_bytes": int(
            fisher_memory.tensor_bytes
            + support_offset_memory.tensor_bytes
            + int(private_summary["tensor_bytes"])
        ),
        "contains_raw_events": False,
        "sparse_fisher_tensor_bytes": fisher_memory.tensor_bytes,
        "support_offset_tensor_bytes": support_offset_memory.tensor_bytes,
        "portable_private_tensor_bytes": int(
            private_summary["tensor_bytes"]
        ),
        "sparse_fisher": fisher_summary,
        "support_offset": support_summary,
        "portable_private": private_summary,
        "stored_fields": [
            "sparse_fisher_memory",
            "support_offset_memory",
            "portable_opal_private_state",
        ],
    }
    (output_dir / "opal_memory_summary.json").write_text(
        json.dumps(memory_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    diagnostics = _continual_diagnostics(stages)
    diagnostics.update(target_return_audit)
    paired_audit = {
        **support_offset_summary,
        "backbone": config.opal_backbone,
        "target_train_rows": int(len(train_target)),
        "target_background_rows": int(len(target_background)),
        "target_training_rows": int(len(target_training)),
        "support_training_mode": support_training_mode,
        "support_removed_from_shared_training": not target_uses_support,
        "support_updates_shared_parameters": target_uses_support,
        "source_logits_unchanged_by_support_offset": True,
    }
    return {
        "target": stages[1]["target_overlap"],
        "source_after_target": stages[1]["source_overlap"],
        "validation_target": (
            _evaluate_with_support_offsets(
                model,
                val_target,
                base,
                support_offset_memory,
                entity_vocab_size,
                target_domain,
                config.source_prior_strength,
            )
            if len(val_target) else {}
        ),
        "continual": diagnostics,
        "memory": memory_summary,
        "portable_opal": {
            "backbone": config.opal_backbone,
            "adapter_rank": config.adapter_rank,
            "sparse_fisher_topk": config.opal_sparse_fisher_topk,
            "sparse_fisher_weight": config.opal_sparse_fisher_weight,
            "shared_gradient_scale": config.opal_shared_gradient_scale,
            "support_training_mode": support_training_mode,
            "support_offset_l2": config.opal_support_offset_l2,
            "support_offset_clip": config.opal_support_offset_clip,
        "support_offset_min_positives": (
                config.opal_support_offset_min_positives
            ),
            "support_offset_enabled": support_offset_enabled,
        },
        "pairedlocalguard": paired_audit,
        "model_parameters": int(sum(
            parameter.numel() for parameter in model.parameters()
        )),
    }, stages


@torch.no_grad()
def _apply_support_offset_memory(
    model: nn.Module,
    memory: SupportOffsetMemory,
) -> None:
    if not hasattr(model, "set_support_posterior_bias"):
        raise ValueError("PairedLocalGuard requires an OPAL support buffer")
    model.set_support_posterior_bias(
        torch.from_numpy(memory.routed_key.astype(np.int64, copy=False)),
        torch.from_numpy(memory.logit_offset.astype(np.float32, copy=False)),
    )


@torch.no_grad()
def _build_function_anchor_memory(
    model: nn.Module,
    dataset: _IndexedCachedDataset,
    base: ExperimentConfig,
    entity_vocab_size: int,
) -> ProductFunctionAnchorMemory:
    tail_linears = [
        module for module in list(model.deep.children())[6:]
        if isinstance(module, nn.Linear)
    ]
    if not tail_linears:
        raise ValueError("FunctionGuard requires a shared deep tail")
    hidden_dim = int(tail_linears[0].in_features)
    device = next(model.parameters()).device
    hidden_sum = torch.zeros(
        (entity_vocab_size, hidden_dim),
        dtype=torch.float32,
        device=device,
    )
    counts = torch.zeros(
        entity_vocab_size, dtype=torch.int64, device=device
    )
    was_training = model.training
    model.eval()
    for features, labels, domains in _loader(
        dataset, base.eval_batch_size, False, base
    ):
        del labels
        features = features.to(base.device, non_blocking=True)
        domains = domains.to(base.device, non_blocking=True)
        entity_ids = features[:, model.config.entity_field_index].long()
        valid = (entity_ids > 0) & (entity_ids < entity_vocab_size)
        if not bool(valid.any()):
            continue
        hidden = model.function_anchor_hidden(features, domains)
        valid_entities = entity_ids[valid]
        hidden_sum.index_add_(0, valid_entities, hidden[valid].float())
        counts.index_add_(
            0,
            valid_entities,
            torch.ones_like(valid_entities, dtype=torch.int64),
        )
    entity_ids = torch.nonzero(counts > 0, as_tuple=False).squeeze(1)
    means = hidden_sum[entity_ids] / counts[entity_ids].float().unsqueeze(1)
    teacher_chunks: list[torch.Tensor] = []
    for start in range(0, len(entity_ids), base.eval_batch_size):
        teacher_chunks.append(
            model.function_anchor_tail_logits(
                means[start:start + base.eval_batch_size]
            )
        )
    teacher = (
        torch.cat(teacher_chunks)
        if teacher_chunks
        else torch.empty(0, dtype=torch.float32, device=device)
    )
    memory = ProductFunctionAnchorMemory(
        entity_ids=entity_ids.cpu().numpy().astype(np.int32),
        counts=counts[entity_ids].cpu().numpy().astype(np.int32),
        hidden_mean=means.cpu().numpy().astype(np.float16),
        teacher_tail_logit=teacher.cpu().numpy().astype(np.float16),
    )
    model.train(was_training)
    return memory


def _combine_batch_regularizers(*regularizers):
    def combined(model, features, labels, domains, logits):
        losses: dict[str, torch.Tensor] = {}
        for regularizer in regularizers:
            if regularizer is None:
                continue
            current = regularizer(
                model, features, labels, domains, logits
            )
            duplicate = set(losses).intersection(current)
            if duplicate:
                raise ValueError(
                    f"Duplicate batch regularizer names: {sorted(duplicate)}"
                )
            losses.update(current)
        return losses

    return combined


@torch.no_grad()
def _evaluation_logits(
    model: nn.Module,
    dataset: Dataset,
    base: ExperimentConfig,
) -> np.ndarray:
    was_training = model.training
    model.eval()
    chunks: list[np.ndarray] = []
    for features, labels, domains in _loader(
        dataset, base.eval_batch_size, False, base
    ):
        del labels
        features = features.to(base.device, non_blocking=True)
        domains = domains.to(base.device, non_blocking=True)
        chunks.append(model(features, domains).detach().float().cpu().numpy())
    model.train(was_training)
    return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)


@torch.no_grad()
def _sparsefisher_parameter_group_attribution(
    model: nn.Module,
    source_snapshot: dict[str, torch.Tensor],
    test_source: _IndexedCachedDataset,
    test_target: _IndexedCachedDataset,
    base: ExperimentConfig,
    prior_strength: float,
) -> dict:
    target_snapshot = _opal_parameter_snapshot(model)
    baseline_source = _evaluate(
        model, test_source, base, prior_strength
    )
    baseline_target = _evaluate(
        model, test_target, base, prior_strength
    )
    group_order = (
        "non_product_embedding",
        "linear_bias",
        "shared_product",
        "deep_early",
        "deep_tail",
    )
    groups: dict[str, dict] = {}
    named_parameters = dict(model.named_parameters())
    for group in group_order:
        restored_names = [
            name for name in named_parameters
            if _opal_parameter_group(name) == "shared_core"
            and _sparsefisher_shared_subgroup(name) == group
        ]
        for name in restored_names:
            named_parameters[name].copy_(
                source_snapshot[name].to(named_parameters[name].device)
            )
        restored_source = _evaluate(
            model, test_source, base, prior_strength
        )
        restored_target = _evaluate(
            model, test_target, base, prior_strength
        )
        for name in restored_names:
            named_parameters[name].copy_(
                target_snapshot[name].to(named_parameters[name].device)
            )
        groups[group] = {
            "parameter_names": restored_names,
            "parameter_count": int(sum(
                named_parameters[name].numel() for name in restored_names
            )),
            "source_metrics_after_restore": restored_source,
            "target_metrics_after_restore": restored_target,
            "source_auc_recovery": float(
                restored_source["auc"] - baseline_source["auc"]
            ),
            "target_auc_loss": float(
                baseline_target["auc"] - restored_target["auc"]
            ),
        }
    return {
        "mode": "read_only_one_group_restore_to_source_state",
        "baseline_source_metrics": baseline_source,
        "baseline_target_metrics": baseline_target,
        "groups": groups,
    }


def _run_sparsefisherguard(
    method: str,
    model: nn.Module,
    train_source: _IndexedCachedDataset,
    train_target: _IndexedCachedDataset,
    support_target: _IndexedCachedDataset,
    val_source: _IndexedCachedDataset,
    val_target: _IndexedCachedDataset,
    test_source: _IndexedCachedDataset,
    test_target: _IndexedCachedDataset,
    source_domain: int,
    target_domain: int,
    base: ExperimentConfig,
    config: OverlapBaselineConfig,
    metadata: CacheMetadata,
    output_dir: Path,
) -> tuple[dict, list[dict]]:
    if method not in {
        "opal_sparsefisherguard",
        "opal_supportreleaseguard",
        "opal_pairedlocalguard",
    }:
        raise ValueError(f"Unsupported Sparse Fisher method {method}")
    support_release_enabled = method == "opal_supportreleaseguard"
    paired_local_enabled = method == "opal_pairedlocalguard"
    fisher_enabled = not config.opal_ablation_disable_sparse_fisher
    support_offset_enabled = (
        paired_local_enabled
        and not config.opal_ablation_disable_support_offset
    )
    if not paired_local_enabled and any((
        config.opal_ablation_disable_sparse_fisher,
        config.opal_ablation_disable_platform_adapter,
        config.opal_ablation_disable_support_offset,
    )):
        raise ValueError(
            "OPAL final-method ablation flags require opal_pairedlocalguard"
        )
    if not 0.0 <= config.opal_shared_gradient_scale <= 1.0:
        raise ValueError(
            "opal_shared_gradient_scale must be between 0 and 1"
        )
    if config.opal_sparse_fisher_topk <= 0:
        raise ValueError("opal_sparse_fisher_topk must be positive")
    if config.opal_sparse_fisher_weight < 0.0:
        raise ValueError("opal_sparse_fisher_weight must be non-negative")
    if not 0.0 <= config.opal_support_fisher_release_fraction <= 1.0:
        raise ValueError(
            "opal_support_fisher_release_fraction must be between 0 and 1"
        )
    if (
        support_release_enabled
        and config.opal_sparse_fisher_weight != 1.0
    ):
        raise ValueError(
            "opal_supportreleaseguard requires opal_sparse_fisher_weight=1.0"
        )
    if (
        config.opal_side_width != 0
        or config.opal_side_bottleneck != 0
        or config.opal_support_posterior
    ):
        raise ValueError(
            f"{method} disables side towers and support posterior"
        )
    entity_vocab_size = int(metadata.manifest["entity_vocab_size"])
    num_domains = int(metadata.manifest["num_domains"])
    product_memory = ProductStateMemory(entity_vocab_size, num_domains)
    fisher_memory = SparseFisherMemory()
    support_offset_memory = SupportOffsetMemory()
    weights = _opal_component_weights(method, config)
    stages: list[dict] = []
    source_snapshot: dict[str, torch.Tensor] | None = None
    target_logits_before_revisit: np.ndarray | None = None
    target_return_audit: dict[str, float | bool] = {
        "target_logits_exact": False,
        "target_logits_max_abs_difference": math.inf,
    }
    attribution: dict | None = None
    coordinate_multiplier: np.ndarray | None = None
    support_release_summary: dict | None = None
    paired_local_audit: dict[str, object] | None = None
    target_training = train_target
    if paired_local_enabled:
        support_indices = np.asarray(support_target.indices, dtype=np.int64)
        target_indices = np.asarray(train_target.indices, dtype=np.int64)
        target_background_indices = _paired_target_background_indices(
            target_indices, support_indices
        )
        if len(target_background_indices) + len(support_indices) != len(
            target_indices
        ):
            raise ValueError(
                "PairedLocalGuard support removal produced inconsistent rows"
            )
        target_training = _view(
            train_target.base, target_background_indices.astype(np.int64)
        )
        paired_local_audit = {
            "target_train_rows": int(len(train_target)),
            "target_background_rows": int(len(target_training)),
            "support_rows": int(len(support_target)),
            "support_removed_from_shared_training": True,
            "support_offset_l2": float(config.opal_support_offset_l2),
            "support_offset_clip": float(config.opal_support_offset_clip),
            "support_offset_min_positives": int(
                config.opal_support_offset_min_positives
            ),
            "sparse_fisher_disabled": bool(
                config.opal_ablation_disable_sparse_fisher
            ),
            "platform_adapter_disabled": bool(
                config.opal_ablation_disable_platform_adapter
            ),
            "support_offset_disabled": bool(
                config.opal_ablation_disable_support_offset
            ),
        }
    sequence = (
        ("source", train_source, val_source, source_domain),
        ("target", target_training, val_target, target_domain),
        ("source_revisit", train_source, val_source, source_domain),
    )
    for stage_index, (
        name, current, validation, current_domain
    ) in enumerate(sequence):
        if stage_index == 1 and support_release_enabled:
            coordinate_multiplier, support_release_summary = (
                _build_support_release_multiplier(
                    model,
                    support_target,
                    base,
                    fisher_memory,
                    config.opal_support_fisher_release_fraction,
                )
            )
        trainable_parameters = _configure_sparsefisher_stage(
            model,
            stage_index,
            current_domain,
            disable_platform_adapter=(
                config.opal_ablation_disable_platform_adapter
            ),
        )
        optimizer_groups, optimizer_audit = _sparsefisher_optimizer_groups(
            model,
            base.learning_rate,
            base.weight_decay,
            stage_index,
        )
        parameter_before = _opal_parameter_snapshot(model)
        statistics = ProductStageStatistics.from_dataset(
            current,
            entity_vocab_size,
            num_domains,
            config.source_prior_strength,
        )
        opal_regularizer = OPALBatchRegularizer(
            product_memory,
            statistics,
            next(model.parameters()).device,
            logit_weight=weights["logit"],
            representation_weight=weights["representation"],
            alignment_weight=weights["alignment"],
            heterogeneity_weight=weights["heterogeneity"],
            orthogonal_weight=weights["orthogonal"],
            temperature=config.opal_temperature,
        )
        fisher_regularizer = (
            SparseFisherRegularizer(
                model,
                fisher_memory,
                next(model.parameters()).device,
                config.opal_sparse_fisher_weight,
                coordinate_multiplier=coordinate_multiplier,
            )
            if stage_index == 1 and fisher_enabled
            else None
        )
        validation_data: Dataset | None = (
            validation if len(validation) else None
        )
        history = fit_model(
            model,
            current,
            validation_data,
            base,
            batch_regularizer=_combine_batch_regularizers(
                opal_regularizer, fisher_regularizer
            ),
            gradient_transform=(
                _sparsefisher_gradient_transform(
                    current_domain,
                    entity_vocab_size,
                    config.opal_shared_gradient_scale,
                    stage_index == 1,
                )
                if stage_index > 0 else None
            ),
            optimizer_parameter_groups=optimizer_groups,
            epoch_evaluation_data=test_target,
            record_epoch_metrics=config.record_epochs,
        )
        parameter_updates = _opal_parameter_update_diagnostics(
            model, parameter_before
        )
        shared_updates = _sparsefisher_group_update_diagnostics(
            model, parameter_before
        )
        product_memory.update(model, statistics)
        if stage_index == 0:
            source_snapshot = _opal_parameter_snapshot(model)
            if fisher_enabled:
                fisher_memory = _build_sparse_fisher_memory(
                    model,
                    train_source,
                    base,
                    config.opal_sparse_fisher_topk,
                )
        if stage_index == 1 and support_offset_enabled:
            if paired_local_audit is None:
                raise RuntimeError("Missing PairedLocalGuard audit state")
            source_logits_before_offset = _evaluation_logits(
                model, test_source, base
            )
            target_logits_before_offset = _evaluation_logits(
                model, test_target, base
            )
            support_offset_memory, support_offset_summary = (
                _build_support_offset_memory(
                    model,
                    support_target,
                    base,
                    entity_vocab_size,
                    target_domain,
                    config.opal_support_offset_l2,
                    config.opal_support_offset_clip,
                    config.opal_support_offset_min_positives,
                )
            )
            _apply_support_offset_memory(model, support_offset_memory)
            source_logits_after_offset = _evaluation_logits(
                model, test_source, base
            )
            target_logits_after_offset = _evaluation_logits(
                model, test_target, base
            )
            source_difference = (
                float(np.max(np.abs(
                    source_logits_before_offset - source_logits_after_offset
                )))
                if len(source_logits_before_offset) else 0.0
            )
            target_difference = (
                float(np.max(np.abs(
                    target_logits_before_offset - target_logits_after_offset
                )))
                if len(target_logits_before_offset) else 0.0
            )
            paired_local_audit.update({
                **support_offset_summary,
                "source_logits_exact_after_offset": bool(np.array_equal(
                    source_logits_before_offset, source_logits_after_offset
                )),
                "source_logits_max_abs_difference_after_offset": (
                    source_difference
                ),
                "target_logits_exact_after_offset": bool(np.array_equal(
                    target_logits_before_offset, target_logits_after_offset
                )),
                "target_logits_max_abs_difference_after_offset": (
                    target_difference
                ),
                "target_metrics_before_support_offset": {
                    **binary_metrics(
                        np.asarray(
                            test_target.base.labels[test_target.indices],
                            dtype=np.float32,
                        ),
                        1.0 / (1.0 + np.exp(
                            -np.clip(
                                target_logits_before_offset.astype(np.float64),
                                -60.0,
                                60.0,
                            )
                        )),
                    ),
                    "item_metrics": _item_metrics(
                        np.asarray(
                            test_target.base.labels[test_target.indices],
                            dtype=np.float32,
                        ),
                        1.0 / (1.0 + np.exp(
                            -np.clip(
                                target_logits_before_offset.astype(np.float64),
                                -60.0,
                                60.0,
                            )
                        )),
                        _entity_values(test_target),
                        config.source_prior_strength,
                    ),
                },
            })
        source_metrics = _evaluate(
            model, test_source, base, config.source_prior_strength
        )
        target_metrics = _evaluate(
            model, test_target, base, config.source_prior_strength
        )
        if stage_index == 1:
            target_logits_before_revisit = _evaluation_logits(
                model, test_target, base
            )
            if (
                method == "opal_sparsefisherguard"
                and config.opal_sparse_fisher_weight == 0.0
            ):
                if source_snapshot is None:
                    raise RuntimeError("Missing source snapshot for attribution")
                attribution = _sparsefisher_parameter_group_attribution(
                    model,
                    source_snapshot,
                    test_source,
                    test_target,
                    base,
                    config.source_prior_strength,
                )
        elif stage_index == 2:
            if target_logits_before_revisit is None:
                raise RuntimeError("Missing pre-revisit target logits")
            target_logits_after_revisit = _evaluation_logits(
                model, test_target, base
            )
            max_difference = float(np.max(np.abs(
                target_logits_before_revisit - target_logits_after_revisit
            ))) if len(target_logits_before_revisit) else 0.0
            target_return_audit = {
                "target_logits_exact": bool(np.array_equal(
                    target_logits_before_revisit,
                    target_logits_after_revisit,
                )),
                "target_logits_max_abs_difference": max_difference,
            }
        stages.append({
            "stage": name,
            "history": history,
            "source_overlap": source_metrics,
            "target_overlap": target_metrics,
            "memory_state_count": (
                product_memory.state_count
                + fisher_memory.state_count
                + support_offset_memory.state_count
            ),
            "memory_tensor_bytes": (
                product_memory.tensor_bytes
                + fisher_memory.tensor_bytes
                + support_offset_memory.tensor_bytes
            ),
            "memory_contains_raw_events": False,
            "opal_component_weights": weights,
            "trainable_parameters": trainable_parameters,
            "sparsefisherguard": {
                "topk": config.opal_sparse_fisher_topk,
                "weight": config.opal_sparse_fisher_weight,
                "fisher_batches": config.fisher_batches,
                "selected_coordinates": fisher_memory.state_count,
            },
            "supportreleaseguard": (
                support_release_summary if support_release_enabled else None
            ),
            "pairedlocalguard": (
                paired_local_audit if paired_local_enabled else None
            ),
            "parameter_routing": {
                "policy": (
                    "initial_source_adapter_off"
                    if stage_index == 0
                    else (
                        "target_full_shared_plus_current_private"
                        if stage_index == 1
                        else "source_private_only"
                    )
                ),
                "current_domain": int(current_domain),
                "effective_shared_gradient_scale": (
                    1.0 if stage_index == 0 else (
                        config.opal_shared_gradient_scale
                        if stage_index == 1 else 0.0
                    )
                ),
                "optimizer_groups": optimizer_audit,
                "groups": parameter_updates,
                "shared_subgroups": shared_updates,
            },
        })
    product_summary = product_memory.save(output_dir)
    fisher_summary = fisher_memory.save(output_dir)
    support_offset_summary = (
        support_offset_memory.save(output_dir)
        if paired_local_enabled else None
    )
    memory_summary = {
        "state_count": (
            product_memory.state_count
            + fisher_memory.state_count
            + support_offset_memory.state_count
        ),
        "tensor_bytes": (
            product_memory.tensor_bytes
            + fisher_memory.tensor_bytes
            + support_offset_memory.tensor_bytes
        ),
        "contains_raw_events": False,
        "product_state_tensor_bytes": product_memory.tensor_bytes,
        "sparse_fisher_tensor_bytes": fisher_memory.tensor_bytes,
        "support_offset_tensor_bytes": support_offset_memory.tensor_bytes,
        "product_state": product_summary,
        "sparse_fisher": fisher_summary,
        "support_offset": support_offset_summary,
        "stored_fields": (
            product_summary["stored_fields"]
            + (["sparse_fisher_memory"] if fisher_enabled else [])
            + (["support_offset_memory"] if support_offset_enabled else [])
        ),
    }
    (output_dir / "opal_memory_summary.json").write_text(
        json.dumps(memory_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if attribution is not None:
        (output_dir / "parameter_group_attribution.json").write_text(
            json.dumps(attribution, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    if support_release_enabled:
        if support_release_summary is None:
            raise RuntimeError("Missing support release audit summary")
        (output_dir / "support_release_summary.json").write_text(
            json.dumps(
                support_release_summary,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
    diagnostics = _continual_diagnostics(stages)
    diagnostics.update(target_return_audit)
    return {
        "target": stages[1]["target_overlap"],
        "source_after_target": stages[1]["source_overlap"],
        "continual": diagnostics,
        "memory": memory_summary,
        "opal_component_weights": weights,
        "sparsefisherguard": {
            "topk": config.opal_sparse_fisher_topk,
            "weight": config.opal_sparse_fisher_weight,
            "fisher_batches": config.fisher_batches,
            "shared_gradient_scale": config.opal_shared_gradient_scale,
            "side_tower_enabled": False,
            "support_posterior_enabled": False,
            "attribution_emitted": attribution is not None,
        },
        "supportreleaseguard": (
            support_release_summary if support_release_enabled else None
        ),
        "pairedlocalguard": (
            paired_local_audit if paired_local_enabled else None
        ),
        "final_method_ablation": {
            "sparse_fisher_disabled": bool(
                config.opal_ablation_disable_sparse_fisher
            ),
            "platform_adapter_disabled": bool(
                config.opal_ablation_disable_platform_adapter
            ),
            "support_offset_disabled": bool(
                config.opal_ablation_disable_support_offset
            ),
        },
        "parameter_group_attribution": attribution,
        "model_parameters": int(sum(
            parameter.numel() for parameter in model.parameters()
        )),
    }, stages


def _run_functionguard(
    model: nn.Module,
    train_source: _IndexedCachedDataset,
    train_target: _IndexedCachedDataset,
    val_source: _IndexedCachedDataset,
    val_target: _IndexedCachedDataset,
    test_source: _IndexedCachedDataset,
    test_target: _IndexedCachedDataset,
    source_domain: int,
    target_domain: int,
    base: ExperimentConfig,
    config: OverlapBaselineConfig,
    metadata: CacheMetadata,
    output_dir: Path,
) -> tuple[dict, list[dict]]:
    if not 0.0 <= config.opal_shared_lr_multiplier <= 1.0:
        raise ValueError(
            "opal_shared_lr_multiplier must be between 0 and 1"
        )
    if config.opal_function_anchor_weight < 0.0:
        raise ValueError("opal_function_anchor_weight must be non-negative")
    if (
        config.opal_side_width != 0
        or config.opal_side_bottleneck != 0
        or config.opal_support_posterior
    ):
        raise ValueError(
            "opal_functionguard disables side towers and support posterior"
        )
    entity_vocab_size = int(metadata.manifest["entity_vocab_size"])
    num_domains = int(metadata.manifest["num_domains"])
    product_memory = ProductStateMemory(entity_vocab_size, num_domains)
    anchor_memory = ProductFunctionAnchorMemory()
    weights = _opal_component_weights("opal_functionguard", config)
    stages: list[dict] = []
    sequence = (
        ("source", train_source, val_source, source_domain),
        ("target", train_target, val_target, target_domain),
        ("source_revisit", train_source, val_source, source_domain),
    )
    for stage_index, (
        name, current, validation, current_domain
    ) in enumerate(sequence):
        trainable_parameters = _configure_functionguard_stage(
            model,
            stage_index,
            current_domain,
            config.opal_shared_lr_multiplier,
        )
        optimizer_groups, optimizer_audit = (
            _functionguard_optimizer_groups(
                model,
                base.learning_rate,
                base.weight_decay,
                stage_index,
                config.opal_shared_lr_multiplier,
            )
        )
        parameter_before = _opal_parameter_snapshot(model)
        statistics = ProductStageStatistics.from_dataset(
            current,
            entity_vocab_size,
            num_domains,
            config.source_prior_strength,
        )
        opal_regularizer = OPALBatchRegularizer(
            product_memory,
            statistics,
            next(model.parameters()).device,
            logit_weight=weights["logit"],
            representation_weight=weights["representation"],
            alignment_weight=weights["alignment"],
            heterogeneity_weight=weights["heterogeneity"],
            orthogonal_weight=weights["orthogonal"],
            temperature=config.opal_temperature,
        )
        function_regularizer = (
            OPALFunctionAnchorRegularizer(
                anchor_memory,
                next(model.parameters()).device,
                config.opal_function_anchor_weight,
            )
            if stage_index == 1
            else None
        )
        validation_data: Dataset | None = (
            validation if len(validation) else None
        )
        history = fit_model(
            model,
            current,
            validation_data,
            base,
            batch_regularizer=_combine_batch_regularizers(
                opal_regularizer, function_regularizer
            ),
            gradient_transform=(
                _functionguard_gradient_transform(
                    current_domain, entity_vocab_size
                )
                if stage_index > 0 else None
            ),
            optimizer_parameter_groups=optimizer_groups,
            epoch_evaluation_data=test_target,
            record_epoch_metrics=config.record_epochs,
        )
        parameter_updates = _opal_parameter_update_diagnostics(
            model, parameter_before
        )
        product_memory.update(model, statistics)
        if stage_index == 0:
            anchor_memory = _build_function_anchor_memory(
                model, train_source, base, entity_vocab_size
            )
        stages.append({
            "stage": name,
            "history": history,
            "source_overlap": _evaluate(
                model, test_source, base, config.source_prior_strength
            ),
            "target_overlap": _evaluate(
                model, test_target, base, config.source_prior_strength
            ),
            "memory_state_count": (
                product_memory.state_count + anchor_memory.state_count
            ),
            "memory_tensor_bytes": (
                product_memory.tensor_bytes + anchor_memory.tensor_bytes
            ),
            "memory_contains_raw_events": False,
            "opal_component_weights": weights,
            "trainable_parameters": trainable_parameters,
            "functionguard": {
                "shared_lr_multiplier": (
                    config.opal_shared_lr_multiplier
                ),
                "function_anchor_weight": (
                    config.opal_function_anchor_weight
                ),
                "function_anchor_states": anchor_memory.state_count,
            },
            "parameter_routing": {
                "policy": (
                    "initial_source_adapter_off"
                    if stage_index == 0
                    else (
                        "target_private_plus_shared_tail"
                        if stage_index == 1
                        else "source_private_only"
                    )
                ),
                "current_domain": int(current_domain),
                "effective_shared_lr_multiplier": (
                    1.0 if stage_index == 0 else (
                        config.opal_shared_lr_multiplier
                        if stage_index == 1 else 0.0
                    )
                ),
                "optimizer_groups": optimizer_audit,
                "groups": parameter_updates,
            },
        })
    product_summary = product_memory.save(output_dir)
    anchor_summary = anchor_memory.save(output_dir)
    memory_summary = {
        "state_count": (
            product_memory.state_count + anchor_memory.state_count
        ),
        "tensor_bytes": (
            product_memory.tensor_bytes + anchor_memory.tensor_bytes
        ),
        "contains_raw_events": False,
        "product_state_tensor_bytes": product_memory.tensor_bytes,
        "function_anchor_tensor_bytes": anchor_memory.tensor_bytes,
        "product_state": product_summary,
        "function_anchor": anchor_summary,
        "stored_fields": (
            product_summary["stored_fields"]
            + ["function_anchor_memory"]
        ),
    }
    (output_dir / "opal_memory_summary.json").write_text(
        json.dumps(memory_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    diagnostics = _continual_diagnostics(stages)
    return {
        "target": stages[1]["target_overlap"],
        "source_after_target": stages[1]["source_overlap"],
        "continual": diagnostics,
        "memory": memory_summary,
        "opal_component_weights": weights,
        "functionguard": {
            "shared_lr_multiplier": config.opal_shared_lr_multiplier,
            "function_anchor_weight": config.opal_function_anchor_weight,
            "tail_prefixes": list(_sideguard_bridge_prefixes(model)),
            "side_tower_enabled": False,
            "support_posterior_enabled": False,
        },
        "model_parameters": int(sum(
            parameter.numel() for parameter in model.parameters()
        )),
    }, stages


def _run_sideguard(
    model: nn.Module,
    train_source: _IndexedCachedDataset,
    train_target: _IndexedCachedDataset,
    val_source: _IndexedCachedDataset,
    val_target: _IndexedCachedDataset,
    test_source: _IndexedCachedDataset,
    test_target: _IndexedCachedDataset,
    source_domain: int,
    target_domain: int,
    base: ExperimentConfig,
    config: OverlapBaselineConfig,
    metadata: CacheMetadata,
    output_dir: Path,
) -> tuple[dict, list[dict]]:
    if not 0.0 <= config.opal_shared_lr_multiplier <= 1.0:
        raise ValueError("opal_shared_lr_multiplier must be between 0 and 1")
    if config.opal_side_width <= 0 or config.opal_side_bottleneck <= 0:
        raise ValueError("opal_sideguard requires positive side tower dimensions")
    entity_vocab_size = int(metadata.manifest["entity_vocab_size"])
    num_domains = int(metadata.manifest["num_domains"])
    memory = ProductStateMemory(entity_vocab_size, num_domains)
    weights = _opal_component_weights("opal_sideguard", config)
    stages: list[dict] = []
    sequence = (
        ("source", train_source, val_source, source_domain),
        ("target", train_target, val_target, target_domain),
        ("source_revisit", train_source, val_source, source_domain),
    )
    for stage_index, (name, current, validation, current_domain) in enumerate(sequence):
        trainable_parameters = _configure_sideguard_stage(
            model,
            stage_index,
            current_domain,
            config.opal_shared_lr_multiplier,
        )
        optimizer_groups, optimizer_audit = _sideguard_optimizer_groups(
            model,
            base.learning_rate,
            base.weight_decay,
            stage_index,
            config.opal_shared_lr_multiplier,
        )
        parameter_before = _opal_parameter_snapshot(model)
        statistics = ProductStageStatistics.from_dataset(
            current,
            entity_vocab_size,
            num_domains,
            config.source_prior_strength,
        )
        support_summary: dict[str, float | int | bool] = {
            **model.support_posterior_summary(),
            "matched_target_states": 0,
            "prior_strength": float(config.opal_support_prior),
            "bias_clip": float(config.opal_support_bias_clip),
            "max_abs_bias": 0.0,
        }
        if stage_index == 1 and config.opal_support_posterior:
            support_summary = _set_sideguard_support_posterior(
                model,
                memory,
                statistics,
                source_domain,
                target_domain,
                config.opal_support_prior,
                config.opal_support_bias_clip,
            )
        regularizer = OPALBatchRegularizer(
            memory,
            statistics,
            next(model.parameters()).device,
            logit_weight=weights["logit"],
            representation_weight=weights["representation"],
            alignment_weight=weights["alignment"],
            heterogeneity_weight=weights["heterogeneity"],
            orthogonal_weight=weights["orthogonal"],
            temperature=config.opal_temperature,
        )
        validation_data: Dataset | None = validation if len(validation) else None
        history = fit_model(
            model,
            current,
            validation_data,
            base,
            batch_regularizer=regularizer,
            gradient_transform=(
                _sideguard_gradient_transform(current_domain, entity_vocab_size)
                if stage_index > 0 else None
            ),
            optimizer_parameter_groups=optimizer_groups,
            epoch_evaluation_data=test_target,
            record_epoch_metrics=config.record_epochs,
        )
        parameter_updates = _opal_parameter_update_diagnostics(model, parameter_before)
        memory.update(model, statistics)
        support_tensor_bytes = int(model.support_posterior_summary()["tensor_bytes"])
        stages.append({
            "stage": name,
            "history": history,
            "source_overlap": _evaluate(
                model, test_source, base, config.source_prior_strength
            ),
            "target_overlap": _evaluate(
                model, test_target, base, config.source_prior_strength
            ),
            "memory_state_count": memory.state_count,
            "memory_tensor_bytes": memory.tensor_bytes + support_tensor_bytes,
            "memory_contains_raw_events": False,
            "opal_component_weights": weights,
            "trainable_parameters": trainable_parameters,
            "sideguard": {
                "side_width": config.opal_side_width,
                "side_bottleneck": config.opal_side_bottleneck,
                "support_posterior": config.opal_support_posterior,
                "shared_lr_multiplier": config.opal_shared_lr_multiplier,
            },
            "support_posterior": support_summary,
            "parameter_routing": {
                "policy": (
                    "initial_source_side_and_adapter_off"
                    if stage_index == 0
                    else (
                        "target_private_plus_true_lr_bridge"
                        if stage_index == 1 and config.opal_shared_lr_multiplier > 0.0
                        else "current_platform_private_only"
                    )
                ),
                "current_domain": int(current_domain),
                "effective_shared_lr_multiplier": (
                    1.0 if stage_index == 0 else (
                        config.opal_shared_lr_multiplier if stage_index == 1 else 0.0
                    )
                ),
                "optimizer_groups": optimizer_audit,
                "groups": parameter_updates,
            },
        })
    memory_summary = memory.save(output_dir)
    product_state_tensor_bytes = int(memory_summary["tensor_bytes"])
    support_summary = model.support_posterior_summary()
    if bool(support_summary["enabled"]):
        np.save(
            output_dir / "support_posterior_bias_fp16.npy",
            model.support_posterior_bias.detach().cpu().numpy(),
        )
        memory_summary["stored_fields"].append("support_posterior_bias_fp16")
    memory_summary["product_state_tensor_bytes"] = product_state_tensor_bytes
    memory_summary["support_posterior"] = support_summary
    memory_summary["tensor_bytes"] = (
        product_state_tensor_bytes + int(support_summary["tensor_bytes"])
    )
    (output_dir / "product_state_memory.json").write_text(
        json.dumps(memory_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    diagnostics = _continual_diagnostics(stages)
    return {
        "target": stages[1]["target_overlap"],
        "source_after_target": stages[1]["source_overlap"],
        "continual": diagnostics,
        "memory": memory_summary,
        "opal_component_weights": weights,
        "sideguard": {
            "side_width": config.opal_side_width,
            "side_bottleneck": config.opal_side_bottleneck,
            "support_posterior": config.opal_support_posterior,
            "support_prior": config.opal_support_prior,
            "support_bias_clip": config.opal_support_bias_clip,
            "shared_lr_multiplier": config.opal_shared_lr_multiplier,
        },
        "model_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
    }, stages


def _run_opal(
    method: str,
    model: nn.Module,
    train_source: _IndexedCachedDataset,
    train_target: _IndexedCachedDataset,
    support_target: _IndexedCachedDataset,
    val_source: _IndexedCachedDataset,
    val_target: _IndexedCachedDataset,
    test_source: _IndexedCachedDataset,
    test_target: _IndexedCachedDataset,
    source_domain: int,
    target_domain: int,
    base: ExperimentConfig,
    config: OverlapBaselineConfig,
    metadata: CacheMetadata,
    output_dir: Path,
) -> tuple[dict, list[dict]]:
    if method in {
        "opal_sparsefisherguard",
        "opal_supportreleaseguard",
        "opal_pairedlocalguard",
    }:
        return _run_sparsefisherguard(
            method,
            model,
            train_source,
            train_target,
            support_target,
            val_source,
            val_target,
            test_source,
            test_target,
            source_domain,
            target_domain,
            base,
            config,
            metadata,
            output_dir,
        )
    if method == "opal_functionguard":
        return _run_functionguard(
            model,
            train_source,
            train_target,
            val_source,
            val_target,
            test_source,
            test_target,
            source_domain,
            target_domain,
            base,
            config,
            metadata,
            output_dir,
        )
    if method == "opal_sideguard":
        return _run_sideguard(
            model,
            train_source,
            train_target,
            val_source,
            val_target,
            test_source,
            test_target,
            source_domain,
            target_domain,
            base,
            config,
            metadata,
            output_dir,
        )
    if not 0.0 <= config.opal_shared_gradient_scale <= 1.0:
        raise ValueError("opal_shared_gradient_scale must be between 0 and 1")
    entity_vocab_size = int(metadata.manifest["entity_vocab_size"])
    num_domains = int(metadata.manifest["num_domains"])
    memory = ProductStateMemory(entity_vocab_size, num_domains)
    weights = _opal_component_weights(method, config)
    stages: list[dict] = []
    sequence = (
        ("source", train_source, val_source),
        ("target", train_target, val_target),
        ("source_revisit", train_source, val_source),
    )
    for stage_index, (name, current, validation) in enumerate(sequence):
        trainable_parameters = _configure_opal_stage(
            model, stage_index, config.opal_isolate_adaptation
        )
        parameter_before = _opal_parameter_snapshot(model)
        statistics = ProductStageStatistics.from_dataset(
            current,
            entity_vocab_size,
            num_domains,
            config.source_prior_strength,
        )
        regularizer = OPALBatchRegularizer(
            memory,
            statistics,
            next(model.parameters()).device,
            logit_weight=weights["logit"],
            representation_weight=weights["representation"],
            alignment_weight=weights["alignment"],
            heterogeneity_weight=weights["heterogeneity"],
            orthogonal_weight=weights["orthogonal"],
            temperature=config.opal_temperature,
        )
        validation_data: Dataset | None = validation if len(validation) else None
        history = fit_model(
            model,
            current,
            validation_data,
            base,
            batch_regularizer=regularizer,
            gradient_transform=(
                _opal_gradient_transform(model, config.opal_shared_gradient_scale)
                if stage_index > 0
                and not config.opal_isolate_adaptation
                and config.opal_shared_gradient_scale < 1.0
                else None
            ),
            epoch_evaluation_data=test_target,
            record_epoch_metrics=config.record_epochs,
        )
        parameter_updates = _opal_parameter_update_diagnostics(model, parameter_before)
        memory.update(model, statistics)
        stages.append({
            "stage": name,
            "history": history,
            "source_overlap": _evaluate(
                model, test_source, base, config.source_prior_strength
            ),
            "target_overlap": _evaluate(
                model, test_target, base, config.source_prior_strength
            ),
            "memory_state_count": memory.state_count,
            "memory_tensor_bytes": memory.tensor_bytes,
            "memory_contains_raw_events": False,
            "opal_component_weights": weights,
            "trainable_parameters": trainable_parameters,
            "isolated_adaptation": config.opal_isolate_adaptation,
            "shared_gradient_scale": config.opal_shared_gradient_scale,
            "parameter_routing": {
                "policy": (
                    "initial_source_adapter_off"
                    if stage_index == 0
                    else (
                        "isolated_domain_private"
                        if config.opal_isolate_adaptation
                        else "scaled_shared"
                    )
                ),
                "effective_shared_gradient_scale": (
                    1.0 if stage_index == 0 else (
                        0.0 if config.opal_isolate_adaptation
                        else config.opal_shared_gradient_scale
                    )
                ),
                "groups": parameter_updates,
            },
        })
    memory_summary = memory.save(output_dir)
    diagnostics = _continual_diagnostics(stages)
    return {
        "target": stages[1]["target_overlap"],
        "source_after_target": stages[1]["source_overlap"],
        "continual": diagnostics,
        "memory": memory_summary,
        "opal_component_weights": weights,
        "isolated_adaptation": config.opal_isolate_adaptation,
        "shared_gradient_scale": config.opal_shared_gradient_scale,
        "model_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
    }, stages


def run(config: OverlapBaselineConfig) -> dict:
    method = config.method.lower().replace("-", "_")
    if method not in METHODS:
        raise ValueError(f"Unknown overlap baseline {config.method}")
    config.method = method
    protocol_dir = Path(config.protocol_dir)
    protocol = json.loads(
        (protocol_dir / "manifest.json").read_text(encoding="utf-8")
    )
    metadata = CacheMetadata.load(config.cache_dir)
    source_domain = int(protocol["source_domain"])
    target_domain = int(protocol["target_domain"])
    base = config.experiment_config(target_domain)
    if config.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    set_seed(config.seed, use_cuda=config.device.startswith("cuda"))
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train = CachedSplitDataset(metadata, "train")
    val = CachedSplitDataset(metadata, "val")
    test = CachedSplitDataset(metadata, "test")
    train_source = _view(train, _load_indices(protocol_dir, "train_source"))
    train_target = _view(train, _load_indices(protocol_dir, "train_target"))
    if method in {
        "opal_supportreleaseguard",
        "opal_pairedlocalguard",
        "opal_backbone_pairedlocal",
        "backbone_sequential",
        "opal_backbone",
    }:
        support_indices = _load_indices(protocol_dir, "support_target")
        _validate_support_indices(train_target.indices, support_indices)
    else:
        support_indices = np.empty(0, dtype=np.int64)
    support_target = _view(train, support_indices)
    val_source = _view(val, _load_indices(protocol_dir, "val_source"))
    val_target = _view(val, _load_indices(protocol_dir, "val_target"))
    evaluation_split = str(protocol.get("evaluation_split", "test"))
    if evaluation_split not in {"val", "test"}:
        raise ValueError(
            "protocol evaluation_split must be either 'val' or 'test'"
        )
    evaluation_base = val if evaluation_split == "val" else test
    test_source = _view(
        evaluation_base, _load_indices(protocol_dir, "test_source")
    )
    test_target = _view(
        evaluation_base, _load_indices(protocol_dir, "test_target")
    )
    if not len(test_target):
        raise ValueError("Overlap protocol produced an empty target evaluation")
    use_validation = protocol.get("cohort_mode") != "test_only"
    val_source_for_fit: Dataset | None = (
        val_source if use_validation and len(val_source) else None
    )
    val_target_for_fit: Dataset | None = (
        val_target if use_validation and len(val_target) else None
    )
    started = time.time()
    details: list[dict] = []

    if method == "source_product_cvr":
        val_labels, val_probabilities = _source_product_predictions(
            train,
            train_source.indices,
            val_target,
            int(metadata.manifest["entity_vocab_size"]),
            config.source_prior_strength,
        )
        test_labels, test_probabilities = _source_product_predictions(
            train,
            train_source.indices,
            test_target,
            int(metadata.manifest["entity_vocab_size"]),
            config.source_prior_strength,
        )
        result = {
            "target": {
                **binary_metrics(test_labels, test_probabilities),
                "item_metrics": _item_metrics(
                    test_labels,
                    test_probabilities,
                    _entity_values(test_target),
                    config.source_prior_strength,
                ),
            },
            "validation_target": binary_metrics(val_labels, val_probabilities),
        }
    else:
        model_name = (
            f"portable_opal_{config.opal_backbone}"
            if method == "opal_backbone"
            else config.opal_backbone
            if method == "backbone_sequential"
            else
            (
                "hamur"
                if config.opal_backbone == "hamur"
                else "deepfm"
            )
            if method == "opal_backbone_pairedlocal"
            else "opal" if method in OPAL_METHODS else method
            if method in {"ple", "star", "hamur", "sdsp", "shared_residual"}
            else "deepfm"
        )
        model = _new_model(model_name, base, metadata)
        if method == "backbone_sequential":
            result, details = _run_backbone_sequential(
                model,
                train_source,
                train_target,
                support_target,
                val_source,
                val_target,
                test_source,
                test_target,
                source_domain,
                target_domain,
                base,
                config,
            )
        elif method == "opal_backbone":
            result, details = _run_portable_opal(
                model,
                train_source,
                train_target,
                support_target,
                val_source,
                val_target,
                test_source,
                test_target,
                source_domain,
                target_domain,
                base,
                config,
                metadata,
                output_dir,
            )
        elif method == "opal_backbone_pairedlocal":
            result, details = _run_backbone_pairedlocal(
                model,
                train_source,
                train_target,
                support_target,
                val_target,
                test_source,
                test_target,
                target_domain,
                base,
                config,
                metadata,
                output_dir,
            )
        elif method in OPAL_METHODS:
            result, details = _run_opal(
                method,
                model,
                train_source,
                train_target,
                support_target,
                val_source,
                val_target,
                test_source,
                test_target,
                source_domain,
                target_domain,
                base,
                config,
                metadata,
                output_dir,
            )
        elif method in CONTINUAL_METHODS:
            result, details = _run_continual(
                method,
                model,
                train,
                train_source,
                train_target,
                val_source,
                val_target,
                test_source,
                test_target,
                base,
                config.source_prior_strength,
                config.record_epochs,
            )
        else:
            if method == "target_only":
                history = fit_model(
                    model,
                    train_target,
                    val_target_for_fit,
                    base,
                    epoch_evaluation_data=test_target,
                    record_epoch_metrics=config.record_epochs,
                )
                details.append({"phase": "target_training", "history": history})
            elif method == "pretrain_finetune":
                history = fit_model(
                    model,
                    train_source,
                    val_source_for_fit,
                    base,
                    epoch_evaluation_data=test_target,
                    record_epoch_metrics=config.record_epochs,
                )
                details.append({"phase": "source_pretrain", "history": history})
                history = fit_model(
                    model,
                    train_target,
                    val_target_for_fit,
                    base,
                    epochs=config.finetune_epochs,
                    epoch_evaluation_data=test_target,
                    record_epoch_metrics=config.record_epochs,
                )
                details.append({"phase": "target_finetune", "history": history})
            else:
                training_pool: Dataset = ConcatDataset((train_source, train_target))
                domain_selection: Dataset | None = None
                if method == "sdsp":
                    domain_selection = (
                        training_pool
                        if not use_validation
                        else ConcatDataset((val_source, val_target))
                    )
                history = fit_model(
                    model,
                    training_pool,
                    val_target_for_fit,
                    base,
                    domain_selection_data=domain_selection,
                    epoch_evaluation_data=test_target,
                    record_epoch_metrics=config.record_epochs,
                )
                details.append({"phase": "joint_training", "history": history})
            result = {
                "target": _evaluate(
                    model, test_target, base, config.source_prior_strength
                ),
                "source": _evaluate(
                    model, test_source, base, config.source_prior_strength
                ),
                "validation_target": _evaluate(
                    model, val_target, base, config.source_prior_strength
                ),
            }
        if not config.skip_checkpoint:
            _save_checkpoint(model, output_dir)

    summary = {
        "dataset": metadata.manifest["dataset"],
        "task": "exact-overlap post-click CVR transfer",
        "method": method,
        "source_domain": metadata.manifest["domain_names"][source_domain],
        "target_domain": metadata.manifest["domain_names"][target_domain],
        "shots": int(protocol["shots"]),
        "protocol": protocol,
        "primary_metrics": result["target"],
        "result": result,
        "runtime_seconds": time.time() - started,
        "config": asdict(config),
        "selection_policy": (
            f"fixed_final_epoch_{config.epochs}_without_validation_or_test_selection"
            if not use_validation
            else f"validation_{config.checkpoint_metric}_early_stopping"
        ),
        "sdsp_selection_metric_source": (
            "training_pool" if method == "sdsp" and not use_validation else None
        ),
    }
    (output_dir / "training_details.json").write_text(
        json.dumps(details, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run one exact-overlap cross-platform CVR baseline"
    )
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--protocol-dir", required=True)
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
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument(
        "--checkpoint-metric",
        choices=("nll", "auc", "pr_auc"),
        default="nll",
    )
    parser.add_argument("--skip-checkpoint", action="store_true")
    parser.add_argument("--replay-size", type=int, default=50000)
    parser.add_argument("--ewc-lambda", type=float, default=0.1)
    parser.add_argument("--ewc-gamma", type=float, default=1.0)
    parser.add_argument("--fisher-batches", type=int, default=50)
    parser.add_argument("--sdsp-proto-count", type=int, default=10)
    parser.add_argument("--sdsp-proto-gamma", type=float, default=1e-4)
    parser.add_argument("--sdsp-proto-momentum", type=float, default=0.9)
    parser.add_argument("--sdsp-warmup-epochs", type=int, default=1)
    parser.add_argument("--sdsp-search-interval", type=int, default=1)
    parser.add_argument("--sdsp-epsilon", type=float, default=1.0)
    parser.add_argument("--sdsp-min-epsilon", type=float, default=0.1)
    parser.add_argument("--sdsp-epsilon-decay", type=float, default=0.9)
    parser.add_argument("--multidomain-use-fm-residual", action="store_true")
    parser.add_argument("--source-prior-strength", type=float, default=20.0)
    parser.add_argument("--record-epochs", default="3,4,5")
    parser.add_argument("--opal-logit-weight", type=float, default=0.1)
    parser.add_argument("--opal-representation-weight", type=float, default=0.05)
    parser.add_argument("--opal-alignment-weight", type=float, default=0.01)
    parser.add_argument("--opal-heterogeneity-weight", type=float, default=0.01)
    parser.add_argument("--opal-orthogonal-weight", type=float, default=0.001)
    parser.add_argument("--opal-temperature", type=float, default=2.0)
    parser.add_argument("--opal-isolate-adaptation", action="store_true")
    parser.add_argument("--opal-shared-gradient-scale", type=float, default=1.0)
    parser.add_argument("--opal-side-width", type=int, default=0)
    parser.add_argument("--opal-side-bottleneck", type=int, default=0)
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
        "--opal-support-training-mode",
        choices=("local_offset", "protected_update"),
        default="local_offset",
    )
    parser.add_argument(
        "--opal-backbone",
        choices=(
            "deepfm", "shared_residual", "ple", "star", "hamur",
            "global", "target_only",
        ),
        default="hamur",
    )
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
    args = vars(parse_args())
    args["hidden_dims"] = tuple(
        int(value) for value in args["hidden_dims"].split(",") if value.strip()
    )
    args["record_epochs"] = tuple(
        int(value) for value in args["record_epochs"].split(",") if value.strip()
    )
    run(OverlapBaselineConfig(**args))


if __name__ == "__main__":
    main()
