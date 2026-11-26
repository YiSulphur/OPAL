from __future__ import annotations

import copy
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import ConcatDataset, Dataset, TensorDataset
from torch.utils.data._utils.collate import default_collate

from .public_data import CacheMetadata, CachedSplitDataset
from .public_models import ModelConfig, build_model


METHODS = (
    "target_only",
    "global",
    "separate_domain",
    "pretrain_finetune",
    "ple",
    "star",
    "hamur",
    "sdsp",
    "naive_sequential",
    "ewc",
    "experience_replay",
)


@dataclass
class ExperimentConfig:
    cache_dir: str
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
    opal_side_width: int = 0
    opal_side_bottleneck: int = 0
    opal_support_posterior: bool = False
    target_domain: int | None = None
    patience: int = 2
    checkpoint_metric: str = "nll"
    replay_size: int = 50_000
    ewc_lambda: float = 0.1
    ewc_gamma: float = 1.0
    fisher_batches: int = 100
    num_workers: int = 0
    max_train_samples_per_domain: int = 0
    sdsp_proto_count: int = 10
    sdsp_proto_gamma: float = 1e-4
    sdsp_proto_momentum: float = 0.9
    sdsp_warmup_epochs: int = 1
    sdsp_search_interval: int = 1
    sdsp_epsilon: float = 1.0
    sdsp_min_epsilon: float = 0.1
    sdsp_epsilon_decay: float = 0.9
    balance_train_domains: bool = False
    balanced_rows_per_domain: int = 0
    checkpoint_scope: str = "pooled"
    balance_sdsp_validation: bool = False
    multidomain_use_fm_residual: bool = False


def set_seed(seed: int, use_cuda: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    # torch.manual_seed also initializes CUDA in PyTorch 2.0. Seed the CPU
    # generator directly so CPU smoke tests remain independent of GPU drivers.
    torch.random.default_generator.manual_seed(seed)
    if use_cuda:
        torch.cuda.manual_seed_all(seed)


def _loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool,
    config: ExperimentConfig,
    seed_offset: int = 0,
) -> Iterable[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Yield vectorized batches without creating one Python object per example."""
    size = len(dataset)
    rng = np.random.default_rng(config.seed + seed_offset)
    if shuffle and size > 5_000_000:
        starts = np.arange(0, size, batch_size, dtype=np.int64)
        rng.shuffle(starts)
        for start in starts:
            indices = np.arange(start, min(start + batch_size, size), dtype=np.int64)
            rng.shuffle(indices)
            yield _get_batch(dataset, indices)
        return
    order = np.arange(size, dtype=np.int64)
    if shuffle:
        rng.shuffle(order)
    for start in range(0, size, batch_size):
        yield _get_batch(dataset, order[start:start + batch_size])


def _get_batch(
    dataset: Dataset,
    indices: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    indices = np.asarray(indices, dtype=np.int64)
    if isinstance(dataset, _IndexedCachedDataset):
        actual = dataset.indices[indices]
        base = dataset.base
        return (
            torch.from_numpy(base.batch_features(actual)),
            torch.from_numpy(np.asarray(base.labels[actual], dtype=np.float32)),
            torch.from_numpy(np.asarray(base.domains[actual], dtype=np.int64)),
        )
    if isinstance(dataset, CachedSplitDataset):
        actual = indices if dataset.indices is None else dataset.indices[indices]
        return (
            torch.from_numpy(dataset.batch_features(actual)),
            torch.from_numpy(np.asarray(dataset.labels[actual], dtype=np.float32)),
            torch.from_numpy(np.asarray(dataset.domains[actual], dtype=np.int64)),
        )
    if isinstance(dataset, TensorDataset):
        tensor_indices = torch.from_numpy(indices)
        return tuple(tensor.index_select(0, tensor_indices) for tensor in dataset.tensors)  # type: ignore[return-value]
    if isinstance(dataset, ConcatDataset):
        cumulative = np.asarray(dataset.cumulative_sizes, dtype=np.int64)
        source_ids = np.searchsorted(cumulative, indices, side="right")
        batches = []
        for source_id in np.unique(source_ids):
            mask = source_ids == source_id
            offset = 0 if source_id == 0 else cumulative[source_id - 1]
            batches.append(_get_batch(dataset.datasets[int(source_id)], indices[mask] - offset))
        return tuple(torch.cat([batch[field] for batch in batches], dim=0) for field in range(3))  # type: ignore[return-value]
    return default_collate([dataset[int(index)] for index in indices])


def _domain_indices(
    dataset: CachedSplitDataset,
    domain: int | Iterable[int] | None,
    max_per_domain: int = 0,
    seed: int = 2026,
) -> np.ndarray:
    domains = np.asarray(dataset.domains)
    if domain is None:
        selected_domains = sorted(np.unique(domains).tolist())
    elif isinstance(domain, int):
        selected_domains = [domain]
    else:
        selected_domains = list(domain)
    rng = np.random.default_rng(seed)
    groups = []
    for value in selected_domains:
        indices = np.flatnonzero(domains == value).astype(np.int64)
        if max_per_domain and len(indices) > max_per_domain:
            indices = np.sort(rng.choice(indices, size=max_per_domain, replace=False))
        groups.append(indices)
    return np.concatenate(groups) if groups else np.empty(0, dtype=np.int64)


def binary_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float | int | None]:
    labels = np.asarray(labels, dtype=np.float64)
    probabilities = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-7, 1 - 1e-7)
    if not len(labels):
        return {
            "samples": 0, "positives": 0, "positive_rate": None,
            "auc": None, "nll": None, "pr_auc": None,
            "brier": None, "ece_15": None,
        }
    unique = np.unique(labels)
    valid = len(unique) == 2
    nll = -np.mean(labels * np.log(probabilities) + (1 - labels) * np.log(1 - probabilities))
    brier = np.mean(np.square(labels - probabilities))
    bin_ids = np.minimum((probabilities * 15).astype(np.int64), 14)
    ece = 0.0
    for bin_id in range(15):
        mask = bin_ids == bin_id
        if bool(mask.any()):
            ece += float(mask.mean()) * abs(
                float(probabilities[mask].mean()) - float(labels[mask].mean())
            )
    return {
        "samples": int(len(labels)),
        "positives": int(labels.sum()),
        "positive_rate": float(labels.mean()) if len(labels) else None,
        "auc": float(roc_auc_score(labels, probabilities)) if valid else None,
        "nll": float(nll) if len(labels) else None,
        "pr_auc": float(average_precision_score(labels, probabilities)) if valid else None,
        "brier": float(brier),
        "ece_15": float(ece),
    }


def grouped_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    domains: np.ndarray,
    domain_names: list[str],
) -> dict:
    result = {"global": binary_metrics(labels, probabilities), "per_domain": {}}
    for domain, name in enumerate(domain_names):
        mask = domains == domain
        if mask.any():
            result["per_domain"][name] = binary_metrics(labels[mask], probabilities[mask])
    metric_names = ("auc", "nll", "pr_auc")
    result["macro"] = {
        metric: float(np.mean([
            values[metric] for values in result["per_domain"].values() if values[metric] is not None
        ])) if any(values[metric] is not None for values in result["per_domain"].values()) else None
        for metric in metric_names
    }
    return result


@torch.no_grad()
def predict(
    model: nn.Module,
    dataset: Dataset,
    config: ExperimentConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    probabilities, labels, domains = [], [], []
    for features, target, domain in _loader(dataset, config.eval_batch_size, False, config):
        features = features.to(config.device, non_blocking=True)
        domain_device = domain.to(config.device, non_blocking=True)
        logits = model(features, domain_device)
        probabilities.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(target.numpy())
        domains.append(domain.numpy())
    if not labels:
        empty = np.empty(0, dtype=np.float32)
        return empty, empty, empty.astype(np.int16)
    return np.concatenate(labels), np.concatenate(probabilities), np.concatenate(domains)


def fit_model(
    model: nn.Module,
    train_data: Dataset,
    validation_data: Dataset | None,
    config: ExperimentConfig,
    epochs: int | None = None,
    penalty: Callable[[nn.Module], torch.Tensor] | None = None,
    domain_selection_data: Dataset | None = None,
    gradient_transform: Callable[[nn.Module], dict[str, float]] | None = None,
    optimizer_parameter_groups: list[dict] | None = None,
    batch_regularizer: Callable[
        [nn.Module, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        dict[str, torch.Tensor],
    ] | None = None,
    epoch_evaluation_data: Dataset | None = None,
    record_epoch_metrics: Iterable[int] | None = None,
) -> list[dict]:
    epochs = config.epochs if epochs is None else epochs
    optimizer_parameters = (
        optimizer_parameter_groups if optimizer_parameter_groups is not None else model.parameters()
    )
    optimizer = torch.optim.Adam(
        optimizer_parameters, lr=config.learning_rate, weight_decay=config.weight_decay
    )
    loss_fn = nn.BCEWithLogitsLoss()
    history: list[dict] = []
    has_validation = validation_data is not None and len(validation_data) > 0
    best_state = copy.deepcopy(model.state_dict()) if has_validation else None
    if config.checkpoint_metric not in {"nll", "auc", "pr_auc"}:
        raise ValueError(
            "checkpoint_metric must be one of: nll, auc, pr_auc"
        )
    maximize_checkpoint_metric = config.checkpoint_metric in {"auc", "pr_auc"}
    best_checkpoint_value = (
        -math.inf if maximize_checkpoint_metric else math.inf
    )
    bad_epochs = 0
    metric_epochs = set(record_epoch_metrics or ())
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss, total_auxiliary_loss, total_penalty_loss, total_rows = (
            0.0,
            0.0,
            0.0,
            0,
        )
        gradient_totals: dict[str, float] = {}
        gradient_transform_calls = 0
        regularization_totals: dict[str, float] = {}
        for features, labels, domains in _loader(
            train_data, config.batch_size, True, config, seed_offset=epoch
        ):
            features = features.to(config.device, non_blocking=True)
            labels = labels.to(config.device, non_blocking=True)
            domains = domains.to(config.device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(features, domains)
            loss = loss_fn(logits, labels)
            regularization_losses: dict[str, torch.Tensor] = {}
            if batch_regularizer is not None:
                regularization_losses = batch_regularizer(
                    model, features, labels, domains, logits
                )
                for name, value in regularization_losses.items():
                    if value.ndim != 0:
                        raise ValueError(
                            f"Batch regularizer {name} must return a scalar tensor"
                        )
                    loss = loss + value
            auxiliary_loss = logits.new_zeros(())
            if hasattr(model, "auxiliary_loss"):
                auxiliary_loss = model.auxiliary_loss()  # type: ignore[attr-defined]
                loss = loss + config.sdsp_proto_gamma * auxiliary_loss
            penalty_loss = logits.new_zeros(())
            if penalty is not None:
                penalty_loss = penalty(model)
                loss = loss + penalty_loss
            loss.backward()
            if gradient_transform is not None:
                gradient_statistics = gradient_transform(model)
                for name, value in gradient_statistics.items():
                    gradient_totals[name] = gradient_totals.get(name, 0.0) + float(
                        value
                    )
                gradient_transform_calls += 1
            optimizer.step()
            total_loss += float(loss.detach()) * len(labels)
            total_auxiliary_loss += float(auxiliary_loss.detach()) * len(labels)
            total_penalty_loss += float(penalty_loss.detach()) * len(labels)
            for name, value in regularization_losses.items():
                regularization_totals[name] = (
                    regularization_totals.get(name, 0.0)
                    + float(value.detach()) * len(labels)
                )
            total_rows += len(labels)
        if has_validation:
            assert validation_data is not None
            val_labels, val_probabilities, val_domains = predict(
                model, validation_data, config
            )
        else:
            val_labels = np.empty(0, dtype=np.float32)
            val_probabilities = np.empty(0, dtype=np.float32)
            val_domains = np.empty(0, dtype=np.int16)
        validation = binary_metrics(val_labels, val_probabilities)
        history_entry = {
            "epoch": epoch,
            "train_loss": total_loss / max(total_rows, 1),
            "train_prototype_reconstruction_loss": total_auxiliary_loss / max(total_rows, 1),
            "train_penalty_loss": total_penalty_loss / max(total_rows, 1),
            "train_regularization_losses": {
                name: value / max(total_rows, 1)
                for name, value in regularization_totals.items()
            },
            "gradient_transform": {
                name: value / max(gradient_transform_calls, 1)
                for name, value in gradient_totals.items()
            },
            "validation": validation,
        }
        should_stop = False
        if has_validation:
            raw_current = validation[config.checkpoint_metric]
            current = (
                float(raw_current)
                if raw_current is not None
                else (-math.inf if maximize_checkpoint_metric else math.inf)
            )
            improved = (
                current > best_checkpoint_value + 1e-6
                if maximize_checkpoint_metric
                else current < best_checkpoint_value - 1e-6
            )
            history_entry["checkpoint_selection"] = {
                "metric": config.checkpoint_metric,
                "value": None if raw_current is None else float(raw_current),
                "improved": bool(improved),
            }
            if improved:
                best_checkpoint_value = current
                best_state = copy.deepcopy(model.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= config.patience:
                    should_stop = True
        if epoch_evaluation_data is not None and epoch in metric_epochs:
            epoch_labels, epoch_probabilities, _ = predict(
                model, epoch_evaluation_data, config
            )
            history_entry["epoch_evaluation"] = binary_metrics(
                epoch_labels, epoch_probabilities
            )
        if hasattr(model, "observe_validation"):
            selection_data = domain_selection_data or validation_data
            if selection_data is None or len(selection_data) == 0:
                raise ValueError(
                    "SDSP requires validation data or explicit domain-selection data"
                )
            if selection_data is validation_data and has_validation:
                selection_labels = val_labels
                selection_probabilities = val_probabilities
                selection_domains = val_domains
            else:
                selection_labels, selection_probabilities, selection_domains = predict(
                    model, selection_data, config
                )
            per_domain = [
                binary_metrics(
                    selection_labels[selection_domains == domain],
                    selection_probabilities[selection_domains == domain],
                )
                for domain in range(model.config.num_domains)  # type: ignore[attr-defined]
            ]
            history_entry["sdsp_selection"] = model.observe_validation(  # type: ignore[attr-defined]
                [metrics["auc"] for metrics in per_domain],
                [metrics["nll"] for metrics in per_domain],
                epoch,
                config.sdsp_warmup_epochs,
                config.sdsp_search_interval,
            )
            history_entry["sdsp_selection_metric_source"] = (
                "training_pool" if not has_validation else "validation"
            )
        history.append(history_entry)
        if should_stop:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return history


def estimate_fisher(
    model: nn.Module,
    dataset: Dataset,
    config: ExperimentConfig,
) -> dict[str, torch.Tensor]:
    model.eval()
    fisher = {
        name: torch.zeros_like(parameter, device="cpu")
        for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    batches = 0
    loss_fn = nn.BCEWithLogitsLoss(reduction="sum")
    for features, labels, domains in _loader(dataset, config.batch_size, True, config):
        features, labels, domains = (
            features.to(config.device), labels.to(config.device), domains.to(config.device)
        )
        model.zero_grad(set_to_none=True)
        loss_fn(model(features, domains), labels).backward()
        batch_rows = max(len(labels), 1)
        for name, parameter in model.named_parameters():
            if parameter.grad is not None and name in fisher:
                fisher[name].add_(
                    parameter.grad.detach().cpu().square().div(batch_rows)
                )
        batches += 1
        if batches >= config.fisher_batches:
            break
    for value in fisher.values():
        value.div_(max(batches, 1))
    return fisher


def ewc_penalty(
    anchor: dict[str, torch.Tensor],
    fisher: dict[str, torch.Tensor],
    coefficient: float,
) -> Callable[[nn.Module], torch.Tensor]:
    def calculate(model: nn.Module) -> torch.Tensor:
        model_device = next(model.parameters()).device
        total = torch.zeros((), device=model_device)
        for name, parameter in model.named_parameters():
            if name in fisher:
                total = total + (fisher[name] * (
                    parameter - anchor[name]
                ).square()).sum()
        return 0.5 * coefficient * total
    return calculate


def _model_config(config: ExperimentConfig, metadata: CacheMetadata) -> ModelConfig:
    manifest = metadata.manifest
    return ModelConfig(
        num_fields=int(manifest["num_fields"]),
        hash_size=int(manifest["hash_size"]),
        num_domains=int(manifest["num_domains"]),
        embedding_dim=config.embedding_dim,
        hidden_dims=config.hidden_dims,
        dropout=config.dropout,
        num_experts=config.num_experts,
        adapter_rank=config.adapter_rank,
        opal_side_width=config.opal_side_width,
        opal_side_bottleneck=config.opal_side_bottleneck,
        opal_support_posterior=config.opal_support_posterior,
        sdsp_proto_count=config.sdsp_proto_count,
        sdsp_proto_momentum=config.sdsp_proto_momentum,
        sdsp_epsilon=config.sdsp_epsilon,
        sdsp_min_epsilon=config.sdsp_min_epsilon,
        sdsp_epsilon_decay=config.sdsp_epsilon_decay,
        multidomain_use_fm_residual=config.multidomain_use_fm_residual,
        entity_field_index=int(manifest.get("entity_field_index", -1)),
        entity_vocab_size=int(manifest.get("entity_vocab_size", 0)),
    )


def _new_model(name: str, config: ExperimentConfig, metadata: CacheMetadata) -> nn.Module:
    return build_model(name, _model_config(config, metadata)).to(config.device)


def _subset(
    base: CachedSplitDataset,
    domains: int | Iterable[int] | None,
    config: ExperimentConfig,
    limit: bool = False,
) -> CachedSplitDataset:
    indices = _domain_indices(
        base,
        domains,
        config.max_train_samples_per_domain if limit else 0,
        config.seed,
    )
    return _IndexedCachedDataset(base, indices)


def _balanced_domain_dataset(
    base: CachedSplitDataset,
    domains: Iterable[int],
    config: ExperimentConfig,
    seed_offset: int = 0,
) -> ConcatDataset:
    """Use the same number of rows per domain without repeating the tail domain.

    Tenrec's QB-video domain is below one percent of the pooled training rows.
    Capping every domain at the smallest domain preserves every target example
    while preventing source gradients from overwhelming domain-specific paths.
    """
    selected_domains = list(domains)
    counts = np.bincount(
        np.asarray(base.domains, dtype=np.int64),
        minlength=max(selected_domains) + 1 if selected_domains else 0,
    )
    available = {domain: int(counts[domain]) for domain in selected_domains}
    if not available or min(available.values()) == 0:
        raise ValueError(f"Cannot balance empty domains: {available}")
    rows_per_domain = min(available.values())
    if config.balanced_rows_per_domain > 0:
        rows_per_domain = min(rows_per_domain, config.balanced_rows_per_domain)
    groups: list[Dataset] = []
    for domain in selected_domains:
        indices = _domain_indices(
            base,
            domain,
            rows_per_domain,
            config.seed + seed_offset + domain,
        )
        groups.append(_IndexedCachedDataset(base, indices))
    return ConcatDataset(groups)


class _IndexedCachedDataset(Dataset):
    def __init__(self, base: CachedSplitDataset, indices: np.ndarray) -> None:
        self.base = base
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int):
        return self.base[int(self.indices[index])]


def _evaluate_model(
    model: nn.Module,
    test: CachedSplitDataset,
    config: ExperimentConfig,
    domain_names: list[str],
    domains: int | Iterable[int] | None = None,
) -> dict:
    selected = _subset(test, domains, config)
    labels, probabilities, domain_values = predict(model, selected, config)
    return grouped_metrics(labels, probabilities, domain_values, domain_names)


def _save_checkpoint(model: nn.Module, output_dir: Path, name: str = "model_final.pt") -> None:
    torch.save({"state_dict": model.state_dict(), "class": type(model).__name__}, output_dir / name)


def run_independent(config: ExperimentConfig, metadata: CacheMetadata) -> tuple[dict, list[dict]]:
    train = CachedSplitDataset(metadata, "train")
    val = CachedSplitDataset(metadata, "val")
    test = CachedSplitDataset(metadata, "test")
    domain_names = list(metadata.manifest["domain_names"])
    target = config.target_domain
    assert target is not None
    method = config.method
    histories: list[dict] = []

    if method == "separate_domain":
        all_labels, all_probabilities, all_domains = [], [], []
        output_dir = Path(config.output_dir)
        for domain in range(len(domain_names)):
            model = _new_model("deepfm", config, metadata)
            history = fit_model(
                model, _subset(train, domain, config, True), _subset(val, domain, config), config
            )
            histories.append({"domain": domain_names[domain], "history": history})
            labels, probabilities, domains = predict(model, _subset(test, domain, config), config)
            all_labels.append(labels)
            all_probabilities.append(probabilities)
            all_domains.append(domains)
            _save_checkpoint(model, output_dir, f"model_domain_{domain}.pt")
            del model
            if config.device.startswith("cuda"):
                torch.cuda.empty_cache()
        metrics = grouped_metrics(
            np.concatenate(all_labels), np.concatenate(all_probabilities), np.concatenate(all_domains), domain_names
        )
        return metrics, histories

    model_name = method if method in {"ple", "star", "hamur", "sdsp"} else "deepfm"
    model = _new_model(model_name, config, metadata)
    if method == "target_only":
        history = fit_model(
            model,
            _subset(train, target, config, True),
            _subset(val, target, config),
            config,
        )
        histories.append({"phase": "training", "history": history})
    elif method == "pretrain_finetune":
        sources = [domain for domain in range(len(domain_names)) if domain != target]
        pretrain_history = fit_model(
            model, _subset(train, sources, config, True), _subset(val, sources, config), config
        )
        histories.append({"phase": "source_pretrain", "history": pretrain_history})
        finetune_history = fit_model(
            model,
            _subset(train, target, config, True),
            _subset(val, target, config),
            config,
            epochs=config.finetune_epochs,
        )
        histories.append({"phase": "target_finetune", "history": finetune_history})
    else:
        all_domains = list(range(len(domain_names)))
        training_data: Dataset = _subset(train, None, config, True)
        if config.balance_train_domains:
            training_data = _balanced_domain_dataset(train, all_domains, config)
        validation_data: Dataset = _subset(val, None, config)
        if config.checkpoint_scope == "target":
            validation_data = _subset(val, target, config)
        domain_selection_data: Dataset | None = None
        if method == "sdsp":
            domain_selection_data = _subset(val, None, config)
            if config.balance_sdsp_validation:
                domain_selection_data = _balanced_domain_dataset(
                    val, all_domains, config, seed_offset=10_000
                )
        history = fit_model(
            model,
            training_data,
            validation_data,
            config,
            domain_selection_data=domain_selection_data,
        )
        histories.append({"phase": "training", "history": history})
    metrics = _evaluate_model(model, test, config, domain_names)
    _save_checkpoint(model, Path(config.output_dir))
    return metrics, histories


def _make_replay_dataset(
    train: CachedSplitDataset,
    memory_indices: dict[int, np.ndarray],
) -> TensorDataset | None:
    indices = np.concatenate(list(memory_indices.values())) if memory_indices else np.empty(0, dtype=np.int64)
    if not len(indices):
        return None
    features, labels, domains = train.materialize(indices)
    return TensorDataset(
        torch.from_numpy(features.astype(np.int64)),
        torch.from_numpy(labels),
        torch.from_numpy(domains.astype(np.int64)),
    )


def _rebalance_memory(
    all_seen_indices: dict[int, np.ndarray],
    capacity: int,
    seed: int,
) -> dict[int, np.ndarray]:
    if not all_seen_indices or capacity <= 0:
        return {}
    quota = max(1, capacity // len(all_seen_indices))
    balanced: dict[int, np.ndarray] = {}
    for domain, indices in all_seen_indices.items():
        rng = np.random.default_rng(seed + domain)
        size = min(quota, len(indices))
        balanced[domain] = np.sort(rng.choice(indices, size=size, replace=False))
    return balanced


def run_continual(config: ExperimentConfig, metadata: CacheMetadata) -> tuple[dict, list[dict]]:
    train = CachedSplitDataset(metadata, "train")
    val = CachedSplitDataset(metadata, "val")
    test = CachedSplitDataset(metadata, "test")
    domain_names = list(metadata.manifest["domain_names"])
    model = _new_model("deepfm", config, metadata)
    stages: list[dict] = []
    anchor: dict[str, torch.Tensor] = {}
    accumulated_fisher: dict[str, torch.Tensor] = {}
    seen_indices: dict[int, np.ndarray] = {}
    memory_indices: dict[int, np.ndarray] = {}

    for stage, domain in enumerate(range(len(domain_names))):
        current = _subset(train, domain, config, True)
        training_data: Dataset = current
        if config.method == "experience_replay":
            replay = _make_replay_dataset(train, memory_indices)
            if replay is not None:
                training_data = ConcatDataset((current, replay))
        penalty = None
        if config.method == "ewc" and accumulated_fisher:
            device = next(model.parameters()).device
            penalty = ewc_penalty(
                {name: value.to(device) for name, value in anchor.items()},
                {name: value.to(device) for name, value in accumulated_fisher.items()},
                config.ewc_lambda,
            )
        history = fit_model(
            model, training_data, _subset(val, domain, config), config, penalty=penalty
        )
        stage_metrics = _evaluate_model(
            model, test, config, domain_names, domains=list(range(stage + 1))
        )
        stages.append({
            "stage": stage,
            "trained_domain": domain_names[domain],
            "history": history,
            "metrics": stage_metrics,
            "replay_rows": int(sum(map(len, memory_indices.values()))),
        })
        if config.method == "ewc":
            current_fisher = estimate_fisher(model, current, config)
            if accumulated_fisher:
                accumulated_fisher = {
                    name: config.ewc_gamma * accumulated_fisher[name] + current_fisher[name]
                    for name in current_fisher
                }
            else:
                accumulated_fisher = current_fisher
            anchor = {
                name: parameter.detach().cpu().clone() for name, parameter in model.named_parameters()
            }
        if config.method == "experience_replay":
            seen_indices[domain] = _domain_indices(
                train, domain, config.max_train_samples_per_domain, config.seed
            )
            memory_indices = _rebalance_memory(seen_indices, config.replay_size, config.seed)

    final_metrics = _evaluate_model(model, test, config, domain_names)
    forgetting: dict[str, float | None] = {}
    for domain, name in enumerate(domain_names):
        observed = []
        for stage_result in stages[domain:]:
            metric = stage_result["metrics"]["per_domain"].get(name, {}).get("auc")
            if metric is not None:
                observed.append(metric)
        final_auc = final_metrics["per_domain"].get(name, {}).get("auc")
        forgetting[name] = float(max(observed) - final_auc) if observed and final_auc is not None else None
    valid_forgetting = [value for value in forgetting.values() if value is not None]
    final_metrics["forgetting"] = {
        "per_domain_auc": forgetting,
        "mean_auc": float(np.mean(valid_forgetting)) if valid_forgetting else None,
    }
    _save_checkpoint(model, Path(config.output_dir))
    return final_metrics, stages


def run_experiment(config: ExperimentConfig) -> dict:
    normalized = config.method.lower().replace("-", "_")
    aliases = {
        "global_deepfm": "global",
        "separate": "separate_domain",
        "pretrain+fine_tune": "pretrain_finetune",
        "pretrain_fine_tune": "pretrain_finetune",
        "replay": "experience_replay",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in METHODS:
        raise ValueError(f"Unknown method {config.method}; choose from {METHODS}")
    if not config.hidden_dims:
        raise ValueError("hidden_dims must contain at least one layer width")
    if config.sdsp_proto_count < 1:
        raise ValueError("sdsp_proto_count must be positive")
    if not 0.0 <= config.sdsp_proto_momentum < 1.0:
        raise ValueError("sdsp_proto_momentum must be in [0, 1)")
    if not 0.0 <= config.sdsp_min_epsilon <= config.sdsp_epsilon <= 1.0:
        raise ValueError("require 0 <= sdsp_min_epsilon <= sdsp_epsilon <= 1")
    if not 0.0 < config.sdsp_epsilon_decay <= 1.0:
        raise ValueError("sdsp_epsilon_decay must be in (0, 1]")
    if config.balanced_rows_per_domain < 0:
        raise ValueError("balanced_rows_per_domain cannot be negative")
    if config.checkpoint_scope not in {"pooled", "target"}:
        raise ValueError("checkpoint_scope must be pooled or target")
    config.method = normalized
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = CacheMetadata.load(config.cache_dir)
    if metadata.manifest.get("synthetic") and "formal" in output_dir.name.lower():
        raise ValueError("Synthetic fixture cannot be written to an output path labelled formal")
    if config.target_domain is None:
        config.target_domain = int(metadata.manifest.get("target_domain", metadata.manifest["num_domains"] - 1))
    if not 0 <= config.target_domain < int(metadata.manifest["num_domains"]):
        raise ValueError("target_domain is outside the prepared domain range")
    if config.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested ({config.device}) but torch.cuda.is_available() is false")
    set_seed(config.seed, use_cuda=config.device.startswith("cuda"))
    started = time.time()
    if normalized in {"naive_sequential", "ewc", "experience_replay"}:
        metrics, details = run_continual(config, metadata)
        details_name = "stage_metrics.json"
    else:
        metrics, details = run_independent(config, metadata)
        details_name = "training_history.json"
    target_name = metadata.manifest["domain_names"][config.target_domain]
    summary = {
        "dataset": metadata.manifest["dataset"],
        "synthetic": bool(metadata.manifest.get("synthetic", False)),
        "method": normalized,
        "task": metadata.manifest["task"],
        "label_definition": metadata.manifest.get("label_definition"),
        "target_domain": target_name,
        "primary_metrics": metrics["per_domain"].get(target_name),
        "metrics": metrics,
        "runtime_seconds": time.time() - started,
        "config": asdict(config),
    }
    (output_dir / details_name).write_text(
        json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
