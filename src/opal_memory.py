from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


def _dataset_arrays(dataset) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if hasattr(dataset, "base") and hasattr(dataset, "indices"):
        base = dataset.base
        indices = np.asarray(dataset.indices, dtype=np.int64)
    else:
        base = dataset
        indices = (
            np.arange(len(base.labels), dtype=np.int64)
            if base.indices is None
            else np.asarray(base.indices, dtype=np.int64)
        )
    if base.entities is None:
        raise ValueError("OPAL requires exact entity arrays")
    return (
        np.asarray(base.entities[indices], dtype=np.int64),
        np.asarray(base.labels[indices], dtype=np.float32),
        np.asarray(base.domains[indices], dtype=np.int64),
    )


@dataclass(frozen=True)
class ProductStageStatistics:
    keys: np.ndarray
    counts: np.ndarray
    positives: np.ndarray
    rates: np.ndarray
    entity_vocab_size: int
    num_domains: int
    prior_strength: float

    @classmethod
    def from_dataset(
        cls,
        dataset,
        entity_vocab_size: int,
        num_domains: int,
        prior_strength: float = 20.0,
    ) -> "ProductStageStatistics":
        entities, labels, domains = _dataset_arrays(dataset)
        valid = entities > 0
        entities, labels, domains = entities[valid], labels[valid], domains[valid]
        keys = domains * entity_vocab_size + entities
        unique, inverse = np.unique(keys, return_inverse=True)
        counts = np.bincount(inverse).astype(np.int32)
        positives = np.bincount(inverse, weights=labels).astype(np.float32)
        global_rate = float(labels.mean()) if len(labels) else 0.0
        rates = (
            positives + float(prior_strength) * global_rate
        ) / (counts.astype(np.float32) + float(prior_strength))
        return cls(
            keys=unique.astype(np.int64),
            counts=counts,
            positives=positives,
            rates=rates.astype(np.float32),
            entity_vocab_size=int(entity_vocab_size),
            num_domains=int(num_domains),
            prior_strength=float(prior_strength),
        )

    def dense_rates(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        size = self.entity_vocab_size * self.num_domains
        rates = torch.zeros(size, dtype=torch.float32, device=device)
        valid = torch.zeros(size, dtype=torch.bool, device=device)
        if len(self.keys):
            keys = torch.from_numpy(self.keys).to(device)
            rates[keys] = torch.from_numpy(self.rates).to(device)
            valid[keys] = True
        return rates, valid


class ProductStateMemory:
    """Sparse no-event memory containing only aggregate and model product states."""

    def __init__(self, entity_vocab_size: int, num_domains: int) -> None:
        self.entity_vocab_size = int(entity_vocab_size)
        self.num_domains = int(num_domains)
        self.keys = np.empty(0, dtype=np.int64)
        self.counts = np.empty(0, dtype=np.int32)
        self.positives = np.empty(0, dtype=np.float32)
        self.rates = np.empty(0, dtype=np.float32)
        self.product_logits = np.empty(0, dtype=np.float16)
        self.shared = np.empty((0, 0), dtype=np.float16)
        self.residual = np.empty((0, 0), dtype=np.float16)
        self.gates = np.empty(0, dtype=np.float16)
        self.importance = np.empty(0, dtype=np.float16)

    @property
    def state_count(self) -> int:
        return int(len(self.keys))

    @property
    def tensor_bytes(self) -> int:
        arrays = (
            self.keys, self.counts, self.positives, self.rates,
            self.product_logits, self.shared, self.residual,
            self.gates, self.importance,
        )
        return int(sum(array.nbytes for array in arrays))

    @torch.no_grad()
    def update(self, model, statistics: ProductStageStatistics, chunk_size: int = 8192) -> None:
        if not len(statistics.keys):
            return
        device = next(model.parameters()).device
        collected: dict[str, list[np.ndarray]] = {
            "product_logit": [], "shared": [], "residual": [], "gate": []
        }
        model.eval()
        for start in range(0, len(statistics.keys), chunk_size):
            keys = statistics.keys[start:start + chunk_size]
            entity = torch.from_numpy(
                (keys % self.entity_vocab_size).astype(np.int64)
            ).to(device)
            domains = torch.from_numpy(
                (keys // self.entity_vocab_size).astype(np.int64)
            ).to(device)
            state = model.product_state(entity, domains)
            for name in collected:
                collected[name].append(
                    state[name].detach().to(torch.float16).cpu().numpy()
                )
        fresh = {
            "keys": statistics.keys.astype(np.int64, copy=False),
            "counts": statistics.counts.astype(np.int32, copy=False),
            "positives": statistics.positives.astype(np.float32, copy=False),
            "rates": statistics.rates.astype(np.float32, copy=False),
            "product_logits": np.concatenate(collected["product_logit"]),
            "shared": np.concatenate(collected["shared"]),
            "residual": np.concatenate(collected["residual"]),
            "gates": np.concatenate(collected["gate"]),
            "importance": np.sqrt(statistics.counts).astype(np.float16),
        }
        if not self.state_count:
            for name, values in fresh.items():
                setattr(self, name, values)
            return
        all_keys = np.concatenate((self.keys, fresh["keys"]))
        keep_by_key = {int(key): index for index, key in enumerate(all_keys)}
        keep = np.asarray(sorted(keep_by_key.values()), dtype=np.int64)
        for name, values in fresh.items():
            old = getattr(self, name)
            combined = np.concatenate((old, values), axis=0)
            setattr(self, name, combined[keep])

    def dense(self, device: torch.device) -> dict[str, torch.Tensor]:
        size = self.entity_vocab_size * self.num_domains
        embedding_dim = self.shared.shape[1] if self.shared.ndim == 2 else 0
        result = {
            "valid": torch.zeros(size, dtype=torch.bool, device=device),
            "rates": torch.zeros(size, dtype=torch.float32, device=device),
            "product_logits": torch.zeros(size, dtype=torch.float32, device=device),
            "shared": torch.zeros((size, embedding_dim), dtype=torch.float32, device=device),
            "residual": torch.zeros((size, embedding_dim), dtype=torch.float32, device=device),
            "gates": torch.zeros(size, dtype=torch.float32, device=device),
            "importance": torch.zeros(size, dtype=torch.float32, device=device),
        }
        if not self.state_count:
            return result
        keys = torch.from_numpy(self.keys).to(device)
        result["valid"][keys] = True
        for name in (
            "rates", "product_logits", "shared", "residual", "gates", "importance"
        ):
            result[name][keys] = torch.from_numpy(getattr(self, name).astype(np.float32)).to(device)
        return result

    def save(self, output_dir: Path) -> dict:
        output_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_dir / "product_state_memory.npz",
            keys=self.keys,
            counts=self.counts,
            positives=self.positives,
            rates=self.rates,
            product_logits=self.product_logits,
            shared=self.shared,
            residual=self.residual,
            gates=self.gates,
            importance=self.importance,
        )
        summary = {
            "state_count": self.state_count,
            "tensor_bytes": self.tensor_bytes,
            "contains_raw_events": False,
            "entity_vocab_size": self.entity_vocab_size,
            "num_domains": self.num_domains,
            "stored_fields": [
                "domain_entity_key", "count", "positive_count", "beta_smoothed_cvr",
                "product_logit", "shared_embedding_fp16", "domain_residual_fp16",
                "heterogeneity_gate_fp16", "importance_fp16",
            ],
        }
        (output_dir / "product_state_memory.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return summary


class OPALBatchRegularizer:
    def __init__(
        self,
        memory: ProductStateMemory,
        current_statistics: ProductStageStatistics,
        device: torch.device,
        logit_weight: float = 0.0,
        representation_weight: float = 0.0,
        alignment_weight: float = 0.0,
        heterogeneity_weight: float = 0.0,
        orthogonal_weight: float = 0.0,
        temperature: float = 2.0,
    ) -> None:
        self.memory = memory.dense(device)
        self.current_rates, self.current_valid = current_statistics.dense_rates(device)
        self.entity_vocab_size = memory.entity_vocab_size
        self.num_domains = memory.num_domains
        self.logit_weight = float(logit_weight)
        self.representation_weight = float(representation_weight)
        self.alignment_weight = float(alignment_weight)
        self.heterogeneity_weight = float(heterogeneity_weight)
        self.orthogonal_weight = float(orthogonal_weight)
        self.temperature = float(temperature)

    def __call__(self, model, features, labels, domains, logits) -> dict[str, torch.Tensor]:
        del labels, logits
        entities = features[:, model.config.entity_field_index].long().clamp(
            0, self.entity_vocab_size - 1
        )
        domains = domains.long().clamp(0, self.num_domains - 1)
        other_domains = (domains + 1) % self.num_domains
        current_keys = domains * self.entity_vocab_size + entities
        other_keys = other_domains * self.entity_vocab_size + entities
        valid = self.memory["valid"][other_keys] & (entities > 0)
        current_state = model.product_state(entities, domains)
        losses: dict[str, torch.Tensor] = {}

        if self.orthogonal_weight > 0:
            shared = F.normalize(current_state["shared"], dim=-1, eps=1e-6)
            residual = F.normalize(current_state["residual"], dim=-1, eps=1e-6)
            losses["opal_orthogonal"] = self.orthogonal_weight * (
                shared * residual
            ).sum(dim=-1).square().mean()
        if not bool(valid.any()):
            return losses

        other_state = model.product_state(entities, other_domains)
        importance = self.memory["importance"][other_keys][valid]
        importance = importance / importance.mean().clamp_min(1e-6)

        if self.logit_weight > 0:
            predicted = other_state["product_logit"][valid] / self.temperature
            target = self.memory["product_logits"][other_keys][valid] / self.temperature
            pointwise = F.smooth_l1_loss(predicted, target, reduction="none")
            losses["opal_logit_kd"] = (
                self.logit_weight * self.temperature ** 2 * (pointwise * importance).mean()
            )
        if self.representation_weight > 0:
            shared_loss = (
                other_state["shared"][valid] - self.memory["shared"][other_keys][valid]
            ).square().mean(dim=-1)
            residual_loss = (
                other_state["residual"][valid]
                - self.memory["residual"][other_keys][valid]
            ).square().mean(dim=-1)
            losses["opal_representation_kd"] = self.representation_weight * (
                (shared_loss + residual_loss) * importance
            ).mean()

        paired_rates = self.current_valid[current_keys] & valid
        if bool(paired_rates.any()):
            clipped_current = self.current_rates[current_keys].clamp(1e-5, 1 - 1e-5)
            clipped_other = self.memory["rates"][other_keys].clamp(1e-5, 1 - 1e-5)
            rate_gap = torch.abs(torch.logit(clipped_current) - torch.logit(clipped_other))
            heterogeneity = (rate_gap / 4.0).clamp(0.0, 1.0).detach()
            if self.alignment_weight > 0:
                per_row = (
                    current_state["residual"]
                    - self.memory["residual"][other_keys]
                ).square().mean(dim=-1)
                losses["opal_low_heterogeneity_alignment"] = self.alignment_weight * (
                    per_row[paired_rates] * (1.0 - heterogeneity[paired_rates])
                ).mean()
            if self.heterogeneity_weight > 0:
                gate_loss = (
                    current_state["gate"][paired_rates]
                    - heterogeneity[paired_rates]
                ).square().mean()
                predicted_gap = torch.abs(
                    current_state["product_logit"] - other_state["product_logit"]
                )
                gap_loss = F.smooth_l1_loss(
                    predicted_gap[paired_rates], rate_gap[paired_rates]
                )
                losses["opal_heterogeneity"] = self.heterogeneity_weight * (
                    gate_loss + 0.1 * gap_loss
                )
        return losses


class ProductFunctionAnchorMemory:
    """Per-product source function anchors without raw training events."""

    def __init__(
        self,
        entity_ids: np.ndarray | None = None,
        counts: np.ndarray | None = None,
        hidden_mean: np.ndarray | None = None,
        teacher_tail_logit: np.ndarray | None = None,
    ) -> None:
        self.entity_ids = (
            np.asarray(entity_ids, dtype=np.int32)
            if entity_ids is not None
            else np.empty(0, dtype=np.int32)
        )
        self.counts = (
            np.asarray(counts, dtype=np.int32)
            if counts is not None
            else np.empty(0, dtype=np.int32)
        )
        self.hidden_mean = (
            np.asarray(hidden_mean, dtype=np.float16)
            if hidden_mean is not None
            else np.empty((0, 0), dtype=np.float16)
        )
        self.teacher_tail_logit = (
            np.asarray(teacher_tail_logit, dtype=np.float16)
            if teacher_tail_logit is not None
            else np.empty(0, dtype=np.float16)
        )
        self.importance = np.sqrt(self.counts).astype(np.float16)
        lengths = {
            len(self.entity_ids),
            len(self.counts),
            len(self.hidden_mean),
            len(self.teacher_tail_logit),
            len(self.importance),
        }
        if len(lengths) != 1:
            raise ValueError("Function anchor arrays must have equal lengths")

    @property
    def state_count(self) -> int:
        return int(len(self.entity_ids))

    @property
    def hidden_dim(self) -> int:
        return int(self.hidden_mean.shape[1]) if self.hidden_mean.ndim == 2 else 0

    @property
    def tensor_bytes(self) -> int:
        arrays = (
            self.entity_ids,
            self.counts,
            self.hidden_mean,
            self.teacher_tail_logit,
            self.importance,
        )
        return int(sum(array.nbytes for array in arrays))

    def save(self, output_dir: Path) -> dict:
        output_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_dir / "function_anchor_memory.npz",
            entity_id=self.entity_ids,
            count=self.counts,
            hidden_mean=self.hidden_mean,
            teacher_tail_logit=self.teacher_tail_logit,
            importance=self.importance,
        )
        summary = {
            "state_count": self.state_count,
            "hidden_dim": self.hidden_dim,
            "tensor_bytes": self.tensor_bytes,
            "contains_raw_events": False,
            "stored_fields": [
                "entity_id_int32",
                "count_int32",
                "hidden_mean_fp16",
                "teacher_tail_logit_fp16",
                "importance_fp16",
            ],
        }
        (output_dir / "function_anchor_memory.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return summary


class OPALFunctionAnchorRegularizer:
    def __init__(
        self,
        memory: ProductFunctionAnchorMemory,
        device: torch.device,
        weight: float,
    ) -> None:
        self.weight = float(weight)
        self.hidden = torch.from_numpy(
            memory.hidden_mean.astype(np.float32)
        ).to(device)
        self.teacher = torch.from_numpy(
            memory.teacher_tail_logit.astype(np.float32)
        ).to(device)
        self.importance = torch.from_numpy(
            memory.importance.astype(np.float32)
        ).to(device)

    def __call__(
        self, model, features, labels, domains, logits
    ) -> dict[str, torch.Tensor]:
        del features, labels, domains, logits
        if self.weight <= 0 or not self.hidden.numel():
            return {}
        predicted = model.function_anchor_tail_logits(self.hidden)
        pointwise = F.smooth_l1_loss(
            predicted, self.teacher, reduction="none"
        )
        importance = self.importance / self.importance.mean().clamp_min(1e-6)
        return {
            "opal_function_anchor": self.weight
            * (pointwise * importance).mean()
        }


class SparseFisherMemory:
    """Global sparse parameter anchors selected by source empirical Fisher."""

    def __init__(
        self,
        flat_index: np.ndarray | None = None,
        source_value: np.ndarray | None = None,
        normalized_importance: np.ndarray | None = None,
        parameter_mapping: list[dict] | None = None,
        requested_topk: int = 0,
        fisher_batches: int = 0,
    ) -> None:
        self.flat_index = (
            np.asarray(flat_index, dtype=np.int32)
            if flat_index is not None
            else np.empty(0, dtype=np.int32)
        )
        self.source_value = (
            np.asarray(source_value, dtype=np.float32)
            if source_value is not None
            else np.empty(0, dtype=np.float32)
        )
        self.normalized_importance = (
            np.asarray(normalized_importance, dtype=np.float16)
            if normalized_importance is not None
            else np.empty(0, dtype=np.float16)
        )
        self.parameter_mapping = list(parameter_mapping or [])
        self.requested_topk = int(requested_topk)
        self.fisher_batches = int(fisher_batches)
        lengths = {
            len(self.flat_index),
            len(self.source_value),
            len(self.normalized_importance),
        }
        if len(lengths) != 1:
            raise ValueError("Sparse Fisher arrays must have equal lengths")
        if len(self.flat_index) and int(self.flat_index.min()) < 0:
            raise ValueError("Sparse Fisher flat indices must be non-negative")

    @property
    def state_count(self) -> int:
        return int(len(self.flat_index))

    @property
    def tensor_bytes(self) -> int:
        return int(
            self.flat_index.nbytes
            + self.source_value.nbytes
            + self.normalized_importance.nbytes
        )

    def save(self, output_dir: Path) -> dict:
        output_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_dir / "sparse_fisher_memory.npz",
            flat_index=self.flat_index,
            source_value=self.source_value,
            normalized_importance=self.normalized_importance,
        )
        summary = {
            "state_count": self.state_count,
            "requested_topk": self.requested_topk,
            "fisher_batches": self.fisher_batches,
            "tensor_bytes": self.tensor_bytes,
            "contains_raw_events": False,
            "importance_normalization": {
                "pre_fp16_clip_relative_to_mean": [0.01, 100.0],
                "post_clip_renormalized_mean": 1.0,
            },
            "parameter_mapping": [
                {
                    "name": str(entry["name"]),
                    "offset": int(entry["offset"]),
                    "shape": list(entry["shape"]),
                }
                for entry in self.parameter_mapping
            ],
            "stored_fields": [
                "flat_index_int32",
                "source_value_fp32",
                "normalized_importance_fp16",
            ],
        }
        (output_dir / "sparse_fisher_memory.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return summary


class SupportOffsetMemory:
    """Sparse target-domain entity offsets derived from aggregated support."""

    def __init__(
        self,
        routed_key: np.ndarray | None = None,
        logit_offset: np.ndarray | None = None,
    ) -> None:
        self.routed_key = (
            np.asarray(routed_key, dtype=np.int32)
            if routed_key is not None
            else np.empty(0, dtype=np.int32)
        )
        self.logit_offset = (
            np.asarray(logit_offset, dtype=np.float16)
            if logit_offset is not None
            else np.empty(0, dtype=np.float16)
        )
        if len(self.routed_key) != len(self.logit_offset):
            raise ValueError("Support offset arrays must have equal lengths")
        if len(self.routed_key):
            if int(self.routed_key.min()) < 0:
                raise ValueError("Support offset routed keys must be non-negative")
            if len(np.unique(self.routed_key)) != len(self.routed_key):
                raise ValueError("Support offset routed keys must be unique")
            if not np.isfinite(self.logit_offset.astype(np.float32)).all():
                raise ValueError("Support logit offsets must be finite")

    @property
    def state_count(self) -> int:
        return int(len(self.routed_key))

    @property
    def tensor_bytes(self) -> int:
        return int(self.routed_key.nbytes + self.logit_offset.nbytes)

    def save(self, output_dir: Path) -> dict:
        output_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output_dir / "support_offset_memory.npz",
            routed_key=self.routed_key,
            logit_offset=self.logit_offset,
        )
        summary = {
            "state_count": self.state_count,
            "tensor_bytes": self.tensor_bytes,
            "contains_raw_events": False,
            "stored_fields": ["routed_key_int32", "logit_offset_fp16"],
        }
        (output_dir / "support_offset_memory.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return summary


class SparseFisherRegularizer:
    """Quadratic protection applied only to selected shared coordinates."""

    def __init__(
        self,
        model,
        memory: SparseFisherMemory,
        device: torch.device,
        weight: float,
        coordinate_multiplier: np.ndarray | None = None,
    ) -> None:
        self.weight = float(weight)
        if self.weight < 0.0:
            raise ValueError("Sparse Fisher weight must be non-negative")
        named_parameters = dict(model.named_parameters())
        global_indices = memory.flat_index.astype(np.int64, copy=False)
        if coordinate_multiplier is None:
            multiplier = np.ones(memory.state_count, dtype=np.float32)
        else:
            multiplier = np.asarray(coordinate_multiplier, dtype=np.float32)
            if len(multiplier) != memory.state_count:
                raise ValueError(
                    "Sparse Fisher coordinate multiplier length mismatch"
                )
            if not np.isfinite(multiplier).all() or (multiplier < 0).any():
                raise ValueError(
                    "Sparse Fisher coordinate multipliers must be finite and non-negative"
                )
        self.entries: list[
            tuple[torch.nn.Parameter, torch.Tensor, torch.Tensor]
        ] = []
        for mapping in memory.parameter_mapping:
            name = str(mapping["name"])
            if name not in named_parameters:
                raise ValueError(f"Sparse Fisher parameter is missing: {name}")
            offset = int(mapping["offset"])
            stop = offset + int(mapping["numel"])
            selected = np.flatnonzero(
                (global_indices >= offset) & (global_indices < stop)
            )
            if not len(selected):
                continue
            local_indices = global_indices[selected] - offset
            anchors = np.stack((
                memory.source_value[selected],
                memory.normalized_importance[selected].astype(np.float32)
                * multiplier[selected],
            ))
            self.entries.append((
                named_parameters[name],
                torch.from_numpy(local_indices).to(
                    device=device, dtype=torch.long
                ),
                torch.from_numpy(anchors).to(
                    device=device, dtype=torch.float32
                ),
            ))

    def __call__(
        self, model, features, labels, domains, logits
    ) -> dict[str, torch.Tensor]:
        del model, features, labels, domains
        if self.weight <= 0.0 or not self.entries:
            return {}
        total = logits.new_zeros(())
        for parameter, indices, anchors in self.entries:
            delta = parameter.reshape(-1)[indices] - anchors[0]
            total = total + (anchors[1] * delta.square()).sum()
        return {"opal_sparse_fisher": 0.5 * self.weight * total}
