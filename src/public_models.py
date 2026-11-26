from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    num_fields: int
    hash_size: int
    num_domains: int
    embedding_dim: int = 16
    hidden_dims: tuple[int, ...] = (256, 128, 64)
    dropout: float = 0.1
    num_experts: int = 4
    adapter_rank: int = 8
    opal_side_width: int = 0
    opal_side_bottleneck: int = 0
    opal_support_posterior: bool = False
    sdsp_proto_count: int = 10
    sdsp_proto_momentum: float = 0.9
    sdsp_epsilon: float = 1.0
    sdsp_min_epsilon: float = 0.1
    sdsp_epsilon_decay: float = 0.9
    multidomain_use_fm_residual: bool = False
    entity_field_index: int = -1
    entity_vocab_size: int = 0


class FeatureEmbedding(nn.Module):
    def __init__(
        self,
        num_fields: int,
        hash_size: int,
        embedding_dim: int,
        entity_field_index: int = -1,
        entity_vocab_size: int = 0,
    ) -> None:
        super().__init__()
        self.num_fields = num_fields
        self.hash_size = hash_size
        self.entity_field_index = int(entity_field_index)
        self.entity_vocab_size = int(entity_vocab_size)
        self.embedding = nn.Embedding(num_fields * hash_size, embedding_dim)
        self.linear = nn.Embedding(num_fields * hash_size, 1)
        self.entity_embedding = (
            nn.Embedding(entity_vocab_size, embedding_dim)
            if entity_vocab_size > 0 and 0 <= entity_field_index < num_fields
            else None
        )
        self.entity_linear = (
            nn.Embedding(entity_vocab_size, 1)
            if self.entity_embedding is not None
            else None
        )
        self.bias = nn.Parameter(torch.zeros(1))
        self.register_buffer(
            "offsets", torch.arange(num_fields, dtype=torch.long) * hash_size, persistent=False
        )
        nn.init.xavier_uniform_(self.embedding.weight)
        nn.init.zeros_(self.linear.weight)
        if self.entity_embedding is not None and self.entity_linear is not None:
            nn.init.xavier_uniform_(self.entity_embedding.weight)
            nn.init.zeros_(self.entity_linear.weight)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        columns: list[torch.Tensor] = []
        linear_columns: list[torch.Tensor] = []
        for field in range(self.num_fields):
            if field == self.entity_field_index and self.entity_embedding is not None:
                entity_ids = features[:, field].long().clamp(
                    0, self.entity_vocab_size - 1
                )
                columns.append(self.entity_embedding(entity_ids))
                assert self.entity_linear is not None
                linear_columns.append(self.entity_linear(entity_ids).squeeze(-1))
            else:
                indices = (
                    features[:, field].long().remainder(self.hash_size)
                    + self.offsets[field]
                )
                columns.append(self.embedding(indices))
                linear_columns.append(self.linear(indices).squeeze(-1))
        embeddings = torch.stack(columns, dim=1)
        linear = torch.stack(linear_columns, dim=1).sum(dim=1) + self.bias
        summed = embeddings.sum(dim=1)
        fm = 0.5 * (summed.square() - embeddings.square().sum(dim=1)).sum(dim=1)
        return embeddings, linear, fm


def build_feature_embedding(config: ModelConfig) -> FeatureEmbedding:
    return FeatureEmbedding(
        config.num_fields,
        config.hash_size,
        config.embedding_dim,
        config.entity_field_index,
        config.entity_vocab_size,
    )


def make_mlp(
    input_dim: int,
    hidden_dims: Sequence[int],
    output_dim: int = 1,
    dropout: float = 0.1,
) -> nn.Sequential:
    layers: list[nn.Module] = []
    current = input_dim
    for hidden in hidden_dims:
        layers.extend((nn.Linear(current, hidden), nn.ReLU(), nn.Dropout(dropout)))
        current = hidden
    layers.append(nn.Linear(current, output_dim))
    return nn.Sequential(*layers)


class DeepFM(nn.Module):
    """Shared DeepFM backbone used by global, target, separate and continual baselines."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.features = build_feature_embedding(config)
        self.deep = make_mlp(
            config.num_fields * config.embedding_dim,
            config.hidden_dims,
            output_dim=1,
            dropout=config.dropout,
        )
        self.output_hidden_dim = int(config.hidden_dims[-1])

    def forward_with_hidden(
        self, features: torch.Tensor, domains: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embeddings, linear, fm = self.features(features)
        hidden = embeddings.flatten(1)
        layers = list(self.deep.children())
        for layer in layers[:-1]:
            hidden = layer(hidden)
        deep = layers[-1](hidden).squeeze(-1)
        return linear + fm + deep, hidden

    def entity_representation(self, features: torch.Tensor) -> torch.Tensor:
        if self.features.entity_embedding is None:
            raise ValueError("DeepFM exact entity embedding is unavailable")
        entity = features[:, self.config.entity_field_index].long().clamp(
            0, self.config.entity_vocab_size - 1
        )
        return self.features.entity_embedding(entity)

    def forward(self, features: torch.Tensor, domains: torch.Tensor | None = None) -> torch.Tensor:
        logits, _ = self.forward_with_hidden(features, domains)
        return logits


class SharedProductResidualDeepFM(nn.Module):
    """Exact shared product embedding plus a scalar product-platform residual."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.entity_vocab_size <= 0 or config.entity_field_index < 0:
            raise ValueError("SharedProductResidualDeepFM requires exact entity IDs")
        self.config = config
        self.backbone = DeepFM(config)
        self.product_domain_bias = nn.Embedding(
            config.num_domains * config.entity_vocab_size, 1
        )
        nn.init.zeros_(self.product_domain_bias.weight)
        self.output_hidden_dim = self.backbone.output_hidden_dim

    def forward_with_hidden(
        self, features: torch.Tensor, domains: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        base, hidden = self.backbone.forward_with_hidden(features, domains)
        entity = features[:, self.config.entity_field_index].long().clamp(
            0, self.config.entity_vocab_size - 1
        )
        routed = (
            domains.long().clamp(0, self.config.num_domains - 1)
            * self.config.entity_vocab_size
            + entity
        )
        return base + self.product_domain_bias(routed).squeeze(-1), hidden

    def entity_representation(self, features: torch.Tensor) -> torch.Tensor:
        return self.backbone.entity_representation(features)

    def forward(self, features: torch.Tensor, domains: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_hidden(features, domains)
        return logits


class OPALCVR(nn.Module):
    """Exact shared product state with gated platform-specific vector residuals."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        if config.entity_vocab_size <= 0 or config.entity_field_index < 0:
            raise ValueError("OPALCVR requires exact entity IDs")
        self.config = config
        self.features = build_feature_embedding(config)
        state_count = config.num_domains * config.entity_vocab_size
        self.product_domain_residual = nn.Embedding(state_count, config.embedding_dim)
        self.product_domain_linear = nn.Embedding(state_count, 1)
        self.heterogeneity_gate = nn.Embedding(state_count, 1)
        self.deep = make_mlp(
            config.num_fields * config.embedding_dim,
            config.hidden_dims,
            output_dim=1,
            dropout=config.dropout,
        )
        adapter_input = config.num_fields * config.embedding_dim
        self.domain_adapter_down = nn.ModuleList([
            nn.Linear(adapter_input, config.adapter_rank)
            for _ in range(config.num_domains)
        ])
        self.domain_adapter_up = nn.ModuleList([
            nn.Linear(config.adapter_rank, adapter_input, bias=False)
            for _ in range(config.num_domains)
        ])
        self.domain_side_tower = nn.ModuleList()
        if config.opal_side_width > 0:
            if config.opal_side_bottleneck <= 0:
                raise ValueError("opal_side_bottleneck must be positive when side tower is enabled")
            self.domain_side_tower = nn.ModuleList([
                nn.Sequential(
                    nn.LayerNorm(adapter_input, elementwise_affine=False),
                    nn.Linear(adapter_input, config.opal_side_width),
                    nn.ReLU(),
                    nn.Dropout(config.dropout),
                    nn.Linear(config.opal_side_width, config.opal_side_bottleneck),
                    nn.ReLU(),
                    nn.Dropout(config.dropout),
                    nn.Linear(config.opal_side_bottleneck, 1),
                )
                for _ in range(config.num_domains)
            ])
        self.register_buffer(
            "support_posterior_bias",
            torch.zeros(
                state_count if config.opal_support_posterior else 0,
                dtype=torch.float16,
            ),
        )
        nn.init.zeros_(self.product_domain_residual.weight)
        nn.init.zeros_(self.product_domain_linear.weight)
        nn.init.zeros_(self.heterogeneity_gate.weight)
        for layer in self.domain_adapter_up:
            nn.init.zeros_(layer.weight)
        for tower in self.domain_side_tower:
            output = tower[-1]
            assert isinstance(output, nn.Linear)
            nn.init.zeros_(output.weight)
            nn.init.zeros_(output.bias)

    @torch.no_grad()
    def set_support_posterior_bias(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
    ) -> None:
        if not self.support_posterior_bias.numel():
            if keys.numel():
                raise ValueError("Support posterior buffer is disabled")
            return
        self.support_posterior_bias.zero_()
        if keys.numel():
            self.support_posterior_bias[keys.to(
                device=self.support_posterior_bias.device,
                dtype=torch.long,
            )] = values.to(
                device=self.support_posterior_bias.device,
                dtype=self.support_posterior_bias.dtype,
            )

    def support_posterior_summary(self) -> dict[str, int | bool]:
        return {
            "enabled": bool(self.support_posterior_bias.numel()),
            "nonzero_states": int(torch.count_nonzero(self.support_posterior_bias)),
            "tensor_bytes": int(
                self.support_posterior_bias.numel()
                * self.support_posterior_bias.element_size()
            ),
        }

    def _route(
        self, entity_ids: torch.Tensor, domains: torch.Tensor
    ) -> torch.Tensor:
        return (
            domains.long().clamp(0, self.config.num_domains - 1)
            * self.config.entity_vocab_size
            + entity_ids.long().clamp(0, self.config.entity_vocab_size - 1)
        )

    def product_state(
        self, entity_ids: torch.Tensor, domains: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        entity_ids = entity_ids.long().clamp(0, self.config.entity_vocab_size - 1)
        routed = self._route(entity_ids, domains)
        assert self.features.entity_embedding is not None
        assert self.features.entity_linear is not None
        shared = self.features.entity_embedding(entity_ids)
        residual = self.product_domain_residual(routed)
        gate = torch.sigmoid(self.heterogeneity_gate(routed)).squeeze(-1)
        shared_linear = self.features.entity_linear(entity_ids).squeeze(-1)
        residual_linear = self.product_domain_linear(routed).squeeze(-1)
        return {
            "shared": shared,
            "residual": residual,
            "gate": gate,
            "product_logit": shared_linear + gate * residual_linear,
        }

    def function_anchor_hidden(
        self, features: torch.Tensor, domains: torch.Tensor
    ) -> torch.Tensor:
        """Return the deterministic pre-tail representation used by FunctionGuard."""
        embeddings, _, _ = self.features(features)
        entity_ids = features[:, self.config.entity_field_index]
        state = self.product_state(entity_ids, domains)
        delta = embeddings.new_zeros(embeddings.shape)
        delta[:, self.config.entity_field_index, :] = (
            state["gate"].unsqueeze(-1) * state["residual"]
        )
        embeddings = embeddings + delta
        flat = embeddings.flatten(1)
        adapter_deltas = torch.stack(
            [
                up(torch.relu(down(flat)))
                for down, up in zip(
                    self.domain_adapter_down, self.domain_adapter_up
                )
            ],
            dim=1,
        )
        routed_delta = adapter_deltas.gather(
            1,
            domains.long()
            .clamp(0, self.config.num_domains - 1)[:, None, None]
            .expand(-1, 1, flat.shape[1]),
        ).squeeze(1)
        hidden = flat + routed_delta
        for layer in list(self.deep.children())[:6]:
            hidden = layer(hidden)
        return hidden

    def function_anchor_tail_logits(
        self, hidden: torch.Tensor
    ) -> torch.Tensor:
        """Evaluate the protected shared tail without stochastic dropout."""
        output = hidden
        for layer in list(self.deep.children())[6:]:
            if isinstance(layer, nn.Dropout):
                continue
            output = layer(output)
        return output.squeeze(-1)

    def forward(self, features: torch.Tensor, domains: torch.Tensor) -> torch.Tensor:
        embeddings, linear, _ = self.features(features)
        entity_ids = features[:, self.config.entity_field_index]
        state = self.product_state(entity_ids, domains)
        delta = embeddings.new_zeros(embeddings.shape)
        delta[:, self.config.entity_field_index, :] = (
            state["gate"].unsqueeze(-1) * state["residual"]
        )
        embeddings = embeddings + delta
        linear = linear + (
            state["product_logit"]
            - self.features.entity_linear(
                entity_ids.long().clamp(0, self.config.entity_vocab_size - 1)
            ).squeeze(-1)
        )
        summed = embeddings.sum(dim=1)
        fm = 0.5 * (
            summed.square() - embeddings.square().sum(dim=1)
        ).sum(dim=1)
        flat = embeddings.flatten(1)
        adapter_deltas = torch.stack([
            up(torch.relu(down(flat)))
            for down, up in zip(self.domain_adapter_down, self.domain_adapter_up)
        ], dim=1)
        routed_delta = adapter_deltas.gather(
            1,
            domains.long().clamp(0, self.config.num_domains - 1)[:, None, None].expand(
                -1, 1, flat.shape[1]
            ),
        ).squeeze(1)
        deep = self.deep(flat + routed_delta).squeeze(-1)
        side = flat.new_zeros(flat.shape[0])
        if self.domain_side_tower:
            side_logits = torch.stack([
                tower(flat).squeeze(-1) for tower in self.domain_side_tower
            ], dim=1)
            side = side_logits.gather(
                1, domains.long().clamp(0, self.config.num_domains - 1)[:, None]
            ).squeeze(1)
        support = flat.new_zeros(flat.shape[0])
        if self.support_posterior_bias.numel():
            routed = self._route(entity_ids, domains)
            support = self.support_posterior_bias[routed].to(dtype=flat.dtype)
        return linear + fm + deep + side + support


class MMoE(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.features = build_feature_embedding(config)
        input_dim = config.num_fields * config.embedding_dim
        expert_hidden = config.hidden_dims[0]
        tail = config.hidden_dims[1:]
        self.experts = nn.ModuleList(
            [make_mlp(input_dim, (expert_hidden,), expert_hidden, config.dropout) for _ in range(config.num_experts)]
        )
        self.gates = nn.ModuleList(
            [nn.Linear(input_dim, config.num_experts) for _ in range(config.num_domains)]
        )
        self.towers = nn.ModuleList(
            [make_mlp(expert_hidden, tail, 1, config.dropout) for _ in range(config.num_domains)]
        )

    def forward(self, features: torch.Tensor, domains: torch.Tensor) -> torch.Tensor:
        embeddings, linear, fm = self.features(features)
        flat = embeddings.flatten(1)
        experts = torch.stack([expert(flat) for expert in self.experts], dim=1)
        all_logits = []
        for gate, tower in zip(self.gates, self.towers):
            weights = torch.softmax(gate(flat), dim=-1).unsqueeze(-1)
            mixed = (experts * weights).sum(dim=1)
            all_logits.append(tower(mixed).squeeze(-1) + linear + fm)
        logits = torch.stack(all_logits, dim=1)
        return logits.gather(1, domains.long().clamp(0, self.config.num_domains - 1)[:, None]).squeeze(1)


class PLE(nn.Module):
    """One-level PLE/CGC adapted from Scenario-Wise Rec to return CVR logits.

    Each domain owns a specific expert and gate, while shared experts are
    available to every domain. Scenario-Wise Rec returns probabilities; this
    implementation returns logits so all baselines use the same stable BCE loss.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.features = build_feature_embedding(config)
        input_dim = config.num_fields * config.embedding_dim
        expert_width = config.hidden_dims[0]
        tower_dims = config.hidden_dims[1:]
        self.num_specific = max(1, config.num_experts // 2)
        self.num_shared = max(1, config.num_experts // 2)
        self.specific_experts = nn.ModuleList(
            make_mlp(input_dim, (expert_width,), expert_width, config.dropout)
            for _ in range(config.num_domains * self.num_specific)
        )
        self.shared_experts = nn.ModuleList(
            make_mlp(input_dim, (expert_width,), expert_width, config.dropout)
            for _ in range(self.num_shared)
        )
        self.gates = nn.ModuleList(
            nn.Linear(input_dim, self.num_specific + self.num_shared)
            for _ in range(config.num_domains)
        )
        self.towers = nn.ModuleList(
            make_mlp(expert_width, tower_dims, 1, config.dropout)
            for _ in range(config.num_domains)
        )
        self.output_hidden_dim = int(expert_width)

    def forward_with_hidden(
        self, features: torch.Tensor, domains: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embeddings, linear, fm = self.features(features)
        flat = embeddings.flatten(1)
        shared = torch.stack([expert(flat) for expert in self.shared_experts], dim=1)
        all_logits = []
        all_hidden = []
        for domain, (gate, tower) in enumerate(zip(self.gates, self.towers)):
            start = domain * self.num_specific
            specific = torch.stack(
                [expert(flat) for expert in self.specific_experts[start:start + self.num_specific]],
                dim=1,
            )
            experts = torch.cat((specific, shared), dim=1)
            weights = torch.softmax(gate(flat), dim=-1).unsqueeze(-1)
            mixed = (experts * weights).sum(dim=1)
            all_hidden.append(mixed)
            residual = linear + fm if self.config.multidomain_use_fm_residual else 0.0
            all_logits.append(tower(mixed).squeeze(-1) + residual)
        logits = torch.stack(all_logits, dim=1)
        hidden = torch.stack(all_hidden, dim=1)
        selected_domains = domains.long().clamp(0, self.config.num_domains - 1)
        selected_logits = logits.gather(1, selected_domains[:, None]).squeeze(1)
        selected_hidden = hidden.gather(
            1,
            selected_domains[:, None, None].expand(-1, 1, hidden.shape[-1]),
        ).squeeze(1)
        return selected_logits, selected_hidden

    def entity_representation(self, features: torch.Tensor) -> torch.Tensor:
        if self.features.entity_embedding is None:
            raise ValueError("PLE exact entity embedding is unavailable")
        entity = features[:, self.config.entity_field_index].long().clamp(
            0, self.config.entity_vocab_size - 1
        )
        return self.features.entity_embedding(entity)

    def forward(self, features: torch.Tensor, domains: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_hidden(features, domains)
        return logits


class SDSP(nn.Module):
    """SDSP-style similar-domain selection over a decoupled expert pool.

    The official SDSP implementation autoencodes a fixed number of samples from
    every domain in each batch. Public CVR data are strongly domain-imbalanced,
    so here soft assignments form a fixed-size prototype set from any non-empty
    domain slice. The asymmetric prototype distance, expert masking and
    epsilon-greedy subset selection follow the official algorithm.
    """

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.features = build_feature_embedding(config)
        input_dim = config.num_fields * config.embedding_dim
        expert_width = config.hidden_dims[0]
        tower_dims = config.hidden_dims[1:]

        total_experts = max(config.num_experts, config.num_domains)
        experts_per_domain = [total_experts // config.num_domains] * config.num_domains
        for domain in range(total_experts % config.num_domains):
            experts_per_domain[domain] += 1
        self.experts_per_domain = tuple(experts_per_domain)
        expert_domains = [
            domain
            for domain, count in enumerate(self.experts_per_domain)
            for _ in range(count)
        ]
        self.register_buffer(
            "expert_domain_ids", torch.tensor(expert_domains, dtype=torch.long), persistent=True
        )
        self.experts = nn.ModuleList(
            make_mlp(input_dim, (expert_width,), expert_width, config.dropout)
            for _ in expert_domains
        )
        self.gates = nn.ModuleList(
            nn.Linear(input_dim, total_experts) for _ in range(config.num_domains)
        )
        self.towers = nn.ModuleList(
            make_mlp(expert_width, tower_dims, 1, config.dropout)
            for _ in range(config.num_domains)
        )

        self.prototype_assigners = nn.ModuleList(
            nn.Linear(expert_width, config.sdsp_proto_count)
            for _ in range(config.num_domains)
        )
        self.register_buffer(
            "running_prototypes",
            torch.zeros(config.num_domains, config.sdsp_proto_count, expert_width),
            persistent=True,
        )
        self.register_buffer(
            "prototype_initialized",
            torch.zeros(config.num_domains, dtype=torch.bool),
            persistent=True,
        )
        self.register_buffer(
            "similar_domain_mask",
            torch.ones(config.num_domains, config.num_domains, dtype=torch.bool),
            persistent=True,
        )
        self.register_buffer(
            "selection_values",
            torch.full((config.num_domains, config.num_domains), float("nan")),
            persistent=True,
        )
        self.register_buffer(
            "selection_epsilon", torch.tensor(float(config.sdsp_epsilon)), persistent=True
        )
        self._auxiliary_loss = torch.zeros(())

    def _update_prototypes(self, domain: int, representations: torch.Tensor) -> torch.Tensor:
        # The official implementation detaches recommendation representations
        # before optimizing its prototype autoencoder. Keep that separation here.
        samples = representations.detach()
        assignments = torch.softmax(self.prototype_assigners[domain](samples), dim=-1)
        masses = assignments.sum(dim=0).clamp_min(1e-6)
        prototypes = assignments.transpose(0, 1) @ samples / masses[:, None]
        reconstructed = assignments @ prototypes
        reconstruction_loss = nn.functional.mse_loss(reconstructed, samples)
        with torch.no_grad():
            if bool(self.prototype_initialized[domain]):
                momentum = self.config.sdsp_proto_momentum
                self.running_prototypes[domain].mul_(momentum).add_(
                    prototypes.detach(), alpha=1.0 - momentum
                )
            else:
                self.running_prototypes[domain].copy_(prototypes.detach())
                self.prototype_initialized[domain] = True
        return reconstruction_loss

    def forward(self, features: torch.Tensor, domains: torch.Tensor) -> torch.Tensor:
        embeddings, linear, fm = self.features(features)
        flat = embeddings.flatten(1)
        expert_outputs = torch.stack([expert(flat) for expert in self.experts], dim=1)
        mixed_outputs = []
        domain_logits = []
        for domain, (gate, tower) in enumerate(zip(self.gates, self.towers)):
            allowed_experts = self.similar_domain_mask[domain][self.expert_domain_ids]
            gate_logits = gate(flat).masked_fill(~allowed_experts.unsqueeze(0), float("-inf"))
            weights = torch.softmax(gate_logits, dim=-1).unsqueeze(-1)
            mixed = (expert_outputs * weights).sum(dim=1)
            mixed_outputs.append(mixed)
            residual = linear + fm if self.config.multidomain_use_fm_residual else 0.0
            domain_logits.append(tower(mixed).squeeze(-1) + residual)
        logits = torch.stack(domain_logits, dim=1)
        selected_domains = domains.long().clamp(0, self.config.num_domains - 1)
        selected = logits.gather(1, selected_domains[:, None]).squeeze(1)

        if self.training:
            auxiliary_losses = []
            for domain, mixed in enumerate(mixed_outputs):
                domain_mask = selected_domains == domain
                if bool(domain_mask.any()):
                    auxiliary_losses.append(self._update_prototypes(domain, mixed[domain_mask]))
            self._auxiliary_loss = (
                torch.stack(auxiliary_losses).mean()
                if auxiliary_losses
                else selected.new_zeros(())
            )
        else:
            self._auxiliary_loss = selected.new_zeros(())
        return selected

    def auxiliary_loss(self) -> torch.Tensor:
        return self._auxiliary_loss

    @torch.no_grad()
    def _asymmetric_distance(self, target: int, source: int) -> float:
        if target == source:
            return 0.0
        if not bool(self.prototype_initialized[target]) or not bool(self.prototype_initialized[source]):
            return float("inf")
        pairwise = torch.cdist(
            self.running_prototypes[target], self.running_prototypes[source], p=2
        )
        return float(pairwise.min(dim=1).values.mean().cpu())

    @torch.no_grad()
    def observe_validation(
        self,
        domain_auc: Sequence[float | None],
        domain_nll: Sequence[float | None],
        epoch: int,
        warmup_epochs: int,
        search_interval: int,
    ) -> dict:
        """Record the current subset reward and choose the next SDSP state."""
        rewards: list[float | None] = []
        reward_metrics: list[str | None] = []
        for domain in range(self.config.num_domains):
            auc = domain_auc[domain]
            nll = domain_nll[domain]
            if auc is not None:
                rewards.append(float(auc))
                reward_metrics.append("auc")
            elif nll is not None:
                rewards.append(-float(nll))
                reward_metrics.append("negative_nll")
            else:
                rewards.append(None)
                reward_metrics.append(None)
            state = int(self.similar_domain_mask[domain].sum().item()) - 1
            if rewards[-1] is not None:
                previous = self.selection_values[domain, state]
                if bool(torch.isnan(previous)) or rewards[-1] > float(previous):
                    self.selection_values[domain, state] = rewards[-1]

        should_search = (
            epoch >= warmup_epochs
            and search_interval > 0
            and (epoch - warmup_epochs) % search_interval == 0
        )
        distances = [
            [self._asymmetric_distance(target, source) for source in range(self.config.num_domains)]
            for target in range(self.config.num_domains)
        ]
        if should_search:
            epsilon = float(self.selection_epsilon)
            for target in range(self.config.num_domains):
                if float(torch.rand(())) < epsilon:
                    additional = int(torch.randint(self.config.num_domains, ()).item())
                else:
                    values = self.selection_values[target]
                    additional = (
                        int(torch.nan_to_num(values, nan=float("-inf")).argmax().item())
                        if bool((~torch.isnan(values)).any())
                        else int(torch.randint(self.config.num_domains, ()).item())
                    )
                ranked_sources = sorted(
                    (source for source in range(self.config.num_domains) if source != target),
                    key=lambda source: (distances[target][source], source),
                )
                selected_sources = [target] + ranked_sources[:additional]
                self.similar_domain_mask[target].fill_(False)
                self.similar_domain_mask[target, selected_sources] = True
            decayed = max(
                self.config.sdsp_min_epsilon,
                float(self.selection_epsilon) * self.config.sdsp_epsilon_decay,
            )
            self.selection_epsilon.fill_(decayed)

        safe_distances = [
            [value if torch.isfinite(torch.tensor(value)) else None for value in row]
            for row in distances
        ]
        safe_values = [
            [None if torch.isnan(torch.tensor(value)) else float(value) for value in row]
            for row in self.selection_values.cpu().tolist()
        ]
        return {
            "searched": should_search,
            "epsilon": float(self.selection_epsilon),
            "rewards": rewards,
            "reward_metrics": reward_metrics,
            "asymmetric_distances": safe_distances,
            "selected_domains": [
                torch.nonzero(self.similar_domain_mask[target], as_tuple=False).flatten().cpu().tolist()
                for target in range(self.config.num_domains)
            ],
            "state_values": safe_values,
        }


class DomainLayerNorm(nn.Module):
    def __init__(self, width: int, num_domains: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.weight = nn.Parameter(torch.ones(num_domains, width))
        self.bias = nn.Parameter(torch.zeros(num_domains, width))

    def forward(self, values: torch.Tensor, domains: torch.Tensor) -> torch.Tensor:
        normalized = self.norm(values)
        return normalized * self.weight[domains] + self.bias[domains]


class StarLayer(nn.Module):
    """STAR's element-wise shared/domain-specific parameter composition."""

    def __init__(self, input_dim: int, output_dim: int, num_domains: int) -> None:
        super().__init__()
        self.shared_weight = nn.Parameter(torch.empty(output_dim, input_dim))
        self.domain_weight = nn.Parameter(torch.ones(num_domains, output_dim, input_dim))
        self.shared_bias = nn.Parameter(torch.zeros(output_dim))
        self.domain_bias = nn.Parameter(torch.zeros(num_domains, output_dim))
        nn.init.xavier_uniform_(self.shared_weight)

    def forward(self, values: torch.Tensor, domains: torch.Tensor) -> torch.Tensor:
        weights = self.shared_weight.unsqueeze(0) * self.domain_weight[domains]
        biases = self.shared_bias.unsqueeze(0) + self.domain_bias[domains]
        return torch.bmm(weights, values.unsqueeze(-1)).squeeze(-1) + biases


class STAR(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.features = build_feature_embedding(config)
        widths = (config.num_fields * config.embedding_dim,) + config.hidden_dims
        self.layers = nn.ModuleList(
            [StarLayer(widths[i], widths[i + 1], config.num_domains) for i in range(len(widths) - 1)]
        )
        self.norms = nn.ModuleList(
            [DomainLayerNorm(width, config.num_domains) for width in config.hidden_dims]
        )
        self.heads = nn.ModuleList([nn.Linear(config.hidden_dims[-1], 1) for _ in range(config.num_domains)])
        self.auxiliary = make_mlp(
            widths[0], config.hidden_dims, output_dim=1, dropout=config.dropout
        )
        self.dropout = nn.Dropout(config.dropout)
        self.output_hidden_dim = int(config.hidden_dims[-1])

    def forward_with_hidden(
        self, features: torch.Tensor, domains: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embeddings, linear, fm = self.features(features)
        hidden = embeddings.flatten(1)
        for layer, norm in zip(self.layers, self.norms):
            hidden = self.dropout(torch.relu(norm(layer(hidden, domains), domains)))
        logits = torch.stack([head(hidden).squeeze(-1) for head in self.heads], dim=1)
        selected = logits.gather(1, domains.long()[:, None]).squeeze(1)
        shared = self.auxiliary(embeddings.flatten(1)).squeeze(-1)
        residual = linear + fm if self.config.multidomain_use_fm_residual else 0.0
        return selected + shared + residual, hidden

    def entity_representation(self, features: torch.Tensor) -> torch.Tensor:
        if self.features.entity_embedding is None:
            raise ValueError("STAR exact entity embedding is unavailable")
        entity = features[:, self.config.entity_field_index].long().clamp(
            0, self.config.entity_vocab_size - 1
        )
        return self.features.entity_embedding(entity)

    def forward(self, features: torch.Tensor, domains: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_hidden(features, domains)
        return logits


class HyperAdapter(nn.Module):
    """Low-rank, sample-conditioned adapter at the core of HAMUR."""

    def __init__(self, width: int, context_dim: int, rank: int, dropout: float) -> None:
        super().__init__()
        self.rank = rank
        self.down_u = nn.Parameter(torch.empty(width, rank))
        self.down_v = nn.Parameter(torch.empty(rank, width))
        self.up_u = nn.Parameter(torch.empty(width, rank))
        self.up_v = nn.Parameter(torch.empty(rank, width))
        self.down_hyper = nn.Linear(context_dim, rank * rank)
        self.up_hyper = nn.Linear(context_dim, rank * rank)
        self.norm = nn.LayerNorm(width)
        self.dropout = nn.Dropout(dropout)
        for parameter in (self.down_u, self.down_v, self.up_u, self.up_v):
            nn.init.xavier_uniform_(parameter)
        nn.init.zeros_(self.up_v)

    def _dynamic_projection(
        self,
        values: torch.Tensor,
        context: torch.Tensor,
        left: torch.Tensor,
        right: torch.Tensor,
        hyper: nn.Linear,
    ) -> torch.Tensor:
        matrix = hyper(context).view(-1, self.rank, self.rank)
        low_rank = torch.bmm((values @ left).unsqueeze(1), matrix).squeeze(1)
        return low_rank @ right

    def forward(self, values: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        residual = values
        hidden = self._dynamic_projection(values, context, self.down_u, self.down_v, self.down_hyper)
        hidden = torch.relu(hidden)
        hidden = self._dynamic_projection(hidden, context, self.up_u, self.up_v, self.up_hyper)
        return self.norm(residual + self.dropout(hidden))


class HAMUR(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.features = build_feature_embedding(config)
        input_dim = config.num_fields * config.embedding_dim
        width = config.hidden_dims[0]
        self.domain_embedding = nn.Embedding(config.num_domains, config.embedding_dim)
        self.input = nn.Linear(input_dim, width)
        self.backbone = make_mlp(width, config.hidden_dims[1:], width, config.dropout)
        self.adapter = HyperAdapter(
            width, input_dim + config.embedding_dim, config.adapter_rank, config.dropout
        )
        self.heads = nn.ModuleList([nn.Linear(width, 1) for _ in range(config.num_domains)])
        self.output_hidden_dim = int(width)

    def forward_with_hidden(
        self, features: torch.Tensor, domains: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embeddings, linear, fm = self.features(features)
        flat = embeddings.flatten(1)
        hidden = torch.relu(self.input(flat))
        hidden = hidden + self.backbone(hidden)
        context = torch.cat((flat, self.domain_embedding(domains)), dim=1)
        hidden = self.adapter(hidden, context)
        logits = torch.stack([head(hidden).squeeze(-1) for head in self.heads], dim=1)
        selected = logits.gather(1, domains.long()[:, None]).squeeze(1)
        residual = linear + fm if self.config.multidomain_use_fm_residual else 0.0
        return selected + residual, hidden

    def entity_representation(self, features: torch.Tensor) -> torch.Tensor:
        if self.features.entity_embedding is None:
            raise ValueError("HAMUR exact entity embedding is unavailable")
        entity = features[:, self.config.entity_field_index].long().clamp(
            0, self.config.entity_vocab_size - 1
        )
        return self.features.entity_embedding(entity)

    def forward(self, features: torch.Tensor, domains: torch.Tensor) -> torch.Tensor:
        logits, _ = self.forward_with_hidden(features, domains)
        return logits


class PortableOPALBackbone(nn.Module):
    """Backbone-preserving OPAL layer with domain-private functional residuals.

    The wrapped backbone owns every shared predictive parameter. OPAL adds a
    zero-initialized low-rank logit adapter and an exact-item-conditioned domain
    residual. Freezing the private modules therefore leaves native logits
    unchanged element by element.
    """

    def __init__(self, backbone: nn.Module, config: ModelConfig) -> None:
        super().__init__()
        if config.entity_vocab_size <= 0 or config.entity_field_index < 0:
            raise ValueError("PortableOPALBackbone requires exact entity IDs")
        if not hasattr(backbone, "forward_with_hidden"):
            raise ValueError("Portable OPAL backbone must expose forward_with_hidden")
        if not hasattr(backbone, "entity_representation"):
            raise ValueError("Portable OPAL backbone must expose entity_representation")
        self.backbone = backbone
        self.config = config
        self.portable_opal_backbone = True
        hidden_dim = int(backbone.output_hidden_dim)  # type: ignore[attr-defined]
        self.domain_adapter_down = nn.ModuleList([
            nn.Linear(hidden_dim, config.adapter_rank)
            for _ in range(config.num_domains)
        ])
        self.domain_adapter_up = nn.ModuleList([
            nn.Linear(config.adapter_rank, 1, bias=False)
            for _ in range(config.num_domains)
        ])
        self.domain_product_residual = nn.ModuleList([
            nn.Linear(config.embedding_dim, 1, bias=False)
            for _ in range(config.num_domains)
        ])
        self.domain_product_gate = nn.ModuleList([
            nn.Linear(config.embedding_dim, 1)
            for _ in range(config.num_domains)
        ])
        for layer in self.domain_adapter_up:
            nn.init.zeros_(layer.weight)
        for layer in self.domain_product_residual:
            nn.init.zeros_(layer.weight)
        for layer in self.domain_product_gate:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward_components(
        self, features: torch.Tensor, domains: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        base, hidden = self.backbone.forward_with_hidden(  # type: ignore[attr-defined]
            features, domains
        )
        entity = self.backbone.entity_representation(features)  # type: ignore[attr-defined]
        adapters = torch.stack([
            up(torch.relu(down(hidden))).squeeze(-1)
            for down, up in zip(self.domain_adapter_down, self.domain_adapter_up)
        ], dim=1)
        product_residuals = torch.stack([
            residual(entity).squeeze(-1)
            for residual in self.domain_product_residual
        ], dim=1)
        product_gates = torch.stack([
            torch.sigmoid(gate(entity).squeeze(-1))
            for gate in self.domain_product_gate
        ], dim=1)
        selected_domains = domains.long().clamp(0, self.config.num_domains - 1)
        adapter = adapters.gather(1, selected_domains[:, None]).squeeze(1)
        residual = (
            product_gates * product_residuals
        ).gather(1, selected_domains[:, None]).squeeze(1)
        return {
            "base_logit": base,
            "hidden": hidden,
            "adapter_logit": adapter,
            "product_residual_logit": residual,
        }

    def forward(self, features: torch.Tensor, domains: torch.Tensor) -> torch.Tensor:
        components = self.forward_components(features, domains)
        return (
            components["base_logit"]
            + components["adapter_logit"]
            + components["product_residual_logit"]
        )


def build_model(name: str, config: ModelConfig) -> nn.Module:
    normalized = name.lower().replace("-", "_")
    portable_prefix = "portable_opal_"
    if normalized.startswith(portable_prefix):
        backbone_name = normalized[len(portable_prefix):]
        if backbone_name not in {
            "deepfm", "shared_residual", "ple", "star", "hamur"
        }:
            raise ValueError(f"Unsupported portable OPAL backbone: {backbone_name}")
        return PortableOPALBackbone(build_model(backbone_name, config), config)
    if normalized in {
        "target_only", "global", "global_deepfm", "separate", "separate_domain",
        "pretrain_finetune", "naive_sequential", "ewc", "experience_replay", "deepfm",
    }:
        return DeepFM(config)
    if normalized == "mmoe":
        return MMoE(config)
    if normalized == "ple":
        return PLE(config)
    if normalized == "star":
        return STAR(config)
    if normalized == "hamur":
        return HAMUR(config)
    if normalized == "sdsp":
        return SDSP(config)
    if normalized in {"shared_residual", "shared_product_residual"}:
        return SharedProductResidualDeepFM(config)
    if normalized in {
        "opal", "opal_base", "opal_logit_kd", "opal_repr_kd",
        "opal_heterogeneity", "opal_cvr", "opal_sideguard",
    }:
        return OPALCVR(config)
    raise ValueError(f"Unknown public baseline: {name}")
