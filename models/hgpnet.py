"""HGPNet final with ordered-star geometry and periodic-bond conditioning."""

import os
from typing import List, Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from pydantic import Field, root_validator
from torch_geometric.nn import MessagePassing, global_mean_pool
from torch_geometric.nn.models.schnet import ShiftedSoftplus

from models.base import BaseSettings
from models.ordered_star import OrderedGeometryEncoder
from models.hypergraph import BondContextOrderedStarLayer
from models.utils import RBFExpansion
from compatibility import model_metadata, checkpoint_mlp_setting


class HGPNetConfig(BaseSettings):
    @root_validator(pre=True)
    def decode_archived_metadata(cls, values):
        return model_metadata(values)

    name: Literal["hgpnet"] = "hgpnet"
    conv_layers: int = Field(3, ge=1)
    atom_input_features: int = Field(92, ge=1)
    inf_edge_features: int = Field(64, ge=2)
    fc_features: int = Field(256, ge=2)
    output_dim: int = Field(256, ge=1)
    output_features: int = Field(1, ge=1)
    rbf_min: float = -4.0
    rbf_max: float = 4.0
    potentials: List[float] = Field(default_factory=lambda: [-0.801, -0.074, 0.145])
    euclidean: bool = False
    charge_map: bool = False
    transformer: Literal[False] = False
    hypergraph: bool = True
    architecture: Literal["hgpnet"] = "hgpnet"
    ablation: Literal["none", "no_four_body", "no_three_body", "no_bond_context", "three_body_node_only"] = "none"
    bond_context_scale_init: float = Field(0.1, ge=0.0)
    bond_context_scale_max: float = Field(0.5, gt=0.0)
    triplet_channels: int = Field(96, ge=1)
    four_body_channels: int = Field(64, ge=1)
    fourier_frequencies: int = Field(8, ge=1)
    triplet_rbf_bins: int = Field(16, ge=2)
    triplet_rbf_min: float = Field(0.0, ge=0.0)
    triplet_rbf_max: float = Field(4.0, gt=0.0)
    hyper_share_layers: bool = False
    hyper_budget_ratio: float = Field(1.0, gt=0.0)
    hyper_fusion: Literal["normalized_sigmoid"] = "normalized_sigmoid"

    @root_validator
    def valid_architecture(cls, values):
        if not values.get("hypergraph") and values.get("ablation", "none") != "none":
            raise ValueError("The HGPNet baseline has no high-order branch to ablate")
        if values.get("rbf_max", 4.0) <= values.get("rbf_min", -4.0):
            raise ValueError("rbf_max must exceed rbf_min")
        if values.get("hypergraph"):
            if values.get("transformer"):
                raise ValueError("HGPNet supports hypergraph=True with transformer=False only")
            if not values.get("triplet_channels") or not values.get("four_body_channels"):
                raise ValueError("HGPNet final requires both body branches")
            if values.get("triplet_rbf_max", 4.0) <= values.get("triplet_rbf_min", 0.0):
                raise ValueError("triplet_rbf_max must exceed triplet_rbf_min")
            if values.get("bond_context_scale_init", 0.1) >= values.get("bond_context_scale_max", 0.5):
                raise ValueError("bond_context_scale_init must be less than bond_context_scale_max")
        if not values.get("euclidean") and not values.get("potentials"):
            raise ValueError("Infinite-potential mode requires a nonempty potentials list")
        return values

    class Config:
        env_prefix = "hgpnet_model"


class SingletonSafeBatchNorm1d(nn.BatchNorm1d):
    """Use running statistics for singleton training inputs, preserving weights."""

    def forward(self, values):
        if values.size(0) == 0:
            return values
        if self.training and values.size(0) == 1:
            return F.batch_norm(
                values, self.running_mean, self.running_var, self.weight, self.bias,
                training=False, momentum=0.0, eps=self.eps,
            )
        return super().forward(values)


class PotentialConv(MessagePassing):
    """Share original local/infinite HGPNet weights, add narrow corrections.

    Interaction BatchNorm sees the same concatenated edges as HGPNet; group
    weights apply afterwards. Node BatchNorm and the residual each occur once.
    """

    def __init__(self, fc_features, checkpoint_mlps=None):
        super().__init__(node_dim=0)
        if checkpoint_mlps is None:
            setting = checkpoint_mlp_setting()
            if setting not in {"0", "1"}:
                raise ValueError("HGPNET_CHECKPOINT_MLPS must be 0 or 1")
            checkpoint_mlps = setting == "1"
        # Runtime memory policy only: no parameters/buffers or checkpoint keys.
        self.checkpoint_mlps = bool(checkpoint_mlps)
        self.bn = SingletonSafeBatchNorm1d(fc_features)
        self.bn_interaction = SingletonSafeBatchNorm1d(fc_features)
        self.nonlinear_full = nn.Sequential(
            nn.Linear(3 * fc_features, fc_features), nn.SiLU(), nn.Linear(fc_features, fc_features)
        )
        self.nonlinear = nn.Sequential(
            nn.Linear(3 * fc_features, fc_features), nn.SiLU(), nn.Linear(fc_features, fc_features)
        )

    def forward(self, x, edge_index, edge_attr, edge_weight=None, high_order_message=None):
        out = self.propagate(
            edge_index, x=x, edge_attr=edge_attr, edge_weight=edge_weight,
            size=(x.size(0), x.size(0)),
        )
        if high_order_message is not None:
            out = out + high_order_message
        return F.relu(x + self.bn(out))

    def _edge_mlp(self, module, values):
        # Only pure Linear/SiLU/Linear blocks are recomputed. BatchNorm stays
        # outside so backward never updates its running statistics a second time.
        if self.checkpoint_mlps and self.training and torch.is_grad_enabled():
            return checkpoint(module, values, use_reentrant=False)
        return module(values)

    def message(self, x_i, x_j, edge_attr, edge_weight):
        combined = torch.cat((x_i, x_j, edge_attr), dim=1)
        score = torch.sigmoid(self.bn_interaction(self._edge_mlp(self.nonlinear_full, combined)))
        message = score * self._edge_mlp(self.nonlinear, combined)
        return message if edge_weight is None else message * edge_weight.unsqueeze(-1)


class HGPNet(nn.Module):
    def __init__(self, config: Optional[HGPNetConfig] = None):
        super().__init__()
        config = HGPNetConfig() if config is None else config
        self.config = config
        self.atom_embedding = nn.Linear(
            config.atom_input_features + (10 if config.charge_map else 0), config.fc_features
        )
        self.edge_embedding = nn.Sequential(
            RBFExpansion(vmin=config.rbf_min, vmax=config.rbf_max, bins=config.fc_features),
            nn.Linear(config.fc_features, config.fc_features), nn.SiLU(),
        )
        if not config.euclidean:
            self.inf_edge_embedding = RBFExpansion(
                vmin=config.rbf_min, vmax=config.rbf_max,
                bins=config.inf_edge_features, type="multiquadric",
            )
            self.infinite_linear = nn.Linear(config.inf_edge_features, config.fc_features)
            self.infinite_bn = SingletonSafeBatchNorm1d(config.fc_features)
        self.conv_layers = nn.ModuleList([PotentialConv(config.fc_features) for _ in range(config.conv_layers)])
        self.fc = nn.Sequential(nn.Linear(config.fc_features, config.output_dim), ShiftedSoftplus())
        self.fc_out = nn.Linear(config.output_dim, config.output_features)
        if config.hypergraph:
            self.geometry_encoder = OrderedGeometryEncoder(
                config.triplet_channels, config.four_body_channels,
                config.fourier_frequencies, config.triplet_rbf_bins,
                config.triplet_rbf_min, config.triplet_rbf_max,
            )
            layer_factory = lambda: BondContextOrderedStarLayer(
                config.fc_features, config.triplet_channels,
                config.four_body_channels, config.hyper_fusion,
                config.bond_context_scale_init, config.bond_context_scale_max,
            )
            self.hyper_layers = nn.ModuleList([
                layer_factory()
                for _ in range(1 if config.hyper_share_layers else config.conv_layers)
            ])
            report = self.parameter_report()
            if report["extra_ratio"] > config.hyper_budget_ratio:
                raise ValueError(
                    "Geometry parameter budget exceeded: "
                    f"{report['extra']:,} / {report['baseline']:,} = {report['extra_ratio']:.2%}, "
                    f"limit {config.hyper_budget_ratio:.2%}. Reduce geometry channels, "
                    "enable hyper_share_layers, or explicitly increase hyper_budget_ratio."
                )
            if config.ablation != "none":
                # Do not move pruning before full allocation: same-seed shared
                # initialization must stay identical to the complete model.
                if config.ablation in ("no_four_body", "three_body_node_only"):
                    self.geometry_encoder.four_body = None
                if config.ablation == "no_three_body":
                    self.geometry_encoder.triplet = None
                for layer in self.hyper_layers:
                    if config.ablation == "three_body_node_only":
                        layer.configure_ablation("no_four_body")
                        layer.configure_ablation("no_bond_context")
                    else:
                        layer.configure_ablation(config.ablation)

    def parameter_report(self):
        """Count actual trainable parameters, deduplicating shared layers."""
        total = sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
        extra = sum(
            parameter.numel() for name, parameter in self.named_parameters()
            if parameter.requires_grad and name.startswith(("geometry_encoder.", "hyper_layers."))
        )
        baseline = total - extra
        return {"baseline": baseline, "extra": extra, "total": total, "extra_ratio": extra / baseline}

    def fusion_report(self):
        """Return compact, JSON-safe final group and bond-scale diagnostics."""
        if not self.config.hypergraph:
            return None
        return [dict(layer=index, bond_scale=float(layer.bond_scale().detach()), **{
            name: float(weight.detach()) for name, weight in
            zip(("local", "triplet", "four_body"), layer.group_weights())
        }) for index, layer in enumerate(self.hyper_layers)]

    def _geometry_inputs(self, data):
        values = []
        for name, order, width in (
            ("triplet", 3, 3), ("quadruplet", 4, 6),
        ):
            index, attributes = getattr(data, name + "_index", None), getattr(data, name + "_attr", None)
            if index is None or attributes is None:
                raise ValueError(
                    f"Missing {name}_index/{name}_attr. Rebuild final centered bond-context "
                    "caches; represent genuinely empty groups with correctly shaped tensors."
                )
            if index.dim() != 2 or index.size(0) != order:
                raise ValueError(f"{name}_index must have shape [{order}, num_hyperedges]")
            if attributes.shape != (index.size(1), width):
                raise ValueError(f"{name}_attr must have shape [num_hyperedges, {width}]")
            values.append((index, attributes.to(dtype=data.x.dtype)))
        return values

    @staticmethod
    def _bond_context_inputs(data, triplet_index, quadruplet_index):
        """Require exact cache-provided local edge columns; never guess by IDs."""
        result = []
        edge_index = data.edge_index
        for name, index, arms in (("triplet", triplet_index, 2),
                                  ("quadruplet", quadruplet_index, 3)):
            if index.dtype != torch.long or index.device != edge_index.device:
                raise ValueError(f"{name}_index must use torch.long on the edge_index device")
            if index.numel() and (torch.any(index < 0) or torch.any(index >= data.x.size(0))):
                raise ValueError(f"{name}_index contains an out-of-range atom index")
            for reverse in (False, True):
                field = name + ("_reverse_bond_index" if reverse else "_bond_index")
                mapping = getattr(data, field, None)
                if mapping is None:
                    raise ValueError(f"Missing {field}. Rebuild final bond-context graph and processed caches.")
                if mapping.shape != (arms, index.size(1)):
                    raise ValueError(f"{field} must have shape [{arms}, num_hyperedges]")
                if mapping.dtype != torch.long or mapping.device != edge_index.device:
                    raise ValueError(f"{field} must use torch.long on the edge_index device")
                if mapping.numel():
                    if torch.any(mapping < 0) or torch.any(mapping >= edge_index.size(1)):
                        raise ValueError(f"{field} contains an out-of-range local bond column")
                    center = index[:1].expand(arms, -1)
                    neighbors = index[1:]
                    source, target = (neighbors, center) if reverse else (center, neighbors)
                    if not torch.equal(edge_index[0, mapping], source) or not torch.equal(
                            edge_index[1, mapping], target):
                        raise ValueError(f"{field} endpoints disagree with the directed hyperedge arm roles")
                result.append(mapping)
        field = "bond_representative_index"
        representatives = getattr(data, field, None)
        if representatives is None:
            raise ValueError(f"Missing {field}. Rebuild final bond-context graph and processed caches.")
        if representatives.shape != (edge_index.size(1),):
            raise ValueError(f"{field} must have shape [num_local_edges]")
        if representatives.dtype != torch.long or representatives.device != edge_index.device:
            raise ValueError(f"{field} must use torch.long on the edge_index device")
        if representatives.numel():
            if torch.any(representatives < 0) or torch.any(representatives >= edge_index.size(1)):
                raise ValueError(f"{field} contains an out-of-range local bond column")
            if not torch.equal(representatives[representatives], representatives):
                raise ValueError(f"{field} must be idempotent")
            if not torch.equal(edge_index[:, representatives], edge_index):
                raise ValueError(f"{field} representatives must have matching directed endpoints")
            for mapping in result:
                if not torch.equal(representatives[mapping], mapping):
                    raise ValueError("Body bond mappings must reference representative local bond columns")
        result.append(representatives)
        return tuple(result)

    def forward(self, data, print_data=False):
        edge_index = data.edge_index
        local_count = edge_index.size(1)
        edge_features = self.edge_embedding(
            data.edge_attr if self.config.euclidean else -0.75 / data.edge_attr
        )
        local_edge_features = edge_features
        if not self.config.euclidean:
            inf_edge_index = data.inf_edge_index
            if data.inf_edge_attr.size(1) != len(self.config.potentials):
                raise ValueError("potentials count must match inf_edge_attr columns")
            inf_feat = sum(
                data.inf_edge_attr[:, index] * potential
                for index, potential in enumerate(self.config.potentials)
            )
            inf_edge_features = self.inf_edge_embedding(inf_feat)
            inf_edge_features = self.infinite_bn(F.softplus(self.infinite_linear(inf_edge_features)))
        node_features = self.atom_embedding(
            torch.cat([data.x, data.g_feats], dim=-1) if self.config.charge_map else data.x
        )
        if not self.config.euclidean:
            edge_index = torch.cat([edge_index, inf_edge_index], dim=1)
            edge_features = torch.cat([edge_features, inf_edge_features], dim=0)
        if self.config.hypergraph:
            (triplet_index, triplet_attr), (quadruplet_index, quadruplet_attr) = (
                self._geometry_inputs(data)
            )
            geometry = self.geometry_encoder(triplet_attr, quadruplet_attr)
            bond_context = self._bond_context_inputs(data, triplet_index, quadruplet_index)
        for index, conv in enumerate(self.conv_layers):
            if self.config.hypergraph:
                hyper_layer = self.hyper_layers[0 if self.config.hyper_share_layers else index]
                high_order, local_weight, enriched_local = hyper_layer(
                    node_features, triplet_index, quadruplet_index, geometry,
                    local_edge_features, *bond_context,
                )
                current_edge_features = enriched_local
                if not self.config.euclidean:
                    current_edge_features = torch.cat((enriched_local, inf_edge_features), dim=0)
                edge_weight = torch.cat((
                    local_weight.expand(local_count),
                    node_features.new_ones(edge_index.size(1) - local_count),
                ))
                node_features = conv(
                    node_features, edge_index, current_edge_features, edge_weight, high_order,
                )
            else:
                node_features = conv(node_features, edge_index, edge_features)
        features = self.fc(global_mean_pool(node_features, getattr(data, "batch", None)))
        # Keep the graph dimension for one-crystal batches and scalar targets.
        return self.fc_out(features).squeeze(-1)
