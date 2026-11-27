"""Bounded bond-conditioned HGPNet final node and local-bond update.

This is inspired by angle-to-bond propagation, not a reproduction of ALIGNN
or DsLAPM. Ordered role states are computed once and sent both to their nodes
and to the exact periodic-image arm bonds. No full line graph is constructed.
"""

import math

import torch
from torch import nn

from models.ordered_star import OrderedStarHypergraphLayer


class BondContextOrderedStarLayer(OrderedStarHypergraphLayer):
    """Normalized group fusion plus a bounded direction-aware bond residual."""

    def __init__(self, hidden_channels, triplet_channels, four_body_channels,
                 fusion, scale_init=0.1, scale_max=0.5):
        super().__init__(hidden_channels, triplet_channels, four_body_channels, fusion)
        if not 0 <= scale_init < scale_max:
            raise ValueError("bond context requires 0 <= scale_init < scale_max")
        self.triplet_bond = nn.Linear(2 * triplet_channels, triplet_channels, bias=False)
        self.four_body_bond = nn.Linear(2 * four_body_channels, four_body_channels, bias=False)
        self.bond_up = nn.Linear(triplet_channels + four_body_channels,
                                 hidden_channels, bias=False)
        self.scale_max = float(scale_max)
        self.raw_bond_scale = nn.Parameter(torch.tensor(math.atanh(scale_init / scale_max)))
        self.use_triplet = True
        self.use_four_body = True
        self.use_bond_context = True

    def configure_ablation(self, mode):
        """Prune only after all full-model allocations, preserving shared RNG draws.

        Narrow projections retain the original retained-branch rows/columns;
        removed capacity is never reassigned to the other branch.
        """
        if mode == "no_four_body":
            self.use_four_body = False
            self.four_body = None
            self.four_body_bond = None
            self.active_groups[2] = 0
            width = self.triplet_channels
            self.down.weight = nn.Parameter(self.down.weight[:width].detach().clone())
            self.down.bias = nn.Parameter(self.down.bias[:width].detach().clone())
            self.down.out_features = width
            for layer in (self.up, self.bond_up):
                layer.weight = nn.Parameter(layer.weight[:, :width].detach().clone())
                layer.in_features = width
        elif mode == "no_three_body":
            self.use_triplet = False
            self.triplet = None
            self.triplet_bond = None
            self.active_groups[1] = 0
            start = self.triplet_channels
            self.down.weight = nn.Parameter(self.down.weight[start:].detach().clone())
            self.down.bias = nn.Parameter(self.down.bias[start:].detach().clone())
            self.down.out_features = self.four_body_channels
            for layer in (self.up, self.bond_up):
                layer.weight = nn.Parameter(layer.weight[:, start:].detach().clone())
                layer.in_features = self.four_body_channels
        elif mode == "no_bond_context":
            self.use_bond_context = False
            self.triplet_bond = self.four_body_bond = self.bond_up = None
            self.register_parameter("raw_bond_scale", None)
        else:
            raise ValueError("Unknown structural ablation: " + str(mode))

    def bond_scale(self):
        if not self.use_bond_context:
            return self.down.weight.new_zeros(())
        return self.scale_max * self.raw_bond_scale.tanh()

    @staticmethod
    def _bond_context(nodes, messages, outgoing, incoming, edge_count, projection):
        """Average each body separately, preserving directed role ordering.

        Index tensors refer to edge columns, not endpoint atom pairs; thus two
        periodic images sharing atom IDs are never collapsed by this reduction.
        """
        channels = messages.size(-1)
        output = nodes.new_zeros((edge_count, channels))
        degree = nodes.new_zeros((edge_count, 1))
        arms = messages.size(1) - 1
        if messages.size(0) == 0:
            return output
        center = messages[:, :1].expand(-1, arms, -1)
        neighbor = messages[:, 1:]
        values_out = projection(torch.cat((center, neighbor), dim=-1)).reshape(-1, channels)
        values_in = projection(torch.cat((neighbor, center), dim=-1)).reshape(-1, channels)
        for mapping, values in ((outgoing, values_out), (incoming, values_in)):
            columns = mapping.T.reshape(-1)
            output.index_add_(0, columns, values)
            degree.index_add_(0, columns, nodes.new_ones((columns.numel(), 1)))
        return output / degree.clamp_min(1)

    def forward(self, nodes, triplet_index, four_body_index, geometry,
                local_edge_features, triplet_bond_index, triplet_reverse_bond_index,
                quadruplet_bond_index, quadruplet_reverse_bond_index,
                bond_representative_index):
        weights = self.group_weights()
        narrow = self.down(nodes)
        node_groups = []
        if self.use_triplet:
            triplet_nodes = narrow[:, :self.triplet_channels]
            triplet_roles = self.triplet.role_messages(triplet_nodes, triplet_index, geometry[3])
            triplet = self.triplet.aggregate_roles(triplet_nodes, triplet_index, triplet_roles)
            node_groups.append(weights[1] * triplet)
        if self.use_four_body:
            four_nodes = narrow[:, self.triplet_channels:] if self.use_triplet else narrow
            four_roles = self.four_body.role_messages(four_nodes, four_body_index, geometry[4])
            four = self.four_body.aggregate_roles(four_nodes, four_body_index, four_roles)
            node_groups.append(weights[2] * four)
        high_order = self.up(torch.cat(node_groups, dim=-1))
        if not self.use_bond_context:
            return high_order, weights[0], local_edge_features
        edge_count = local_edge_features.size(0)
        bond_groups = []
        if self.use_triplet:
            bond_triplet = self._bond_context(
                nodes, triplet_roles, triplet_bond_index, triplet_reverse_bond_index,
                edge_count, self.triplet_bond,
            )
            bond_groups.append(bond_triplet)
        if self.use_four_body:
            bond_four = self._bond_context(
                nodes, four_roles, quadruplet_bond_index, quadruplet_reverse_bond_index,
                edge_count, self.four_body_bond,
            )
            bond_groups.append(bond_four)
        # No biases: isolated bonds remain exactly unchanged even after learning.
        # Always correct the raw distance embedding, not the preceding layer's
        # corrected embedding; geometric context is recomputed from current X.
        correction = self.bond_scale() * self.bond_up(
            torch.cat(bond_groups, dim=-1),
        ).tanh()
        correction = correction[bond_representative_index]
        return high_order, weights[0], local_edge_features + correction
