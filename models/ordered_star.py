"""Ordered-star geometry and role-aware propagation used by HGPNet final.

Distances and pair angles are permuted together with their atom roles before
nonlinear encoding. The finite outer-neighbor orbit is averaged only after
mapping role messages back. This is a local O(3)-invariant representation, not
a claim of periodic completeness or an exact pure-body energy expansion.
"""

from itertools import combinations, permutations

import torch
from torch import nn


def angular_fourier_features(angles, frequencies):
    """Expand radian angles as paired ``sin(k theta), cos(k theta)``."""
    if frequencies < 1:
        raise ValueError("frequencies must be positive")
    scales = torch.arange(
        1, frequencies + 1, device=angles.device, dtype=angles.dtype,
    )
    phases = angles.unsqueeze(-1) * scales
    return torch.cat((phases.sin(), phases.cos()), dim=-1)


class OrderedStarEncoder(nn.Module):
    """Encode all distances and angles jointly, without pre-averaging them."""

    def __init__(self, channels, order, frequencies, bins, rmin, rmax):
        super().__init__()
        self.neighbors = order - 1
        self.pairs = tuple(combinations(range(self.neighbors), 2))
        self.permutations = tuple(permutations(range(self.neighbors)))
        self.frequencies = frequencies
        self.register_buffer("radial_centers", torch.linspace(rmin, rmax, bins))
        self.register_buffer("radial_width", torch.tensor((rmax - rmin) / (bins - 1)))
        # Pair distances may reach 2*rmax. Scaling by 1/2 covers their range.
        width = (self.neighbors + len(self.pairs)) * bins
        width += len(self.pairs) * (2 * frequencies + 1)
        if order == 4:
            width += 1  # normalized squared volume: a redundant useful bias
        self.embedding = nn.Sequential(
            nn.Linear(width, channels), nn.SiLU(), nn.Linear(channels, channels),
        )

    def radial(self, distances):
        return torch.exp(-((distances.unsqueeze(-1) - self.radial_centers)
                           / self.radial_width).square())

    def ordered_features(self, attributes, permutation):
        """Public for exact descriptor-correspondence regression tests."""
        pair_count = len(self.pairs)
        lengths = attributes[:, pair_count:][:, list(permutation)]
        lookup = {pair: index for index, pair in enumerate(self.pairs)}
        columns = [lookup[tuple(sorted((permutation[a], permutation[b])))]
                   for a, b in self.pairs]
        angles = attributes[:, columns]
        cosines = angles.cos()
        pair_lengths = torch.stack([
            (lengths[:, a].square() + lengths[:, b].square()
             - 2 * lengths[:, a] * lengths[:, b] * cosines[:, index])
            .clamp_min(0).sqrt()
            for index, (a, b) in enumerate(self.pairs)
        ], dim=-1)
        features = [self.radial(lengths).flatten(1),
                    self.radial(pair_lengths / 2).flatten(1),
                    angular_fourier_features(angles, self.frequencies).flatten(1),
                    cosines]
        if self.neighbors == 3:
            a, b, c = cosines.unbind(dim=-1)
            determinant = (1 + 2 * a * b * c - a.square() - b.square()
                           - c.square()).clamp(min=0, max=1)
            features.append(determinant.unsqueeze(-1))
        return torch.cat(features, dim=-1)

    def forward(self, attributes):
        # Per-sample MLP: no BatchNorm or batch-wide empty/nonempty convention.
        return tuple(self.embedding(self.ordered_features(attributes, permutation))
                     for permutation in self.permutations)


class OrderedGeometryEncoder(nn.Module):
    def __init__(self, triplet_channels, four_body_channels, frequencies,
                 bins, rmin, rmax):
        super().__init__()
        self.triplet = OrderedStarEncoder(
            triplet_channels, 3, frequencies, bins, rmin, rmax,
        )
        self.four_body = OrderedStarEncoder(
            four_body_channels, 4, frequencies, bins, rmin, rmax,
        )

    def forward(self, triplet_attr, four_body_attr):
        return {3: self.triplet(triplet_attr) if self.triplet is not None else (),
                4: self.four_body(four_body_attr) if self.four_body is not None else ()}


class OrderedRoleHypergraphConv(nn.Module):
    """Root-fixed nonlinear role messages, mapped back before orbit averaging.

    Separate center/neighbor-slot heads need not share slot weights: averaging
    all 2!/3! paths restores outer permutation equivariance. Repeated atom
    indices retain distinct periodic-image incidences in the reduction.
    """

    def __init__(self, channels, order):
        super().__init__()
        self.order = order
        self.neighbor_permutations = tuple(permutations(range(1, order)))
        self.path_encoder = nn.Sequential(
            nn.Linear((order + 1) * channels, channels), nn.SiLU(),
            nn.Linear(channels, order * channels),
        )
        self.center = nn.Linear(channels, channels, bias=False)
        self.neighbor = nn.Linear(channels, channels, bias=False)

    def role_messages(self, nodes, index, geometry):
        """Return image-incidence role states before the node reduction."""
        if index.size(1) == 0:
            return nodes.new_empty((0, self.order, nodes.size(1)))
        incidence = nodes[index.T]
        role_messages = []
        for permutation, encoded_geometry in zip(self.neighbor_permutations, geometry):
            roles = (0,) + permutation
            ordered = incidence[:, roles].flatten(1)
            messages = self.path_encoder(torch.cat((ordered, encoded_geometry), dim=-1))
            messages = torch.nn.functional.silu(messages.reshape(-1, self.order, nodes.size(1)))
            inverse = [roles.index(role) for role in range(self.order)]
            role_messages.append(messages[:, inverse])
        messages = torch.stack(role_messages, dim=0).mean(dim=0)
        messages = torch.cat((self.center(messages[:, :1]),
                              self.neighbor(messages[:, 1:])), dim=1)
        return messages

    @staticmethod
    def aggregate_roles(nodes, index, messages):
        output = torch.zeros_like(nodes)
        degree = nodes.new_zeros((nodes.size(0), 1))
        output.index_add_(0, index.T.reshape(-1), messages.reshape(-1, nodes.size(1)))
        degree.index_add_(0, index.T.reshape(-1), nodes.new_ones((index.numel(), 1)))
        return output / degree.clamp_min(1)

    def forward(self, nodes, index, geometry):
        if index.size(1) == 0:
            return torch.zeros_like(nodes)
        return self.aggregate_roles(nodes, index, self.role_messages(nodes, index, geometry))


def _preserve_role_initialization_draws(channels, order):
    """Keep final's original constructor RNG stream without a retired operator.

    Before cleanup the inheritance chain allocated a temporary body block and
    replaced it with the ordered block. Its random draws affect all later
    initialized weights. Reproduce those allocations, but never register or
    execute an obsolete convolution. Removing these draws would silently make
    the same training seed initialize a different model.
    """
    nn.Linear((order + 1) * channels, channels)
    nn.Linear(channels, channels)
    nn.Linear(channels, channels, bias=False)
    nn.Linear(channels, channels, bias=False)


class OrderedStarHypergraphLayer(nn.Module):
    """Low-rank, independently computed three-/four-body final core branches."""

    def __init__(self, hidden_channels, triplet_channels, four_body_channels, fusion):
        super().__init__()
        if fusion != "normalized_sigmoid":
            raise ValueError("final ordered-star fusion must be normalized_sigmoid")
        if triplet_channels < 1 or four_body_channels < 1:
            raise ValueError("final ordered-star propagation requires both body branches")
        self.triplet_channels = triplet_channels
        self.four_body_channels = four_body_channels
        self.fusion = fusion
        rank = triplet_channels + four_body_channels
        self.down = nn.Linear(hidden_channels, rank)
        self.up = nn.Linear(rank, hidden_channels, bias=False)
        nn.init.normal_(self.up.weight, std=1e-3)
        _preserve_role_initialization_draws(triplet_channels, 3)
        _preserve_role_initialization_draws(four_body_channels, 4)
        self.register_buffer(
            "active_groups",
            torch.tensor([1.0, float(bool(triplet_channels)), float(bool(four_body_channels))]),
        )
        self.group_logits = nn.Parameter(torch.zeros(3))
        self.triplet = OrderedRoleHypergraphConv(triplet_channels, 3)
        self.four_body = OrderedRoleHypergraphConv(four_body_channels, 4)

    def group_weights(self):
        weights = self.group_logits.sigmoid() * self.active_groups
        return weights * self.active_groups.sum() / weights.sum().clamp_min(1e-12)
