"""Opt-in final star-arm to directed LOCAL-edge mapping.

Cell-site IDs alone do not identify periodic bonds: self-image edges and
different images of the same site must remain distinct. Mapping uses the full
``(source, destination, integer image displacement)`` key. The original PotNet
edge builder can emit duplicate columns for an identical physical directed
bond; we deterministically choose the first column without changing that graph.
"""

import numpy as np
from torch_geometric.data import Data

try:
    from .geometry import _prepare_neighbors
except ImportError:
    from geometry import _prepare_neighbors


BOND_INDEX_KEYS = frozenset({
    "triplet_bond_index", "triplet_reverse_bond_index",
    "quadruplet_bond_index", "quadruplet_reverse_bond_index",
    "bond_representative_index",
})


class BondContextData(Data):
    """Batch bond references by local edge count, not unit-cell node count."""

    def __inc__(self, key, value, *args, **kwargs):
        if key in BOND_INDEX_KEYS:
            return self.edge_index.size(1)
        return super().__inc__(key, value, *args, **kwargs)

    def __cat_dim__(self, key, value, *args, **kwargs):
        if key == "bond_representative_index":
            return 0
        if key in BOND_INDEX_KEYS:
            return 1
        return super().__cat_dim__(key, value, *args, **kwargs)


def build_bond_mapping(edge_index, edge_vec, cart_coords, lattice, geometry):
    """Map final centered stars to their exact directed and reverse local edges.

    ``edge_vec`` must be the original float64 build vectors, not the float32
    stored graph copy. We validate/reconstruct periodic shifts using the same
    coordinate/lattice convention and tolerance as final ``_prepare_neighbors``.
    A missing direction is an error even if the geometric helper synthesized
    that direction internally. There is no node-only/distance-only fallback.
    """
    indices = np.asarray(edge_index)
    vectors = np.asarray(edge_vec, dtype=np.float64)
    coords = np.asarray(cart_coords, dtype=np.float64)
    cell = np.asarray(lattice, dtype=np.float64)
    _prepare_neighbors(indices, vectors, coords, cell)
    raw_vectors = coords[indices[1]] - coords[indices[0]]
    shifts = np.rint((vectors - raw_vectors) @ np.linalg.inv(cell)).astype(np.int64)
    edge_columns = {}
    for column, (nodes, shift) in enumerate(zip(indices.T, shifts)):
        key = (int(nodes[0]), int(nodes[1]), tuple(map(int, shift)))
        edge_columns.setdefault(key, column)

    # Local HGPNet duplicate columns remain intact. Downstream bond correction
    # can be broadcast to every identical column through these representatives.
    result = {"bond_representative_index": np.asarray([
        edge_columns[(int(nodes[0]), int(nodes[1]), tuple(map(int, shift)))]
        for nodes, shift in zip(indices.T, shifts)
    ], dtype=np.int64)}
    for group, arity in (("triplet", 3), ("quadruplet", 4)):
        stars = np.asarray(geometry[group + "_index"])
        images = np.asarray(geometry[group + "_shifts"])
        if stars.ndim != 2 or stars.shape[0] != arity:
            raise ValueError(f"{group}_index must have shape [{arity}, H]")
        if images.shape != (stars.shape[1], arity, 3):
            raise ValueError(f"{group}_shifts must have shape [H, {arity}, 3]")
        if not all(np.issubdtype(array.dtype, np.integer) for array in (stars, images)):
            raise ValueError("Star node IDs and periodic shifts must be integer arrays")
        if stars.size and (stars.min() < 0 or stars.max() >= len(coords)):
            raise ValueError("Star contains an out-of-range atom index")
        outgoing = np.empty((arity - 1, stars.shape[1]), dtype=np.int64)
        incoming = np.empty_like(outgoing)
        for hyperedge, (nodes, image) in enumerate(zip(stars.T, images)):
            center = int(nodes[0])
            for arm in range(arity - 1):
                neighbor = int(nodes[arm + 1])
                relative_image = image[arm + 1] - image[0]
                forward_key = (center, neighbor, tuple(map(int, relative_image)))
                reverse_key = (neighbor, center, tuple(map(int, -relative_image)))
                try:
                    outgoing[arm, hyperedge] = edge_columns[forward_key]
                    incoming[arm, hyperedge] = edge_columns[reverse_key]
                except KeyError as error:
                    raise ValueError(
                        f"Missing image-resolved local bond for {group} "
                        f"hyperedge={hyperedge}, arm={arm}: {error.args[0]}"
                    ) from error
        result[group + "_bond_index"] = outgoing
        result[group + "_reverse_bond_index"] = incoming
    return result
