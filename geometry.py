"""Bounded, image-resolved high-order hyperedges for periodic crystals.

This module needs only NumPy.  ``edge_vec`` points from the source atom to the
destination *image*, and lattice vectors are rows.  Vertices in a hyperedge may
repeat a unit-cell atom index; their integer image shifts distinguish them.

Polyhedron selection uses normalized directions through rotation-invariant
supporting-plane and cyclic-adjacency tests. Atom indices never determine
geometric priority. Formal final ``include_boundary_shell`` selection retains a
whole score shell crossing a nominal cap; the generic strict-shell helper
remains for invariance regression tests. A neighbor safety limit fails
explicitly before materializing combinatorial hyperedges.
"""

from dataclasses import dataclass
from itertools import combinations, permutations, product
from numbers import Integral, Real

import numpy as np


@dataclass(frozen=True)
class GeometryConfig:
    representation: str = "centered"
    # Unused scalar fields are retained so saved final configs still decode;
    # their retired environment/path/set implementations have been removed.
    environment_cutoff: float = 2.0
    environment_max_neighbors: int = 16
    angle_cutoff: float = 2.0
    angle_max_neighbors: int = 8
    max_angles_per_atom: int = 32
    dihedral_cutoff: float = 2.0
    dihedral_max_neighbors: int = 4
    max_dihedrals_per_bond: int = 16
    max_triangles_per_atom: int = 32
    max_tetrahedra_per_bond: int = 16
    four_body_cutoff: float = 2.0
    four_body_max_neighbors: int = 6
    max_four_body_per_atom: int = 32
    four_body_selection: str = "polyhedron"
    four_body_planar_fallback: str = "cyclic"
    four_body_diversity: str = "farthest_point"
    tie_tolerance: float = 1e-7
    collinear_tolerance: float = 1e-7
    cap_policy: str = "include_boundary_shell"
    max_shell_neighbors: int = 32
    # Inert compatibility scalars remain in old final serialized configurations.
    neighbor_source: str = "local_edges"
    direction_tolerance: float = 1e-5
    diversity_tolerance: float = 1e-5
    # Image-resolved local bond links are part of the final model.
    bond_context: bool = True

    def __post_init__(self):
        if self.representation != "centered":
            raise ValueError("Only centered final representation is supported")
        if self.four_body_selection != "polyhedron":
            raise ValueError("final requires four_body_selection=polyhedron")
        if self.four_body_planar_fallback not in {"all", "cyclic"}:
            raise ValueError("four_body_planar_fallback must be all or cyclic")
        if self.four_body_diversity != "farthest_point":
            raise ValueError("final requires four_body_diversity=farthest_point")
        if self.neighbor_source != "local_edges":
            raise ValueError("final requires neighbor_source=local_edges")
        if not isinstance(self.bond_context, bool):
            raise ValueError("bond_context must be a boolean")
        if self.cap_policy not in {"strict", "include_boundary_shell"}:
            raise ValueError("cap_policy must be strict or include_boundary_shell")
        if (
            isinstance(self.max_shell_neighbors, bool)
            or not isinstance(self.max_shell_neighbors, Integral)
            or self.max_shell_neighbors < 1
        ):
            raise ValueError("max_shell_neighbors must be a positive integer")
        for name in (
            "environment_cutoff", "angle_cutoff", "dihedral_cutoff",
            "four_body_cutoff", "tie_tolerance",
            "collinear_tolerance",
            "direction_tolerance", "diversity_tolerance",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Real):
                raise ValueError(f"{name} must be a finite positive number")
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be a finite positive number")
        if self.collinear_tolerance >= 1:
            raise ValueError("collinear_tolerance must be less than 1")
        for name in (
            "environment_max_neighbors", "angle_max_neighbors", "max_angles_per_atom",
            "dihedral_max_neighbors", "max_dihedrals_per_bond",
            "max_triangles_per_atom", "max_tetrahedra_per_bond",
            "four_body_max_neighbors", "max_four_body_per_atom",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
                raise ValueError(f"{name} must be a nonnegative integer")


def _neg(shift):
    return tuple(-value for value in shift)


def _bounded(records, cap, tolerance, score, cap_policy="strict"):
    """Select whole score shells, optionally including the boundary shell."""
    if cap_policy not in {"strict", "include_boundary_shell"}:
        raise ValueError("Unknown cap_policy")
    if cap == 0:
        return []
    ordered = sorted(records, key=score)
    if len(ordered) <= cap:
        return ordered
    end = 0
    while end < len(ordered):
        start = end
        shell_start = score(ordered[start])
        end += 1
        while end < len(ordered) and score(ordered[end]) - shell_start <= tolerance:
            end += 1
        if end >= cap and cap_policy == "include_boundary_shell":
            return ordered[:end]
        if end > cap:
            return ordered[:start]
    return ordered


def _prepare_neighbors(edge_index, edge_vec, cart_coords, lattice):
    indices = np.asarray(edge_index)
    vectors = np.asarray(edge_vec, dtype=np.float64)
    coords = np.asarray(cart_coords, dtype=np.float64)
    cell = np.asarray(lattice, dtype=np.float64)
    if indices.ndim != 2 or indices.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, E]")
    if not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("edge_index must contain integer atom indices")
    if vectors.shape != (indices.shape[1], 3):
        raise ValueError("edge_vec must have shape [E, 3]")
    if coords.ndim != 2 or coords.shape[1] != 3:
        raise ValueError("cart_coords must have shape [N, 3]")
    if cell.shape != (3, 3):
        raise ValueError("lattice must have shape [3, 3]")
    if not all(np.isfinite(array).all() for array in (vectors, coords, cell)):
        raise ValueError("coordinates, edge vectors, and lattice must be finite")
    if indices.size and (indices.min() < 0 or indices.max() >= len(coords)):
        raise ValueError("edge_index contains an out-of-range atom index")
    try:
        inverse = np.linalg.inv(cell)
    except np.linalg.LinAlgError as error:
        raise ValueError("lattice must be invertible") from error
    if not np.isfinite(inverse).all():
        raise ValueError("lattice inverse must be finite")

    raw_vectors = coords[indices[1]] - coords[indices[0]]
    fractional_shifts = (vectors - raw_vectors) @ inverse
    rounded_shifts = np.rint(fractional_shifts)
    if np.any(np.abs(rounded_shifts) >= np.iinfo(np.int64).max):
        raise ValueError("periodic image shifts exceed int64 range")
    shifts = rounded_shifts.astype(np.int64)
    reconstructed = raw_vectors + shifts @ cell
    # Historical JARVIS coordinates/lattices are rounded independently; image
    # displacements can consequently differ by a few 1e-5 Angstrom.
    if not np.allclose(reconstructed, vectors, rtol=1e-6, atol=1e-4):
        raise ValueError("edge_vec is inconsistent with coordinates and lattice images")

    neighbors = [dict() for _ in coords]
    for column, vector, image in zip(indices.T, reconstructed, shifts):
        source, target = map(int, column)
        length = float(np.linalg.norm(vector))
        if length <= 1e-12:
            continue
        shift = tuple(map(int, image))
        neighbors[source][(target, shift)] = (vector, length)
        neighbors[target][(source, _neg(shift))] = (-vector, length)
    return neighbors


def _limited_neighbors(
    neighbors, cutoff, cap, tolerance, cap_policy="strict", max_shell_neighbors=None,
):
    limited = []
    for outgoing in neighbors:
        candidates = [
            (target, shift, vector, length)
            for (target, shift), (vector, length) in outgoing.items()
            if length <= cutoff + tolerance
        ]
        selected = _bounded(
            candidates, cap, tolerance, lambda item: item[3], cap_policy,
        )
        if (
            cap_policy == "include_boundary_shell"
            and max_shell_neighbors is not None
            and len(selected) > max_shell_neighbors
        ):
            raise ValueError(
                "Centered boundary-shell selection exceeds max_shell_neighbors: "
                f"center={len(limited)}, selected={len(selected)}, "
                f"limit={max_shell_neighbors}. Increase the explicit safety limit "
                "only after checking hyperedge counts and memory requirements."
            )
        limited.append(selected)
    return limited


def _stable_angle(left, right):
    """Angle in [0, pi], using atan2 as in the Local Angle model."""
    cross = float(np.linalg.norm(np.cross(left, right)))
    dot = float(np.dot(left, right))
    return float(np.arctan2(cross, dot))


def _records_to_arrays(records, name, arity, width):
    return {
        f"{name}_index": np.asarray(
            [item[1] for item in records], dtype=np.int64,
        ).reshape(-1, arity).T.copy(),
        f"{name}_shifts": np.asarray(
            [item[2] for item in records], dtype=np.int64,
        ).reshape(-1, arity, 3),
        f"{name}_attr": np.asarray(
            [item[3] for item in records], dtype=np.float64,
        ).reshape(-1, width),
    }


def _centered_neighbors(outgoing):
    """Order a center's image-resolved neighbors without using directions."""
    return sorted(outgoing, key=lambda item: (item[0], item[1]))


def _planar_direction_triplets(directions, tolerance):
    """Return cyclic triples on a planar coordination polygon."""
    if len(directions) < 3:
        return []
    _, singular, basis = np.linalg.svd(directions, full_matrices=False)
    rank_tolerance = tolerance * max(float(singular[0]), 1.0)
    if np.count_nonzero(singular > rank_tolerance) < 2:
        return []
    projected = directions @ basis[:2].T
    angles = np.arctan2(projected[:, 1], projected[:, 0])
    order = np.argsort(angles, kind="stable")

    groups = []
    for position in order:
        if not groups or np.linalg.norm(
            directions[position] - directions[groups[-1][0]]
        ) > tolerance:
            groups.append([int(position)])
        else:
            groups[-1].append(int(position))
    if len(groups) > 1 and np.linalg.norm(
        directions[groups[0][0]] - directions[groups[-1][0]]
    ) <= tolerance:
        groups[0] = groups[-1] + groups[0]
        groups.pop()
    if len(groups) < 3:
        return []

    triplets = set()
    for start in range(len(groups)):
        consecutive = [groups[(start + offset) % len(groups)] for offset in range(3)]
        for selected in product(*consecutive):
            if len(set(selected)) == 3:
                triplets.add(tuple(sorted(selected)))
    return sorted(triplets)


def _polyhedron_direction_triplets(outgoing, tolerance, planar_fallback):
    """Select faces of the neighbors' spherical coordination polyhedron."""
    if len(outgoing) < 3:
        return []
    directions = np.asarray([item[2] / item[3] for item in outgoing])
    centered = directions - directions.mean(axis=0, keepdims=True)
    singular = np.linalg.svd(centered, compute_uv=False)
    rank_tolerance = tolerance * max(float(singular[0]), 1.0)
    affine_rank = int(np.count_nonzero(singular > rank_tolerance))
    if affine_rank < 3:
        if planar_fallback == "all":
            return list(combinations(range(len(outgoing)), 3))
        return _planar_direction_triplets(directions, tolerance)

    faces = []
    for triplet in combinations(range(len(outgoing)), 3):
        first, second, third = (directions[index] for index in triplet)
        normal = np.cross(second - first, third - first)
        magnitude = float(np.linalg.norm(normal))
        if magnitude <= tolerance:
            continue
        signed = (directions - first) @ (normal / magnitude)
        if signed.max() <= tolerance or signed.min() >= -tolerance:
            faces.append(triplet)
    return faces


def _canonical_four_body_descriptor(attributes, cutoff):
    """Canonical six-value geometry descriptor under all neighbor permutations."""
    pair_index = {(0, 1): 0, (0, 2): 1, (1, 2): 2}
    candidates = []
    for order in permutations(range(3)):
        lengths = [attributes[3 + index] / cutoff for index in order]
        angles = [
            attributes[pair_index[tuple(sorted((order[left], order[right])))]]
            / np.pi
            for left, right in ((0, 1), (0, 2), (1, 2))
        ]
        candidates.append(tuple(lengths + angles))
    return np.asarray(min(candidates), dtype=np.float64)


def _diverse_four_body_records(records, cap, tolerance, cutoff, cap_policy="strict"):
    """Bound records by invariant farthest-point coverage without splitting ties."""
    if cap_policy not in {"strict", "include_boundary_shell"}:
        raise ValueError("Unknown cap_policy")
    if cap == 0:
        return []
    if len(records) <= cap:
        return records
    descriptors = [
        _canonical_four_body_descriptor(record[3], cutoff) for record in records
    ]
    nearest_score = min(record[4] for record in records)
    selected = {
        index for index, record in enumerate(records)
        if record[4] - nearest_score <= tolerance
    }
    if len(selected) > cap:
        if cap_policy == "include_boundary_shell":
            return [record for index, record in enumerate(records) if index in selected]
        return []

    while len(selected) < cap:
        remaining = [index for index in range(len(records)) if index not in selected]
        coverage = {
            index: min(
                float(np.linalg.norm(descriptors[index] - descriptors[chosen]))
                for chosen in selected
            )
            for index in remaining
        }
        farthest = max(coverage.values())
        if farthest <= tolerance:
            break
        shell = {
            index for index, distance in coverage.items()
            if farthest - distance <= tolerance
        }
        if len(selected) + len(shell) > cap:
            if cap_policy == "include_boundary_shell":
                selected.update(shell)
            break
        selected.update(shell)
    return [record for index, record in enumerate(records) if index in selected]


def build_centered_hyperedges(edge_index, edge_vec, cart_coords, lattice, config):
    """Build center-anchored three- and four-body star hyperedges.

    ``triplet_index`` is ordered as ``(center, neighbor_1, neighbor_2)`` and
    stores ``(theta_12, distance_1, distance_2)``. ``quadruplet_index`` is
    ordered as ``(center, neighbor_1, neighbor_2, neighbor_3)`` and stores the
    three center angles followed by the three center-neighbor distances:
    ``(theta_12, theta_13, theta_23, distance_1, distance_2, distance_3)``.

    Neighbor order is only a storage convention.  The final encoder shares its
    neighbor parameters and is equivariant to a consistent neighbor
    permutation, while the first incidence always retains the center role.
    """
    coords = np.asarray(cart_coords, dtype=np.float64)
    cell = np.asarray(lattice, dtype=np.float64)
    neighbors = _prepare_neighbors(edge_index, edge_vec, coords, cell)
    zero = (0, 0, 0)

    triplet_neighbors = _limited_neighbors(
        neighbors, config.angle_cutoff, config.angle_max_neighbors,
        config.tie_tolerance, config.cap_policy, config.max_shell_neighbors,
    )
    triplets = []
    for center, outgoing in enumerate(triplet_neighbors):
        candidates = []
        for left, right in combinations(_centered_neighbors(outgoing), 2):
            neighbor_data = sorted((left, right), key=lambda item: (item[0], item[1]))
            first, second = neighbor_data
            key = (
                (center, zero),
                (first[0], first[1]),
                (second[0], second[1]),
            )
            indices = (center, first[0], second[0])
            shifts = (zero, first[1], second[1])
            attributes = (
                _stable_angle(first[2], second[2]), first[3], second[3],
            )
            candidates.append((key, indices, shifts, attributes, first[3] + second[3]))
        triplets.extend(_bounded(
            candidates, config.max_triangles_per_atom, config.tie_tolerance,
            lambda item: item[4], config.cap_policy,
        ))

    four_body_neighbors = _limited_neighbors(
        neighbors, config.four_body_cutoff, config.four_body_max_neighbors,
        config.tie_tolerance, config.cap_policy, config.max_shell_neighbors,
    )
    quadruplets = []
    neighbor_pairs = ((0, 1), (0, 2), (1, 2))
    for center, outgoing in enumerate(four_body_neighbors):
        candidates = []
        ordered_neighbors = _centered_neighbors(outgoing)
        selected_positions = _polyhedron_direction_triplets(
            ordered_neighbors,
            max(config.tie_tolerance, config.collinear_tolerance),
            config.four_body_planar_fallback,
        )
        neighbor_sets = (
            tuple(ordered_neighbors[position] for position in positions)
            for positions in selected_positions
        )
        for selected in neighbor_sets:
            selected = tuple(sorted(selected, key=lambda item: (item[0], item[1])))
            key = ((center, zero),) + tuple((item[0], item[1]) for item in selected)
            indices = (center,) + tuple(item[0] for item in selected)
            shifts = (zero,) + tuple(item[1] for item in selected)
            angles = tuple(
                _stable_angle(selected[first][2], selected[second][2])
                for first, second in neighbor_pairs
            )
            lengths = tuple(item[3] for item in selected)
            candidates.append((key, indices, shifts, angles + lengths, sum(lengths)))
        selected_records = _diverse_four_body_records(
            candidates, config.max_four_body_per_atom,
            config.tie_tolerance, config.four_body_cutoff, config.cap_policy,
        )
        quadruplets.extend(selected_records)

    triplet_records = sorted(triplets, key=lambda item: item[0])
    quadruplet_records = sorted(quadruplets, key=lambda item: item[0])
    result = _records_to_arrays(triplet_records, "triplet", 3, 3)
    result.update(_records_to_arrays(quadruplet_records, "quadruplet", 4, 6))
    return result


def build_hyperedges(edge_index, edge_vec, cart_coords, lattice, config=None):
    """Return final center-first star incidences and invariant attributes.

    Triplets contain (center, neighbor_1, neighbor_2) and (theta12,d1,d2).
    Quadruplets contain (center, neighbor_1, neighbor_2, neighbor_3) and
    (theta12,theta13,theta23,d1,d2,d3). Integer image shifts distinguish
    repeated cell-atom IDs. Arrays, tie handling and geometric ordering retain
    the exact conventions used by completed final seed123 experiments.
    """
    if config is None:
        config = GeometryConfig()
    if not isinstance(config, GeometryConfig):
        raise TypeError("config must be a GeometryConfig instance")
    return build_centered_hyperedges(
        edge_index, edge_vec, cart_coords, lattice, config,
    )
