"""Essential geometry invariance and periodic-image checks."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from geometry import build_hyperedges
from bond_geometry import build_bond_mapping


def graph(coords, pairs, lattice=None):
    coords = np.asarray(coords, dtype=float).reshape(-1, 3)
    edges = np.asarray(pairs, dtype=np.int64).reshape(-1, 2).T
    vectors = coords[edges[1]] - coords[edges[0]]
    cell = np.eye(3) * 20 if lattice is None else np.asarray(lattice, dtype=float)
    return edges, vectors, coords, cell


def canonical_records(result, group, remap=None):
    """Canonicalize only neighbor roles, never the distinguished center."""
    records = {}
    pairs = ((0, 1), (0, 2), (1, 2))
    pair_position = {pair: index for index, pair in enumerate(pairs)}
    for indices, shifts, attr in zip(
        result[group + "_index"].T, result[group + "_shifts"], result[group + "_attr"],
    ):
        if remap is not None:
            indices = remap[indices]
        vertices = [(int(i), tuple(map(int, s))) for i, s in zip(indices, shifts)]
        order = sorted(range(len(vertices) - 1), key=lambda j: vertices[j + 1])
        key = (vertices[0],) + tuple(vertices[j + 1] for j in order)
        if group == "triplet":
            value = np.asarray([attr[0], *(attr[1 + j] for j in order)])
        else:
            angles = [attr[pair_position[tuple(sorted((order[a], order[b])))]]
                      for a, b in pairs]
            value = np.asarray(angles + [attr[3 + j] for j in order])
        if key in records:
            raise AssertionError("Duplicate physical hyperedge")
        records[key] = value
    return records


class GeometryTests(unittest.TestCase):
    def assert_same_geometry(self, left, right, remap=None):
        for group in ("triplet", "quadruplet"):
            first = canonical_records(left, group)
            second = canonical_records(right, group, remap)
            self.assertEqual(set(first), set(second))
            for key in first:
                np.testing.assert_allclose(first[key], second[key], atol=1e-12)

    def test_rotation_translation_and_atom_relabeling(self):
        args = graph(
            [[0, 1, 0], [0, 0, 0], [1, 0, 0], [1, .6, .8], [0, 0, 1.4]],
            [(0, 1), (1, 2), (2, 3), (1, 4)],
        )
        edge, vector, coords, cell = args
        original = build_hyperedges(*args)
        rotation, _ = np.linalg.qr(np.random.default_rng(42).normal(size=(3, 3)))
        moved = build_hyperedges(
            edge, vector @ rotation, coords @ rotation + [4, -9, 7], cell @ rotation,
        )
        self.assert_same_geometry(original, moved)
        new_to_old = np.array([3, 1, 4, 0, 2])
        permutation = np.array([3, 0, 2, 1])
        relabeled = build_hyperedges(
            np.argsort(new_to_old)[edge[:, permutation]], vector[permutation],
            coords[new_to_old], cell,
        )
        self.assert_same_geometry(original, relabeled, new_to_old)

    def test_one_atom_periodic_cell_retains_image_vertices(self):
        vectors = np.concatenate([np.eye(3), -np.eye(3)])
        edge = np.zeros((2, 6), dtype=np.int64)
        result = build_hyperedges(edge, vectors, np.zeros((1, 3)), np.eye(3))
        self.assertEqual(result["triplet_index"].shape, (3, 15))
        self.assertEqual(result["quadruplet_index"].shape, (4, 8))
        self.assertTrue((result["triplet_index"] == 0).all())
        self.assertTrue((result["quadruplet_index"] == 0).all())
        self.assertTrue((result["triplet_shifts"][:, 0] == 0).all())
        self.assertTrue((result["quadruplet_shifts"][:, 0] == 0).all())
        self.assertTrue(np.any(result["quadruplet_shifts"] != 0))
        self.assertEqual(np.count_nonzero(np.isclose(result["triplet_attr"][:, 0], np.pi)), 3)
        reflected = build_hyperedges(
            edge[:, ::-1], vectors[::-1] * [-1, 1, 1], np.zeros((1, 3)),
            np.eye(3) * [-1, 1, 1],
        )
        # Reflection changes image coordinate labels, so compare invariant features.
        for group in ("triplet", "quadruplet"):
            np.testing.assert_allclose(
                np.sort(result[group + "_attr"], axis=0),
                np.sort(reflected[group + "_attr"], axis=0), atol=1e-12,
            )
        mapping = build_bond_mapping(edge, vectors, np.zeros((1, 3)), np.eye(3), result)
        for group in ("triplet", "quadruplet"):
            center = result[group + "_shifts"][:, :1]
            for suffix, sign in (("_bond_index", 1), ("_reverse_bond_index", -1)):
                indices = mapping[group + suffix].T
                np.testing.assert_array_equal(
                    vectors[indices], sign * (result[group + "_shifts"][:, 1:] - center),
                )


if __name__ == "__main__":
    unittest.main()
