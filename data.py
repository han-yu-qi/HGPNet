"""Reproducible HGPNet data loading with periodic local hyperedges.

By default only this project's output directory is written. An explicitly
configured, private preprocessing_root may store graph/processed caches;
raw acquisition, IDs and manifests remain in the formal output directory.
An explicit cache_policy="memory" keeps graphs only in RAM and never creates
graph/processed disk caches; formal metadata is still persisted.
Downloads are live JARVIS
snapshots unless a versioned local JSON file is supplied.  Infinite potentials
use the original PotNet Ewald implementation; they never fall back to a finite
neighbor sum when the optional native extension is unavailable.
"""

from concurrent.futures import ThreadPoolExecutor
from collections import Counter, defaultdict
from dataclasses import asdict, is_dataclass
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import tempfile
import time
import warnings
import zipfile

import numpy as np
import torch
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader


from compatibility import (CACHE_SCHEMA, CENTERED_POLYHEDRON_CACHE_SCHEMA,
                           BOND_CONTEXT_CACHE_SCHEMA, PREPROCESSING_OWNER_SCHEMA)
SPLIT_KEYS = ("id_train", "id_val", "id_test")
DEFAULT_FUNCS = ("zeta", "zeta", "exp")
DEFAULT_PARAMS = (0.5, 3.0, 3.0)

# Original PotNet charge-map groups, in atomic-number order (Z=1..108).
_GROUPS = (
    0, 1, 2, 3, 0, 0, 0, 0, 5, 1, 2, 3, 6, 4, 0, 0, 5, 1, 2, 3,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 6, 4, 4, 0, 5, 1, 2, 3,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 4, 4, 5, 1, 2, 3,
    8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 6, 4, 5, 1, 2, 3,
    9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9, 9,
    7, 7, 7, 7, 7,
)


def _canonize_edge(src_id, dst_id, src_image, dst_image):
    """Canonical periodic edge helper copied from the JARVIS HGPNet path."""
    if src_id > dst_id:
        src_id, dst_id = dst_id, src_id
        src_image, dst_image = dst_image, src_image
    if tuple(src_image) != (0, 0, 0):
        shift = src_image
        src_image = tuple(np.subtract(src_image, shift))
        dst_image = tuple(np.subtract(dst_image, shift))
    return src_id, dst_id, tuple(src_image), tuple(dst_image)


def _nearest_neighbor_edges(atoms, cutoff=8.0, max_neighbors=12, use_canonize=False,
                            shell_tolerance=0.0):
    """Original PotNet/JARVIS k-neighbor-shell construction without importing DGL."""
    all_neighbors = atoms.get_all_neighbors(r=cutoff)
    if len(all_neighbors) == 0 or any(len(neighbors) == 0 for neighbors in all_neighbors):
        expanded = max(2.0 * cutoff, atoms.lattice.a, atoms.lattice.b, atoms.lattice.c)
        return _nearest_neighbor_edges(atoms, expanded, max_neighbors, use_canonize, shell_tolerance)
    if min(len(neighbors) for neighbors in all_neighbors) < max_neighbors:
        expanded = max(2.0 * cutoff, atoms.lattice.a, atoms.lattice.b, atoms.lattice.c)
        return _nearest_neighbor_edges(atoms, expanded, max_neighbors, use_canonize, shell_tolerance)
    edges = defaultdict(set)
    for site_index, neighbors in enumerate(all_neighbors):
        neighbors = sorted(neighbors, key=lambda item: item[2])
        distances = np.asarray([item[2] for item in neighbors])
        shell_distance = distances[max_neighbors - 1]
        for neighbor in (item for item in neighbors if item[2] <= shell_distance + shell_tolerance):
            destination, image = neighbor[1], tuple(neighbor[3])
            if use_canonize:
                src, dst, _, image = _canonize_edge(
                    site_index, destination, (0, 0, 0), image
                )
                edges[(src, dst)].add(image)
            else:
                edges[(site_index, destination)].add(image)
    return edges


def _build_undirected_edgedata(atoms, edges):
    """Create both directions and retain the periodic image displacement."""
    source, destination, vectors = [], [], []
    fractions = atoms.frac_coords
    for (src, dst), images in edges.items():
        for image in images:
            fractional = fractions[dst] + image - fractions[src]
            # Preserve the historical JARVIS lattice rounding convention used
            # by every completed final seed123 graph.
            displacement = atoms.lattice.cart_coords(fractional)
            source.extend((src, dst))
            destination.extend((dst, src))
            vectors.extend((displacement, -displacement))
    return (
        torch.tensor(source, dtype=torch.long),
        torch.tensor(destination, dtype=torch.long),
        # Keep image vectors in float64 until periodic shifts are reconstructed;
        # the stored graph edge features are converted to float32 below.
        torch.tensor(np.asarray(vectors), dtype=torch.float64),
    )


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return asdict(value)
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def _digest(value):
    # allow_nan=True also permits hashing a source snapshot containing missing
    # NaN targets, before the target-specific filtering step.
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         default=_json_default, allow_nan=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def _output_path(root, path, default):
    root = Path(root or ".").resolve()
    candidate = Path(path or default)
    candidate = (root / candidate).resolve() if not candidate.is_absolute() else candidate.resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"Output path must be inside output_dir {root}: {candidate}")
    candidate.mkdir(parents=True, exist_ok=True)
    return candidate


def _external_preprocessing_path(value):
    """Validate an explicit private cache root without creating directories."""
    if value is None or not str(value).strip():
        raise ValueError("preprocessing_root must be an explicit absolute non-root path")
    candidate = Path(value)
    if not candidate.is_absolute():
        raise ValueError("preprocessing_root must be an explicit absolute non-root path")
    # Mount points (including FUSE) are allowed. Symbolic-link indirection is
    # rejected; callers must explicitly authorize the resolved private path.
    if any(part.is_symlink() for part in (candidate, *candidate.parents)):
        raise ValueError("preprocessing_root must not contain symbolic links")
    resolved = candidate.resolve()
    if resolved == Path(resolved.anchor):
        raise ValueError("preprocessing_root must be an explicit absolute non-root path")
    if resolved.exists() and not resolved.is_dir():
        raise ValueError("preprocessing_root must be a directory path")
    return resolved


def _claim_preprocessing_root(path, formal_root, dataset, target, source):
    """Bind external caches to one formal run/target/snapshot, never a pool."""
    owner = {
        "schema": PREPROCESSING_OWNER_SCHEMA,
        "output_dir": str(formal_root), "dataset": dataset, "target": target,
        "source_records_sha256": source["records_sha256"],
    }
    snapshot_hash = source.get("file_sha256", source.get("archive_sha256"))
    if snapshot_hash is not None:
        owner["source_file_sha256"] = snapshot_hash
    owner_file = path / "preprocessing_owner.json"
    if owner_file.is_symlink():
        raise ValueError("preprocessing owner metadata must not be a symbolic link")
    if owner_file.is_file():
        with owner_file.open(encoding="utf-8") as handle:
            if json.load(handle) != owner:
                raise ValueError("preprocessing_root already belongs to a different run, target or snapshot")
    else:
        # Do not adopt an unowned existing cache directory. Ownership must be
        # established before this run first materializes graph/processed files.
        if path.exists() and any(path.iterdir()):
            raise ValueError("preprocessing_root is nonempty without owner metadata")
        path.mkdir(parents=True, exist_ok=True)
        _save_json(owner_file, owner)


def _save_json(path, payload):
    path = Path(path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, ensure_ascii=False, indent=2, default=_json_default)
        handle.write("\n")
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _save_torch(path, payload):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        torch.save(payload, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _geometry_options(config):
    if config is None:
        return None
    config = asdict(config) if is_dataclass(config) else dict(config)
    if not config.pop("enabled", True):
        return None
    try:
        from .geometry import GeometryConfig
    except ImportError:
        from geometry import GeometryConfig
    parsed = asdict(GeometryConfig(**config))
    centered = {
        key: parsed[key] for key in (
            "representation", "angle_cutoff", "angle_max_neighbors",
            "max_triangles_per_atom", "four_body_cutoff",
            "four_body_max_neighbors", "max_four_body_per_atom",
            "tie_tolerance",
        )
    }
    centered.update({
        key: parsed[key] for key in (
            "four_body_selection", "four_body_planar_fallback",
            "four_body_diversity", "collinear_tolerance",
        )
    })
    # Keep every legacy strict/default cache key byte-for-byte compatible.  The
    # opt-in soft policy changes topology and must never share those old keys.
    if parsed["cap_policy"] != "strict":
        centered.update({
            "cap_policy": parsed["cap_policy"],
            "max_shell_neighbors": parsed["max_shell_neighbors"],
        })
    elif parsed["max_shell_neighbors"] != 32:
        centered["max_shell_neighbors"] = parsed["max_shell_neighbors"]
    if parsed["bond_context"]:
        centered["bond_context"] = True
    return centered


def _graph_options(atom_features, euclidean, cutoff, max_neighbors, infinite_funcs,
                   infinite_params, R, geometry_config, potential_backend,
                   cell_representation="original", cell_symprec=1e-5, cell_site_tolerance=1e-6):
    if cutoff <= 0 or max_neighbors < 1:
        raise ValueError("cutoff and max_neighbors must be positive")
    if R < 1 or int(R) != R:
        raise ValueError("R must be a positive integer")
    funcs = list(DEFAULT_FUNCS if infinite_funcs is None else infinite_funcs)
    params = list(DEFAULT_PARAMS if infinite_params is None else infinite_params)
    if not euclidean and (len(funcs) != 3 or len(params) != 3):
        raise ValueError("HGPNet requires three infinite potential functions and parameters")
    if any(func not in {"zeta", "exp"} for func in funcs):
        raise ValueError("Supported infinite potential functions are zeta and exp")
    if not all(np.isfinite(value) and value > 0 for value in params):
        raise ValueError("Infinite potential parameters must be finite and positive")
    if potential_backend not in {"native", "reference"}:
        raise ValueError("potential_backend must be native or reference")
    geometry = _geometry_options(geometry_config)
    # The non-hypergraph sentinel remains for loader bookkeeping tests and
    # reading preserved HGPNet manifests; no baseline training entry is kept.
    schema = CACHE_SCHEMA if geometry is None else CENTERED_POLYHEDRON_CACHE_SCHEMA
    result = {
        "schema": schema, "atom_features": atom_features,
        "euclidean": bool(euclidean), "cutoff": float(cutoff),
        "max_neighbors": int(max_neighbors), "infinite_funcs": funcs,
        "infinite_params": params, "R": int(R),
        "geometry": geometry,
        "potential_backend": potential_backend,
        "jarvis_tools_version": importlib.metadata.version("jarvis-tools"),
    }
    if cell_representation != "original":
        raise ValueError("final requires original cell_representation (original final convention)")
    if geometry and geometry.get("bond_context", False):
        result["schema"] = BOND_CONTEXT_CACHE_SCHEMA
    return result


def _infinite_features(coords, lattice, options):
    """Lazily import the original Ewald backend, only for uncached graphs."""
    os.environ["POTNET_BESSEL_BACKEND"] = options["potential_backend"]
    module_name = f"{__package__}.algorithm" if __package__ else "algorithm"
    try:
        algorithm = importlib.import_module(module_name)
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "HGPNet infinite potentials require the original Bessel/GSL backend. "
            "Build this project's native extension, or explicitly select "
            "potential_backend: reference for small validation runs. "
            "No finite-distance approximation is substituted."
        ) from exc
    backend = getattr(algorithm, "BESSEL_BACKEND", "native")
    if backend != options["potential_backend"]:
        raise RuntimeError("Potential backend already loaded with a different setting; restart Python")
    count = len(coords)
    source = np.repeat(np.arange(count), count)
    destination = np.tile(np.arange(count), count)
    # Keep exactly the displacement convention of original PotNet.
    vectors = coords[source] - coords[destination]
    features = np.stack([
        getattr(algorithm, name)(vectors, lattice, param=param, R=options["R"])
        for name, param in zip(options["infinite_funcs"], options["infinite_params"])
    ], axis=1)
    if not np.isfinite(features).all():
        raise ValueError("Infinite-potential backend produced nonfinite values")
    return np.stack((source, destination)), features


def _build_graph(atoms_dict, options):
    from jarvis.core.atoms import Atoms
    from jarvis.core.specie import get_node_attributes

    # Historical JARVIS snapshots include ``props`` while compact local JSON
    # files often omit it.  The field does not affect graph construction.
    atoms = Atoms(
        lattice_mat=atoms_dict["lattice_mat"], coords=atoms_dict["coords"],
        elements=atoms_dict["elements"], props=atoms_dict.get("props"),
        cartesian=atoms_dict.get("cartesian", False),
    )
    lattice = np.asarray(atoms.lattice_mat, dtype=np.float64)
    coords = np.asarray(atoms.cart_coords, dtype=np.float64)
    if not len(coords) or not np.isfinite(coords).all() or not np.isfinite(lattice).all():
        raise ValueError("Structure must contain finite coordinates and a valid lattice")
    if abs(np.linalg.det(lattice)) < 1e-12:
        raise ValueError("Singular crystal lattice")
    atom_numbers = np.asarray([
        get_node_attributes(element, atom_features="atomic_number")[0]
        for element in atoms.elements
    ], dtype=np.int64)
    features = np.asarray([
        get_node_attributes(element, atom_features=options["atom_features"])
        for element in atoms.elements
    ], dtype=np.float32)
    if features.ndim != 2 or not np.isfinite(features).all():
        raise ValueError("Invalid or unavailable atomic feature vector")
    if np.any(atom_numbers < 1) or np.any(atom_numbers > len(_GROUPS)):
        raise ValueError("Original PotNet charge-map supports atomic numbers 1..108")
    groups = torch.tensor([_GROUPS[int(z) - 1] for z in atom_numbers], dtype=torch.long)
    # JARVIS returns r = image_position(destination) - position(source).
    # Its cutoff may expand to find max_neighbors; this intentionally retains
    # original PotNet graph semantics. The hyperedge helper applies strict,
    # separate angle/dihedral cutoffs to these periodic displacement vectors.
    edges = _nearest_neighbor_edges(
        atoms=atoms, cutoff=options["cutoff"], max_neighbors=options["max_neighbors"],
        shell_tolerance=options.get("local_shell_tolerance", 0.),
    )
    source, destination, vectors = _build_undirected_edgedata(
        atoms=atoms, edges=edges,
    )
    edge_index = torch.stack((source, destination)).long()
    edge_vec = vectors.to(dtype=torch.float32)
    if edge_vec.ndim != 2 or edge_vec.shape[1] != 3 or not torch.isfinite(edge_vec).all():
        raise ValueError("Invalid periodic neighbor displacement vectors")
    lengths = edge_vec.norm(dim=-1)
    if torch.any(lengths <= 1e-8):
        raise ValueError("Zero-length local edge; check coincident sites")
    graph_class = Data
    if options["geometry"] and options["geometry"].get("bond_context", False):
        try:
            from .bond_geometry import BondContextData
        except ImportError:
            from bond_geometry import BondContextData
        graph_class = BondContextData
    graph = graph_class(
        x=torch.from_numpy(features), atom_numbers=torch.from_numpy(atom_numbers).reshape(-1, 1),
        g_feats=torch.nn.functional.one_hot(groups, num_classes=10).float(),
        edge_index=edge_index, edge_vec=edge_vec, edge_attr=lengths,
        pos=torch.from_numpy(coords).float(), lattice=torch.from_numpy(lattice).float().unsqueeze(0),
    )
    if not options["euclidean"]:
        inf_index, inf_attr = _infinite_features(coords, lattice, options)
        graph.inf_edge_index = torch.from_numpy(inf_index).long()
        graph.inf_edge_attr = torch.from_numpy(inf_attr).float()
    if options["geometry"] is None:
        graph.triplet_index = torch.empty((3, 0), dtype=torch.long)
        graph.triplet_attr = torch.empty((0, 3), dtype=torch.float32)
        graph.triplet_shifts = torch.empty((0, 3, 3), dtype=torch.long)
        graph.quadruplet_index = torch.empty((4, 0), dtype=torch.long)
        graph.quadruplet_attr = torch.empty((0, 6), dtype=torch.float32)
        graph.quadruplet_shifts = torch.empty((0, 4, 3), dtype=torch.long)
    else:
        try:
            from .geometry import GeometryConfig, build_hyperedges
        except ImportError:
            from geometry import GeometryConfig, build_hyperedges
        geometry_index, geometry_vectors = edge_index, vectors
        geometry = build_hyperedges(
            geometry_index.numpy(), geometry_vectors.double().numpy(), coords, lattice,
            GeometryConfig(**options["geometry"]),
        )
        if options["geometry"].get("bond_context", False):
            try:
                from .bond_geometry import build_bond_mapping
            except ImportError:
                from bond_geometry import build_bond_mapping
            geometry.update(build_bond_mapping(
                edge_index.numpy(), vectors.double().numpy(), coords, lattice, geometry,
            ))
        for key, values in geometry.items():
            dtype = torch.long if "index" in key or "shifts" in key else torch.float32
            graph[key] = torch.as_tensor(values, dtype=dtype)
    return graph


def _cached_graph(args):
    atoms, options, cache_dir = args
    key = _digest({"atoms": atoms, "options": options})
    path = Path(cache_dir) / f"graph-{key}.pt"
    if path.is_file():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("key") != key:
            raise ValueError(f"Invalid graph cache metadata: {path}")
        return payload["graph"]
    graph = _build_graph(atoms, options)
    _save_torch(path, {"key": key, "graph": graph})
    return graph


class StructureDataset(Dataset):
    """Graph collection with stable source IDs and train-derived statistics."""

    def __init__(self, graphs, ids, labels, mean=0.0, std=1.0, cache_key=None):
        self.graphs = graphs
        self.ids = list(ids)
        self.labels = torch.tensor(labels, dtype=torch.float32)
        self.mean = float(mean)
        self.std = float(std)
        self.cache_key = cache_key

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, index):
        return self.graphs[index]


def get_id_train_val_test(total_size=1000, split_seed=123, train_ratio=None,
                          val_ratio=0.1, test_ratio=0.1, n_train=None,
                          n_test=None, n_val=None, keep_data_order=False):
    """Original PotNet permutation and end-of-list validation/test slicing."""
    if total_size < 1:
        raise ValueError("No eligible structures for this target")
    if train_ratio is None:
        train_ratio = 1.0 - (val_ratio or 0.0) - (test_ratio or 0.0)
    ratios = (train_ratio, val_ratio, test_ratio)
    if any(ratio is not None and (not np.isfinite(ratio) or not 0 <= ratio <= 1)
           for ratio in ratios):
        raise ValueError("Split ratios must be in [0, 1]")
    counts = []
    for number, ratio in zip((n_train, n_val, n_test), ratios):
        if number is None:
            if ratio is None:
                raise ValueError("Supply each split's sample count or ratio")
            number = int(ratio * total_size)
        if int(number) != number or number < 0:
            raise ValueError("Split sizes must be nonnegative integers")
        counts.append(int(number))
    n_train, n_val, n_test = counts
    if sum(counts) > total_size:
        raise ValueError(f"Requested {sum(counts)} samples from only {total_size} eligible records")
    indices = list(range(total_size))
    if not keep_data_order:
        random.Random(split_seed).shuffle(indices)
    val_start = total_size - n_val - n_test
    test_start = total_size - n_test
    return indices[:n_train], indices[val_start:test_start], indices[test_start:]


def _validate_split(split, eligible_ids):
    if not isinstance(split, dict) or any(key not in split for key in SPLIT_KEYS):
        raise ValueError("Split JSON must contain id_train, id_val and id_test arrays")
    result = {}
    seen = set()
    eligible_ids = set(eligible_ids)
    for key in SPLIT_KEYS:
        if not isinstance(split[key], list) or not split[key]:
            raise ValueError(f"{key} must be a nonempty list of original IDs")
        result[key] = [str(value) for value in split[key]]
        for value in result[key]:
            if value in seen:
                raise ValueError(f"Duplicate or overlapping split ID: {value}")
            if value not in eligible_ids:
                raise ValueError(f"Split ID {value} is missing or has an unavailable target")
            seen.add(value)
    return result


def _download_jarvis_dataset(dataset, cache):
    """Download a JARVIS Figshare archive into this experiment's cache."""
    import requests
    from jarvis.db.figshare import get_db_info

    database = get_db_info()
    if dataset not in database:
        raise ValueError(f"Unknown JARVIS dataset: {dataset}")
    url, member = database[dataset][0], database[dataset][1]
    archive = cache / (Path(member).name + ".zip")
    if not archive.is_file():
        with requests.get(url, stream=True, timeout=(20, 600)) as response:
            response.raise_for_status()
            with tempfile.NamedTemporaryFile(dir=cache, suffix=".tmp", delete=False) as handle:
                temporary = Path(handle.name)
                for chunk in response.iter_content(1024 * 1024):
                    if chunk:
                        handle.write(chunk)
        try:
            if not zipfile.is_zipfile(temporary):
                raise ValueError(f"Downloaded JARVIS archive is invalid: {url}")
            os.replace(temporary, archive)
        finally:
            temporary.unlink(missing_ok=True)
    try:
        with zipfile.ZipFile(archive) as bundle:
            records = json.loads(bundle.read(member))
    except (KeyError, zipfile.BadZipFile, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid cached JARVIS dataset archive: {archive}") from exc
    return records, {
        "kind": "jarvis_figshare", "dataset": dataset, "url": url,
        "archive": str(archive), "archive_sha256": _file_digest(archive),
        "member": member,
    }


def _load_source(dataset, dataset_array, dataset_file, dataset_cache_dir, root,
                 expected_dataset_size):
    if dataset_array is not None and dataset_file is not None:
        raise ValueError("Supply dataset_array or dataset_file, not both")
    if dataset_array is not None:
        records = list(dataset_array)
        source = {"kind": "provided_array", "dataset": dataset}
    elif dataset_file is not None:
        path = Path(dataset_file).resolve()
        if path.suffix.lower() == ".zip":
            try:
                with zipfile.ZipFile(path) as bundle:
                    members = [name for name in bundle.namelist() if name.lower().endswith(".json")]
                    if len(members) != 1:
                        raise ValueError("Dataset ZIP must contain exactly one JSON member")
                    records = json.loads(bundle.read(members[0]))
            except (zipfile.BadZipFile, json.JSONDecodeError) as exc:
                raise ValueError(f"Invalid dataset ZIP: {path}") from exc
            source = {
                "kind": "local_zip", "dataset": dataset, "path": str(path),
                "member": members[0], "file_sha256": _file_digest(path),
            }
        else:
            with path.open(encoding="utf-8") as handle:
                records = json.load(handle)
            source = {"kind": "local_json", "dataset": dataset, "path": str(path),
                      "file_sha256": _file_digest(path)}
    else:
        if dataset not in {"dft_3d", "megnet"}:
            raise ValueError("Automatic acquisition supports dft_3d and megnet; use dataset_file otherwise")
        cache = _output_path(root, dataset_cache_dir, "downloads")
        records, source = _download_jarvis_dataset(dataset, cache)
        warnings.warn(
            "JARVIS download/cache is not automatically the historical HGPNet paper snapshot. "
            "Use a verified local dataset and original split IDs for an exact reproduction.",
            UserWarning, stacklevel=2,
        )
    if not isinstance(records, list) or not all(isinstance(record, dict) for record in records):
        raise ValueError("Dataset must be a JSON array of record objects")
    if expected_dataset_size is not None and len(records) != int(expected_dataset_size):
        raise ValueError(f"Dataset version/count mismatch: expected {expected_dataset_size}, got {len(records)}")
    source.update({"actual_size": len(records), "expected_size": expected_dataset_size,
                   "records_sha256": _digest(records)})
    return records, source


def _filter_records(records, target, id_tag, target_transform):
    if target_transform not in {"identity", "log10"}:
        raise ValueError("target_transform must be identity or log10")
    raw_ids = []
    for index, record in enumerate(records):
        if id_tag not in record or record[id_tag] is None:
            raise ValueError(f"Record {index} has no {id_tag!r}; provide original IDs or set id_tag")
        raw_ids.append(str(record[id_tag]))
    totals = Counter(raw_ids)
    occurrences = Counter()
    eligible = []
    for record, source_identifier in zip(records, raw_ids):
        value = record.get(target)
        if value is None or isinstance(value, str) and value.lower() in {"na", "nan", ""}:
            continue
        if isinstance(value, (list, tuple, dict, bool)):
            raise ValueError(f"Target {target!r} must be scalar, record {source_identifier}")
        try:
            value = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Nonnumeric target in record {source_identifier}: {value!r}") from exc
        if not np.isfinite(value):
            continue
        if target_transform == "log10":
            if value <= 0:
                raise ValueError(f"log10 target must be positive, record {source_identifier}")
            value = math.log10(value)
        if not isinstance(record.get("atoms"), dict):
            raise ValueError(f"Record {source_identifier} needs a JARVIS atoms dictionary")
        identifier = source_identifier
        if totals[source_identifier] > 1:
            signature = _digest({"atoms": record["atoms"], "target": value})[:12]
            occurrences[(source_identifier, signature)] += 1
            identifier = (
                f"{source_identifier}::sha256={signature}::"
                f"occurrence={occurrences[(source_identifier, signature)]}"
            )
        eligible.append({
            id_tag: identifier, "source_id": source_identifier,
            "atoms": record["atoms"], target: value,
        })
    if not eligible:
        raise ValueError(f"No finite scalar labels available for target {target!r}")
    return eligible


def get_torch_dataset(dataset=None, root="", cachedir="cache", processdir="processed",
                      name="", id_tag="jid", target="", atom_features="cgcnn",
                      normalize=False, euclidean=False, cutoff=4.0, max_neighbors=16,
                      infinite_funcs=None, infinite_params=None, R=3, mean=0.0, std=1.0,
                      geometry_config=None, preprocess_workers=0, potential_backend="native",
                      target_transform="identity", cell_representation="original",
                      cell_symprec=1e-5, cell_site_tolerance=1e-6, cache_policy="disk"):
    """Materialize a split, optionally without any graph/processed disk cache.

    The opt-in memory policy uses the identical graph builder and cache keys;
    graphs stay in RAM for this process and are rebuilt on a later run/resume.
    """
    if cache_policy not in {"disk", "memory"}:
        raise ValueError("cache_policy must be disk or memory")
    records = list(dataset or [])
    if not records:
        raise ValueError("Cannot construct an empty dataset split")
    if preprocess_workers < 0:
        raise ValueError("preprocess_workers cannot be negative")
    cache, processed = None, None
    if cache_policy == "disk":
        cache = _output_path(root, cachedir, "cache")
        processed = _output_path(root, processdir, "processed")
    options = _graph_options(atom_features, euclidean, cutoff, max_neighbors,
                             infinite_funcs, infinite_params, R, geometry_config,
                             potential_backend, cell_representation, cell_symprec, cell_site_tolerance)
    labels = [float(record[target]) for record in records]
    if mean is None:
        mean = float(np.mean(labels)) if normalize else 0.0
    if std is None:
        std = float(np.std(labels, ddof=1)) if normalize and len(labels) > 1 else 1.0
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
        raise ValueError("Normalization must use a finite mean and a positive standard deviation")
    key = _digest({"records": records, "target": target, "id_tag": id_tag,
                   "name": name, "graph_options": options, "mean": mean, "std": std,
                   "normalize": normalize, "target_transform": target_transform})
    cachefile = processed / f"dataset-{key}.pt" if processed is not None else None
    if cachefile is not None and cachefile.is_file():
        payload = torch.load(cachefile, map_location="cpu", weights_only=False)
        if payload.get("key") != key:
            raise ValueError(f"Invalid processed cache metadata: {cachefile}")
        graphs = payload["graphs"]
    else:
        if cache_policy == "memory":
            # Do not call _cached_graph, create cache directories, or save/load
            # torch payloads. Each record receives its own graph, so attaching
            # target labels cannot mutate a shared structural template.
            def build(record):
                return _build_graph(record["atoms"], options)

            def collect(iterator):
                result = []
                last_report = time.monotonic()
                print(f"Memory preprocessing {name}: 0/{len(records)} graphs", flush=True)
                for index, graph in enumerate(iterator, 1):
                    result.append(graph)
                    now = time.monotonic()
                    if index % 50 == 0 or index == len(records) or now - last_report >= 30:
                        print(f"Memory preprocessing {name}: {index}/{len(records)} graphs", flush=True)
                        last_report = now
                return result

            if preprocess_workers > 1:
                with ThreadPoolExecutor(max_workers=preprocess_workers) as executor:
                    graphs = collect(executor.map(build, records))
            else:
                graphs = collect(map(build, records))
        else:
            tasks = [(record["atoms"], options, str(cache)) for record in records]
            if preprocess_workers > 1:
                with ThreadPoolExecutor(max_workers=preprocess_workers) as executor:
                    graphs = list(executor.map(_cached_graph, tasks))
            else:
                graphs = [_cached_graph(task) for task in tasks]
        for graph, label, record in zip(graphs, labels, records):
            # A scalar per graph collates to [batch_size], including batch_size=1.
            graph.y = torch.tensor((label - mean) / std, dtype=torch.float32)
            graph.label = torch.tensor(label, dtype=torch.float32)
            graph.sample_id = str(record[id_tag])
        if cachefile is not None:
            _save_torch(cachefile, {"key": key, "graphs": graphs})
    return StructureDataset(graphs, [record[id_tag] for record in records], labels, mean, std, key)


def get_train_val_loaders(dataset="dft_3d", root="", cachedir="cache", processdir="processed",
                          dataset_array=None, target="formation_energy_peratom",
                          atom_features="cgcnn", n_train=None, n_val=None, n_test=None,
                          train_ratio=None, val_ratio=0.1, test_ratio=0.1, batch_size=64,
                          split_seed=123, keep_data_order=False, workers=0, pin_memory=False,
                          id_tag="jid", normalize=False, euclidean=False, cutoff=4.0,
                          max_neighbors=16, infinite_funcs=None, infinite_params=None, R=3,
                          geometry_config=None, split_file=None, dataset_file=None,
                          dataset_cache_dir=None, preprocess_workers=0,
                          target_transform="identity", expected_dataset_size=None,
                          potential_backend="native", cell_representation="original",
                          cell_symprec=1e-5, cell_site_tolerance=1e-6,
                          preprocessing_root=None, cache_policy="disk", loader_seed=None):
    """Return train/validation/test loaders and train-only normalization values.

    Existing output_dir/ids_train_val_test.json is authoritative and reused.
    An explicit split file is copied there only when absent or identical. This
    prevents baseline and new-model experiments from silently changing splits.
    preprocessing_root is opt-in private cache storage, owned by one formal
    run/target/snapshot; it does not relocate raw data or experiment records.
    cache_policy="memory" bypasses only graph/processed disk caches. It cannot
    be combined with preprocessing_root and requires rematerializing graphs
    after process exit, including when resuming a saved checkpoint.
    """
    if cache_policy not in {"disk", "memory"}:
        raise ValueError("cache_policy must be disk or memory")
    if cache_policy == "memory" and preprocessing_root is not None:
        raise ValueError("cache_policy=memory cannot use preprocessing_root")
    root = Path(root or ".").resolve()
    materialization_root = (
        root if preprocessing_root is None else _external_preprocessing_path(preprocessing_root)
    )
    root.mkdir(parents=True, exist_ok=True)
    if batch_size < 1 or workers < 0:
        raise ValueError("batch_size must be positive and workers nonnegative")
    records, source = _load_source(dataset, dataset_array, dataset_file,
                                   dataset_cache_dir, root, expected_dataset_size)
    eligible = _filter_records(records, target, id_tag, target_transform)
    by_id = {record[id_tag]: record for record in eligible}
    saved_split = root / "ids_train_val_test.json"
    if split_file is not None:
        with Path(split_file).open(encoding="utf-8") as handle:
            split = _validate_split(json.load(handle), by_id)
    elif saved_split.is_file():
        with saved_split.open(encoding="utf-8") as handle:
            split = _validate_split(json.load(handle), by_id)
    else:
        indices = get_id_train_val_test(
            len(eligible), split_seed, train_ratio, val_ratio, test_ratio,
            n_train, n_test, n_val, keep_data_order,
        )
        split = _validate_split({key: [eligible[index][id_tag] for index in selection]
                                 for key, selection in zip(SPLIT_KEYS, indices)}, by_id)
    for key, requested in zip(SPLIT_KEYS, (n_train, n_val, n_test)):
        if requested is not None and len(split[key]) != requested:
            raise ValueError(f"Existing/explicit {key} contains {len(split[key])}, requested {requested}")
    if saved_split.is_file():
        with saved_split.open(encoding="utf-8") as handle:
            existing = _validate_split(json.load(handle), by_id)
        if existing != split:
            raise ValueError("Split mismatch: refusing to overwrite ids_train_val_test.json; use a new output_dir")
    else:
        _save_json(saved_split, split)

    train_labels = np.asarray([by_id[value][target] for value in split["id_train"]], dtype=np.float64)
    mean, std = 0.0, 1.0
    if normalize:
        mean = float(train_labels.mean())
        std = float(train_labels.std(ddof=1)) if len(train_labels) > 1 else 0.0
        if not np.isfinite(std) or std <= np.finfo(np.float32).eps:
            warnings.warn("Training labels have zero/undefined variance; using std=1", UserWarning)
            std = 1.0
    if preprocessing_root is not None:
        _claim_preprocessing_root(materialization_root, root, dataset, target, source)
    datasets = [get_torch_dataset(
        dataset=[by_id[value] for value in split[key]], root=materialization_root, cachedir=cachedir,
        processdir=processdir, name=f"{dataset}_{key}", id_tag=id_tag, target=target,
        atom_features=atom_features, normalize=normalize, euclidean=euclidean,
        cutoff=cutoff, max_neighbors=max_neighbors, infinite_funcs=infinite_funcs,
        infinite_params=infinite_params, R=R, mean=mean, std=std,
        geometry_config=geometry_config, preprocess_workers=preprocess_workers,
        potential_backend=potential_backend, target_transform=target_transform,
        cell_representation=cell_representation, cell_symprec=cell_symprec,
        cell_site_tolerance=cell_site_tolerance, cache_policy=cache_policy,
    ) for key in SPLIT_KEYS]
    graph_options = _graph_options(
        atom_features, euclidean, cutoff, max_neighbors, infinite_funcs,
        infinite_params, R, geometry_config, potential_backend,
        cell_representation, cell_symprec, cell_site_tolerance,
    )
    manifest = {
        "schema": graph_options["schema"], "source": source, "target": target,
        "target_transform": target_transform,
        "target_units_note": "log10 of supplied positive values" if target_transform == "log10" else "as supplied",
        "eligible_size": len(eligible), "filtered_out": len(records) - len(eligible),
        "eligible_records_sha256": _digest(eligible), "id_tag": id_tag,
        "split_sha256": _digest(split), "split_file": str(saved_split),
        "split_sizes": {key: len(split[key]) for key in SPLIT_KEYS},
        "normalization": {"enabled": bool(normalize), "mean": mean, "std": std,
                          "fit_split": "train", "std_ddof": 1},
        "graph_options": graph_options,
        "processed_cache_keys": {key: value.cache_key for key, value in zip(SPLIT_KEYS, datasets)},
    }
    if preprocessing_root is not None:
        manifest["preprocessing_root"] = str(materialization_root)
    if cache_policy != "disk":
        manifest["cache_policy"] = cache_policy
    _save_json(root / "dataset_manifest.json", manifest)
    # No dropped validation/test samples. Keeping the final training minibatch
    # also permits small smoke datasets; the model handles single-node batches.
    # None preserves historical seed123 loader order and old configurations.
    # New repeated runs set loader_seed without changing exact IDs/split_seed.
    generator = torch.Generator().manual_seed(split_seed if loader_seed is None else loader_seed)
    train_loader = DataLoader(datasets[0], batch_size=batch_size, shuffle=True,
                               drop_last=False, num_workers=workers,
                               pin_memory=pin_memory, generator=generator)
    val_loader = DataLoader(datasets[1], batch_size=batch_size, shuffle=False,
                             drop_last=False, num_workers=workers, pin_memory=pin_memory)
    test_loader = DataLoader(datasets[2], batch_size=1, shuffle=False,
                              drop_last=False, num_workers=workers, pin_memory=pin_memory)
    print("Dataset sizes:", ", ".join(f"{key}={len(value)}" for key, value in zip(SPLIT_KEYS, datasets)))
    return train_loader, val_loader, test_loader, mean, std
