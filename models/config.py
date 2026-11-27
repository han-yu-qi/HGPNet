"""Validated training settings for standalone HGPNet experiments."""
from typing import Dict, List, Literal, Optional
from pydantic import Field, root_validator, validator
from models.base import BaseSettings
from models.hgpnet import HGPNetConfig
from geometry import GeometryConfig
from compatibility import training_metadata

FEATURESET_SIZE = {"basic": 11, "atomic_number": 1, "cfid": 438, "cgcnn": 92}


class TrainingConfig(BaseSettings):
    @root_validator(pre=True)
    def decode_archived_metadata(cls, values):
        return training_metadata(values)

    project: Literal["HGPNet"] = "HGPNet"
    experiment_mode: Literal["formal", "ablation"] = "formal"
    ablation_group: Optional[str] = None
    dataset: Literal["dft_3d", "megnet"] = "dft_3d"
    target: str = "formation_energy_peratom"
    id_tag: str = "jid"
    atom_features: Literal["basic", "atomic_number", "cfid", "cgcnn"] = "cgcnn"
    dataset_file: Optional[str] = None
    dataset_cache_dir: Optional[str] = None
    split_file: Optional[str] = None
    expected_dataset_size: Optional[int] = None
    target_transform: Literal["identity", "log10"] = "identity"
    random_seed: int = 123
    split_seed: int = 123
    # None reproduces old configurations; new seed runs explicitly separate
    # minibatch/worker randomness from the locked data split.
    loader_seed: Optional[int] = None
    n_train: Optional[int] = None
    n_val: Optional[int] = None
    n_test: Optional[int] = None
    train_ratio: float = 0.8
    val_ratio: float = 0.1
    test_ratio: float = 0.1
    keep_data_order: bool = False
    epochs: int = Field(500, ge=1)
    batch_size: int = Field(64, ge=1)
    weight_decay: float = Field(0.0, ge=0)
    learning_rate: float = Field(0.001, gt=0)
    warmup_steps: int = Field(2000, ge=0)
    criterion: Literal["mse", "l1", "poisson"] = "l1"
    optimizer: Literal["adamw", "sgd"] = "adamw"
    scheduler: Literal["onecycle", "step", "none"] = "onecycle"
    device: str = "auto"
    num_workers: int = Field(0, ge=0)
    preprocess_workers: int = Field(0, ge=0)
    pin_memory: bool = False
    normalize: bool = False
    euclidean: bool = False
    cutoff: float = Field(4.0, gt=0)
    max_neighbors: int = Field(16, ge=1)
    cell_representation: Literal["original"] = "original"
    cell_symprec: float = Field(1e-5, gt=0, le=1e-4)
    cell_site_tolerance: float = Field(1e-6, gt=0, le=1e-4)
    infinite_funcs: List[str] = Field(default_factory=lambda: ["zeta", "zeta", "exp"])
    infinite_params: List[float] = Field(default_factory=lambda: [0.5, 3.0, 3.0])
    R: int = Field(3, ge=1)
    potential_backend: Literal["native", "reference"] = "native"
    geometry: Dict = Field(default_factory=lambda: {
        "representation": "centered", "bond_context": True,
        "angle_cutoff": 4.0, "angle_max_neighbors": 8,
        "max_triangles_per_atom": 32, "four_body_cutoff": 4.0,
        "four_body_max_neighbors": 6, "max_four_body_per_atom": 16,
        "four_body_selection": "polyhedron",
        "four_body_planar_fallback": "cyclic",
        "four_body_diversity": "farthest_point",
        "cap_policy": "include_boundary_shell", "max_shell_neighbors": 32,
    })
    n_early_stopping: Optional[int] = Field(None, ge=1)
    output_dir: str = "output/default"
    process_dir: str = "processed"
    cache_dir: str = "cache"
    cache_policy: Literal["disk", "memory"] = "disk"
    preprocessing_root: Optional[str] = None
    checkpoint_dir: str = "checkpoints"
    write_checkpoint: bool = True
    write_predictions: bool = True
    progress: bool = True
    store_outputs: bool = True
    log_tensorboard: bool = False
    model: HGPNetConfig = Field(default_factory=lambda: HGPNetConfig(name="hgpnet"))

    @validator("preprocessing_root")
    def preprocessing_root_is_valid(cls, value):
        if value is None:
            return None
        # Lazy import avoids introducing data-loading work for legacy configs.
        # This validator only checks/resolves the path; it creates no folders.
        from data import _external_preprocessing_path
        return str(_external_preprocessing_path(value))

    @validator("geometry")
    def geometry_is_valid(cls, value):
        GeometryConfig(**value)
        return value

    @root_validator(skip_on_failure=True)
    def consistent_settings(cls, values):
        if values["cache_policy"] == "memory" and values["preprocessing_root"] is not None:
            raise ValueError("cache_policy=memory cannot use preprocessing_root")
        model = values["model"]
        if values["experiment_mode"] == "formal" and (model.ablation != "none"
                                                      or values["ablation_group"] is not None):
            raise ValueError("Model ablations require experiment_mode: ablation")
        model.atom_input_features = FEATURESET_SIZE[values["atom_features"]]
        model.euclidean = values["euclidean"]
        if len(values["infinite_funcs"]) != len(values["infinite_params"]):
            raise ValueError("infinite_funcs and infinite_params must have the same length")
        if not values["euclidean"] and len(model.potentials) != len(values["infinite_funcs"]):
            raise ValueError("model.potentials must have one coefficient per infinite function")
        if any(values[k] < 0 for k in ("train_ratio", "val_ratio", "test_ratio")):
            raise ValueError("split ratios must be nonnegative")
        if sum(values[k] for k in ("train_ratio", "val_ratio", "test_ratio")) > 1.0000001:
            raise ValueError("split ratios must sum to at most 1")
        geom = GeometryConfig(**values["geometry"])
        if values["cell_site_tolerance"] > values["cell_symprec"]:
            raise ValueError("cell_site_tolerance must not exceed cell_symprec")
        if model.hypergraph:
            if model.architecture != "hgpnet":
                raise ValueError("Only the final model is available")
            if not geom.bond_context or geom.neighbor_source != "local_edges":
                raise ValueError("final requires image-resolved bond_context on local_edges")
            if (geom.four_body_selection != "polyhedron"
                    or geom.four_body_diversity != "farthest_point"
                    or geom.cap_policy != "include_boundary_shell"):
                raise ValueError("final requires polyhedron, farthest_point and whole-shell topology")
            if not geom.four_body_cutoff <= geom.angle_cutoff <= values["cutoff"]:
                raise ValueError("Require four_body_cutoff <= angle_cutoff <= cutoff")
            if model.triplet_rbf_max < geom.angle_cutoff:
                raise ValueError("Require triplet_rbf_max >= geometry.angle_cutoff for final")
        if values["criterion"] == "poisson" and values["normalize"]:
            raise ValueError("Poisson loss is incompatible with centered target normalization")
        return values
