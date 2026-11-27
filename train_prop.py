"""Reproducible training and evaluation for standalone HGPNet models."""

import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from data import get_train_val_loaders
from models.config import TrainingConfig
from models.hgpnet import HGPNet


from compatibility import (CHECKPOINT_SCHEMA_BACKBONE, CHECKPOINT_SCHEMA_FULL,
                           CHECKPOINT_SCHEMA_ABLATION)


def _atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _atomic_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _load_checkpoint(path):
    # Checkpoints contain optimizer and RNG state and must come from a trusted source.
    return torch.load(Path(path), map_location="cpu", weights_only=False)


def _normalized_config(value):
    """Fill newly introduced defaults before compatibility comparisons."""
    return TrainingConfig(**value).dict()


def _checkpoint_schema(config):
    if config.experiment_mode == "ablation":
        return CHECKPOINT_SCHEMA_ABLATION
    if config.model.hypergraph and config.model.architecture == "hgpnet":
        return CHECKPOINT_SCHEMA_FULL
    return CHECKPOINT_SCHEMA_BACKBONE


def group_decay(model):
    """Exclude bias and normalization parameters from weight decay."""
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        (no_decay if any(key in name for key in ("bias", "bn", "norm", "scale")) else decay).append(parameter)
    return [{"params": decay}, {"params": no_decay, "weight_decay": 0.0}]


def setup_optimizer(model, config):
    parameters = group_decay(model)
    if config.optimizer == "adamw":
        return torch.optim.AdamW(
            parameters, lr=config.learning_rate, weight_decay=config.weight_decay
        )
    return torch.optim.SGD(
        parameters, lr=config.learning_rate, momentum=0.9, weight_decay=config.weight_decay
    )


def setup_scheduler(optimizer, config, steps_per_epoch):
    if config.scheduler == "none":
        return None
    if config.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=100, gamma=0.5)
    total_steps = config.epochs * steps_per_epoch
    if total_steps < 2:
        return None
    warmup = min(max(config.warmup_steps, 1), total_steps - 1)
    return torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config.learning_rate,
        epochs=config.epochs,
        steps_per_epoch=steps_per_epoch,
        pct_start=warmup / total_steps,
    )


def _resolve_device(value):
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def _criterion(name):
    return {
        "mse": nn.MSELoss(),
        "l1": nn.L1Loss(),
        "poisson": nn.PoissonNLLLoss(log_input=False, full=True),
    }[name]


def _restore_target(values, mean, std, transform):
    values = np.asarray(values, dtype=np.float64) * std + mean
    return np.power(10.0, values) if transform == "log10" else values


def evaluate(model, loader, criterion, device, mean, std, target_transform, collect=False):
    model.eval()
    total_loss, count = 0.0, 0
    transformed_targets, transformed_predictions = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            prediction = model(batch).reshape(-1)
            target = batch.y.reshape(-1)
            loss = criterion(prediction, target)
            if not torch.isfinite(loss) or not torch.isfinite(prediction).all():
                raise FloatingPointError("Nonfinite value encountered during evaluation")
            size = target.numel()
            total_loss += float(loss) * size
            count += size
            transformed_targets.extend(batch.label.detach().cpu().reshape(-1).tolist())
            transformed_predictions.extend(prediction.detach().cpu().tolist())
    if count == 0:
        raise ValueError("Cannot evaluate an empty split")
    targets = _restore_target(transformed_targets, 0.0, 1.0, target_transform)
    predictions = _restore_target(transformed_predictions, mean, std, target_transform)
    result = {
        "loss": total_loss / count,
        "mae": float(np.mean(np.abs(targets - predictions))),
        "mse": float(np.mean(np.square(targets - predictions))),
    }
    if collect:
        result.update(targets=targets.tolist(), predictions=predictions.tolist())
    return result


def _custom_records(data_root, file_format):
    from jarvis.core.atoms import Atoms

    root = Path(data_root).resolve()
    info_path, values_path = root / "dataset_info.json", root / "id_prop.csv"
    if not info_path.is_file() or not values_path.is_file():
        raise FileNotFoundError("Custom data_root needs dataset_info.json and id_prop.csv")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    readers = {
        "poscar": lambda path: Atoms.from_poscar(str(path)),
        "cif": lambda path: Atoms.from_cif(str(path)),
        "xyz": lambda path: Atoms.from_xyz(str(path), box_size=500),
        "pdb": lambda path: Atoms.from_pdb(str(path), max_lat=500),
    }
    records = []
    with values_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.reader(stream):
            if len(row) != 2:
                raise ValueError("Version 1 supports one scalar target per id_prop.csv row")
            structure = root / row[0]
            if not structure.is_file():
                raise FileNotFoundError(structure)
            records.append({
                "jid": row[0], "atoms": readers[file_format](structure).to_dict(),
                "target": float(row[1]),
            })
    return records, info


def _checkpoint_state(model, optimizer, scheduler, epoch, best_mae, best_model, config, mean, std,
                      loader_generator=None):
    return {
        "schema": _checkpoint_schema(config),
        "model": model.state_dict(),
        "best_model": best_model,
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "epoch": epoch,
        "best_val_mae": best_mae,
        "config": config.dict(),
        "normalizer": {"mean": mean, "std": std},
        "rng": {
            "python": random.getstate(), "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            # Optional extension: old checkpoints lack this key and remain readable.
            "loader_generator": (loader_generator.get_state()
                                 if loader_generator is not None else None),
        },
    }


def _restore_rng(state, loader_generator=None):
    rng = state.get("rng")
    if not rng:
        return
    random.setstate(rng["python"])
    np.random.set_state(rng["numpy"])
    torch.set_rng_state(rng["torch"])
    if torch.cuda.is_available() and rng.get("cuda") is not None:
        torch.cuda.set_rng_state_all(rng["cuda"])
    if loader_generator is not None and rng.get("loader_generator") is not None:
        loader_generator.set_state(rng["loader_generator"])


def train_pyg(config, data_root=None, file_format="poscar", checkpoint=None,
              testing=False, train_val_test_loaders=None):
    raw = config.dict() if isinstance(config, TrainingConfig) else dict(config)
    dataset_array = None
    if data_root:
        dataset_array, dataset_info = _custom_records(data_root, file_format)
        raw.update({"target": "target", "id_tag": "jid", "keep_data_order": True})
        for key in ("n_train", "n_val", "n_test", "train_ratio", "val_ratio", "test_ratio"):
            if key in dataset_info:
                raw[key] = dataset_info[key]
    config = TrainingConfig(**raw)
    output = Path(config.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_dir = (output / config.checkpoint_dir).resolve()
    if not checkpoint_dir.is_relative_to(output):
        raise ValueError("checkpoint_dir must stay inside output_dir")

    saved_config = output / "config.json"
    serialized_config = config.dict()
    if saved_config.is_file():
        existing_config = json.loads(saved_config.read_text(encoding="utf-8"))
        if _normalized_config(existing_config) != serialized_config:
            raise ValueError("Output directory already contains a different config; use a new output_dir")
    if not saved_config.is_file():
        _atomic_json(saved_config, serialized_config)

    history_path = output / "history.json"
    if testing and checkpoint is None:
        raise ValueError("Testing requires a checkpoint")
    if not testing and checkpoint is None and (checkpoint_dir / "last.pt").is_file():
        raise ValueError("A previous run exists; pass its checkpoint to resume or use a new output_dir")
    resume_state = None
    if checkpoint is not None:
        resume_state = _load_checkpoint(checkpoint)
        if resume_state.get("schema") != _checkpoint_schema(config):
            raise ValueError("Unsupported or legacy checkpoint schema")
        if _normalized_config(resume_state.get("config", {})) != config.dict():
            raise ValueError("Checkpoint config does not exactly match the requested run")

    random.seed(config.random_seed)
    np.random.seed(config.random_seed)
    torch.manual_seed(config.random_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.random_seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = _resolve_device(config.device)

    if train_val_test_loaders is None:
        train_loader, val_loader, test_loader, mean, std = get_train_val_loaders(
            dataset=config.dataset, root=output, cachedir=config.cache_dir,
            processdir=config.process_dir, dataset_array=dataset_array,
            dataset_file=config.dataset_file, dataset_cache_dir=config.dataset_cache_dir,
            target=config.target, id_tag=config.id_tag, atom_features=config.atom_features,
            n_train=config.n_train, n_val=config.n_val, n_test=config.n_test,
            train_ratio=config.train_ratio, val_ratio=config.val_ratio,
            test_ratio=config.test_ratio, split_seed=config.split_seed,
            loader_seed=config.loader_seed,
            keep_data_order=config.keep_data_order, batch_size=config.batch_size,
            workers=config.num_workers, pin_memory=config.pin_memory,
            normalize=config.normalize, euclidean=config.euclidean,
            cutoff=config.cutoff, max_neighbors=config.max_neighbors,
            infinite_funcs=config.infinite_funcs, infinite_params=config.infinite_params,
            cell_representation=config.cell_representation, cell_symprec=config.cell_symprec,
            cell_site_tolerance=config.cell_site_tolerance,
            R=config.R, geometry_config=config.geometry if config.model.hypergraph else None,
            split_file=config.split_file, preprocess_workers=config.preprocess_workers,
            target_transform=config.target_transform,
            expected_dataset_size=config.expected_dataset_size,
            potential_backend=config.potential_backend,
            preprocessing_root=config.preprocessing_root,
            cache_policy=config.cache_policy,
        )
    else:
        train_loader, val_loader, test_loader, mean, std = train_val_test_loaders
    if len(train_loader) == 0:
        raise ValueError("Training split produced no minibatches")

    model = HGPNet(config.model).to(device)
    report = model.parameter_report()
    print("Parameters:", json.dumps(report))
    if any(layer.checkpoint_mlps for layer in model.conv_layers):
        print("Runtime memory policy:", json.dumps({
            "checkpoint_edge_mlps": True, "use_reentrant": False,
            "batchnorm_recomputed": False, "mixed_precision": False,
        }))
    optimizer = setup_optimizer(model, config)
    scheduler = setup_scheduler(optimizer, config, len(train_loader))
    criterion = _criterion(config.criterion)
    start_epoch, best_mae, best_model, history = 0, float("inf"), None, []

    if resume_state is not None:
        state = resume_state
        expected_normalizer = {"mean": mean, "std": std}
        if state.get("normalizer") != expected_normalizer:
            raise ValueError("Checkpoint normalization does not match the current training split")
        model.load_state_dict(state["model"])
        start_epoch = int(state["epoch"])
        best_mae = float(state["best_val_mae"])
        best_model = state.get("best_model")
        if not testing:
            optimizer.load_state_dict(state["optimizer"])
            if scheduler is not None and state.get("scheduler") is not None:
                scheduler.load_state_dict(state["scheduler"])
            _restore_rng(state, getattr(train_loader, "generator", None))

    if checkpoint is not None and history_path.is_file():
        history = json.loads(history_path.read_text(encoding="utf-8"))
    stale_epochs = 0
    if not testing:
        for epoch in range(start_epoch + 1, config.epochs + 1):
            model.train()
            running_loss, seen = 0.0, 0
            started = time.time()
            for batch in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad(set_to_none=True)
                prediction = model(batch).reshape(-1)
                target = batch.y.reshape(-1)
                loss = criterion(prediction, target)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}")
                loss.backward()
                if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                       for parameter in model.parameters()):
                    raise FloatingPointError(f"Nonfinite gradient at epoch {epoch}")
                optimizer.step()
                if scheduler is not None and config.scheduler == "onecycle":
                    scheduler.step()
                size = target.numel()
                running_loss += float(loss.detach()) * size
                seen += size
            if scheduler is not None and config.scheduler == "step":
                scheduler.step()
            validation = evaluate(
                model, val_loader, criterion, device, mean, std, config.target_transform
            )
            record = {
                "epoch": epoch, "train_loss": running_loss / seen,
                "val_loss": validation["loss"], "val_mae": validation["mae"],
                "learning_rate": optimizer.param_groups[0]["lr"],
                "seconds": time.time() - started,
            }
            fusion = model.fusion_report()
            if fusion is not None:
                record["fusion"] = fusion
            history.append(record)
            if config.progress:
                print(json.dumps(record))
            improved = validation["mae"] < best_mae
            if improved:
                best_mae = validation["mae"]
                best_model = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                stale_epochs = 0
            else:
                stale_epochs += 1
            state = _checkpoint_state(
                model, optimizer, scheduler, epoch, best_mae, best_model,
                config, mean, std, getattr(train_loader, "generator", None),
            )
            if config.write_checkpoint:
                _atomic_checkpoint(checkpoint_dir / "last.pt", state)
                if improved:
                    best_state = dict(state)
                    best_state["model"] = best_model
                    _atomic_checkpoint(checkpoint_dir / "best.pt", best_state)
            _atomic_json(history_path, history)
            if config.n_early_stopping is not None and stale_epochs >= config.n_early_stopping:
                break

    if not testing and best_model is not None:
        model.load_state_dict(best_model)
    result = evaluate(
        model, test_loader, criterion, device, mean, std,
        config.target_transform, collect=True,
    )
    ids = list(test_loader.dataset.ids)
    if len(ids) != len(result["targets"]):
        raise ValueError("Test IDs and predictions have different lengths")
    if config.write_predictions:
        prediction_path = output / f"{config.model.name}_{config.target}_test_predictions.csv"
        with prediction_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("id", "target", "prediction"))
            writer.writerows(zip(ids, result["targets"], result["predictions"]))
    metrics = {
        "test_loss": result["loss"], "test_mae": result["mae"],
        "test_mse": result["mse"], "criterion": config.criterion,
        "target_transform": config.target_transform,
        "normalization": {"mean": mean, "std": std},
        "parameters": report,
    }
    fusion = model.fusion_report()
    if fusion is not None:
        metrics["fusion"] = fusion
    _atomic_json(output / "test_metrics.json", metrics)
    print("Test metrics:", json.dumps(metrics))
    return result["mae"]


def train_prop_model(config, data_root=None, checkpoint=None, testing=False, file_format="poscar"):
    return train_pyg(
        config, data_root=data_root, file_format=file_format,
        checkpoint=checkpoint, testing=testing,
    )
