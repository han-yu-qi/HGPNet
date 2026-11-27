"""Compare two completed crystal-regression runs."""

import argparse
import json
from pathlib import Path


def load(directory):
    path = Path(directory).resolve() / "test_metrics.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    return json.loads(path.read_text(encoding="utf-8"))


def comparison_provenance(baseline_dir, model_dir):
    """Check exact split/source, distinguish pipeline gain from HGNN gain."""
    baseline, model = Path(baseline_dir), Path(model_dir)
    required = ("ids_train_val_test.json", "dataset_manifest.json", "config.json")
    if not all((directory / name).is_file() for directory in (baseline, model) for name in required):
        return {"status": "unverified", "warning": "Missing config/manifest/split; metrics alone are not a fair-comparison audit"}
    bs, ms = [json.loads((directory / required[0]).read_text()) for directory in (baseline, model)]
    bd, md = [json.loads((directory / required[1]).read_text()) for directory in (baseline, model)]
    bc, mc = [json.loads((directory / required[2]).read_text()) for directory in (baseline, model)]
    if bs != ms or bd["target"] != md["target"] or bd["target_transform"] != md["target_transform"]:
        raise ValueError("Cannot compare different targets, transforms, or exact ID splits")
    source = lambda manifest: manifest["source"].get("file_sha256", manifest["source"].get("archive_sha256"))
    if source(bd) is None or source(bd) != source(md):
        raise ValueError("Cannot verify the same raw snapshot for comparison")
    input_fields = ("cell_representation", "cell_symprec", "cell_site_tolerance")
    defaults = ("original", 1e-5, 1e-6)
    same_input = all(bc.get(key, default) == mc.get(key, default) for key, default in zip(input_fields, defaults))
    return {"status": "snapshot_and_split_verified", "dataset_sha256": source(bd),
            "exact_split_equal": True, "cell_input_convention_equal": same_input,
            "interpretation": ("Same cell convention; other architectural/training differences still require controls"
                               if same_input else "Whole-pipeline comparison, not an isolated hypergraph contribution")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-dir", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    baseline, model = load(args.baseline_dir), load(args.model_dir)
    baseline_mae, model_mae = baseline["test_mae"], model["test_mae"]
    result = {
        "baseline_test_mae": baseline_mae,
        "hgpnet_test_mae": model_mae,
        "mae_change": model_mae - baseline_mae,
        "relative_mae_change_percent": 100.0 * (model_mae - baseline_mae) / baseline_mae,
        "baseline_parameters": baseline["parameters"],
        "hgpnet_parameters": model["parameters"],
        "provenance": comparison_provenance(args.baseline_dir, args.model_dir),
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
