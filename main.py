"""Train, evaluate or inspect the final HGPNet model."""
import argparse
import json
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent


def project_path(value):
    path = Path(value).expanduser()
    return str(path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve())


def main():
    parser = argparse.ArgumentParser(description='HGPNet crystal property prediction')
    parser.add_argument('--config', default='configs/hgpnet.yaml')
    parser.add_argument('--output_dir')
    parser.add_argument('--dataset_file')
    parser.add_argument('--split_file')
    parser.add_argument('--checkpoint')
    parser.add_argument('--testing', action='store_true')
    parser.add_argument('--device')
    parser.add_argument('--epochs', type=int)
    parser.add_argument('--parameter-report', action='store_true')
    parser.add_argument('--ablation-study', action='store_true')
    args = parser.parse_args()
    with open(project_path(args.config), encoding='utf-8') as stream:
        config = yaml.safe_load(stream)
    for key in ('output_dir', 'dataset_file', 'split_file', 'device', 'epochs'):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    for key in ('output_dir', 'dataset_file', 'split_file', 'dataset_cache_dir', 'preprocessing_root'):
        if config.get(key):
            config[key] = project_path(config[key])
    from models.config import TrainingConfig
    settings = TrainingConfig(**config)
    if args.ablation_study:
        from experiments.ablation import validate_ablation
        validate_ablation(settings)
    elif (settings.experiment_mode != 'formal' or settings.model.ablation != 'none'
          or not settings.model.hypergraph or settings.criterion != 'l1'):
        parser.error('Main experiments require the full HGPNet/L1 model; use --ablation-study for controls')
    if args.parameter_report:
        from models.hgpnet import HGPNet
        print(json.dumps(HGPNet(settings.model).parameter_report(), indent=2))
        return
    if args.testing and not args.checkpoint:
        parser.error('--testing requires --checkpoint')
    if not settings.dataset_file or not settings.split_file:
        parser.error('Provide a local dataset_file and the saved exact split_file; no automatic re-splitting')
    from train_prop import train_prop_model
    train_prop_model(settings.dict(),
                     checkpoint=project_path(args.checkpoint) if args.checkpoint else None,
                     testing=args.testing)


if __name__ == '__main__':
    main()
