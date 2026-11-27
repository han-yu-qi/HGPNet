"""Portable, serial, fail-stop experiment execution; never overwrites results."""
import argparse
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

import yaml

from experiments.ablation import GROUPS, validate_ablation
from experiments.tasks import SPLIT_KEYS, TASK_BY_NAME

PROJECT = Path(__file__).resolve().parents[1]


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            value.update(chunk)
    return value.hexdigest()


def write_json(path, data):
    path = Path(path)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def resolve_input(value, directory):
    if value is None:
        return None
    path = Path(value).expanduser()
    return str((path if path.is_absolute() else directory / path).resolve())


def build_plan(path, mode, output):
    from models.config import TrainingConfig
    path = Path(path).resolve()
    spec = yaml.safe_load(path.read_text(encoding='utf-8'))
    if spec.get('study') != mode:
        raise ValueError('Manifest study/entry mismatch')
    seeds = spec.get('seeds', [123,456,42])
    if not seeds or len(seeds) != len(set(seeds)) or any(type(s) is not int for s in seeds):
        raise ValueError('Require unique integer training seeds')
    base = yaml.safe_load((PROJECT / 'configs/hgpnet.yaml').read_text(encoding='utf-8'))
    tasks = spec.get('tasks', [])
    if not tasks or len({t['task'] for t in tasks}) != len(tasks):
        raise ValueError('Require unique named tasks')
    groups = ['full_l1'] if mode == 'main' else spec.get('groups', list(GROUPS))
    if not groups or len(groups) != len(set(groups)) or any(g not in GROUPS for g in groups):
        raise ValueError('Invalid or duplicate ablation groups')
    plan = []
    # Complete each seed's tasks before the next seed; do not vary split_seed.
    for group in groups:
        for seed in seeds:
            for entry in tasks:
                task = TASK_BY_NAME[entry['task']]
                config = copy.deepcopy(base)
                config.update(dataset='dft_3d' if task.dataset == 'jarvis' else 'megnet',
                    target=task.target, id_tag='jid' if task.dataset == 'jarvis' else 'id',
                    expected_dataset_size=task.raw_count,
                    n_train=task.split_counts[0], n_val=task.split_counts[1], n_test=task.split_counts[2],
                    random_seed=seed, loader_seed=seed, split_seed=123,
                    dataset_file=resolve_input(entry.get('dataset_file'), path.parent),
                    split_file=resolve_input(entry.get('split_file'), path.parent),
                    output_dir=str((Path(output) / group / ('seed'+str(seed)) / task.slug).resolve()))
                if mode == 'ablation':
                    enabled, operator, criterion = GROUPS[group]
                    config.update(experiment_mode='ablation', ablation_group=group, criterion=criterion)
                    config['model'].update(hypergraph=enabled, ablation=operator)
                settings = TrainingConfig(**config)
                if mode == 'ablation':
                    validate_ablation(settings)
                missing = [k for k in ('dataset_file','split_file') if not config.get(k)]
                plan.append({'task': task.slug, 'group': group, 'seed': seed,
                             'missing_inputs': missing, 'config': settings.dict(),
                             'expected_dataset_sha256': task.dataset_sha256})
    return plan


def validate_inputs(plan):
    checked = {}
    for row in plan:
        c, task = row['config'], TASK_BY_NAME[row['task']]
        if row['missing_inputs']:
            raise ValueError('Set dataset_file/split_file in the manifest before running')
        data, split = Path(c['dataset_file']), Path(c['split_file'])
        if data not in checked:
            checked[data] = sha256(data)
        if checked[data] != task.dataset_sha256:
            raise ValueError('Dataset snapshot hash differs: ' + task.slug)
        ids = json.loads(split.read_text())
        if set(ids) != set(SPLIT_KEYS) or tuple(len(ids[k]) for k in SPLIT_KEYS) != task.split_counts:
            raise ValueError('Unexpected split schema/counts: ' + task.slug)
        flat = [i for k in SPLIT_KEYS for i in ids[k]]
        if any(not isinstance(i,str) for i in flat) or len(flat) != len(set(flat)):
            raise ValueError('Overlapping or malformed exact IDs')
        out = Path(c['output_dir'])
        if out == data.parent or out in data.parents or out == split.parent or out in split.parents:
            raise ValueError('Outputs must not contain dataset/split source directories')
        row['dataset_sha256'] = checked[data]
        row['split_sha256'] = sha256(split)
    # Same task must use byte-identical split inputs for all groups and seeds.
    for task in {row['task'] for row in plan}:
        if len({row['split_sha256'] for row in plan if row['task'] == task}) != 1:
            raise ValueError('Different exact split bytes across seeds/groups')


def audit_result(row):
    output = Path(row['config']['output_dir'])
    metrics = json.loads((output / 'test_metrics.json').read_text())
    history = json.loads((output / 'history.json').read_text())
    if [h['epoch'] for h in history] != list(range(1, row['config']['epochs'] + 1)):
        raise ValueError('Incomplete training history')
    if sha256(output / 'ids_train_val_test.json') != row['split_sha256']:
        # Source JSON spacing can differ from the loader's canonical saved JSON.
        if json.loads((output / 'ids_train_val_test.json').read_text()) != json.loads(Path(row['config']['split_file']).read_text()):
            raise ValueError('Output exact IDs differ from input')
    with (output / ('hgpnet_' + row['config']['target'] + '_test_predictions.csv')).open() as stream:
        predictions = list(csv.DictReader(stream))
    ids = json.loads((output / 'ids_train_val_test.json').read_text())['id_test']
    if [p['id'] for p in predictions] != ids:
        raise ValueError('Prediction order/count differs from test IDs')
    errors = [abs(float(p['target'])-float(p['prediction'])) for p in predictions]
    if any(not math.isfinite(x) for x in errors):
        raise ValueError('Nonfinite predictions')
    mae = math.fsum(errors)/len(errors)
    if not math.isclose(mae,metrics['test_mae'],abs_tol=1e-12,rel_tol=1e-10):
        raise ValueError('Saved test MAE disagrees with prediction CSV')
    import torch
    best = torch.load(output / 'checkpoints/best.pt', map_location='cpu', weights_only=False)
    selected = min(history,key=lambda h:h['val_mae'])
    if best['epoch'] != selected['epoch']:
        raise ValueError('Test checkpoint was not selected by validation MAE')
    if sha256(row['config']['dataset_file']) != row['dataset_sha256'] or sha256(row['config']['split_file']) != row['split_sha256']:
        raise ValueError('Experiment inputs changed during training')
    return {'task':row['task'],'group':row['group'],'seed':row['seed'],
            'test_mae':mae,'best_epoch':best['epoch'],
            'mean_epoch_seconds':statistics.mean(h['seconds'] for h in history)}


def execute(plan, output):
    validate_inputs(plan)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / 'plan.json', plan)
    (output / 'configs').mkdir()
    completed = []
    env = dict(os.environ, HGPNET_CHECKPOINT_MLPS='1', POTNET_BESSEL_BACKEND='native',
               OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    env['LD_LIBRARY_PATH'] = str(PROJECT / 'functions/gsl/lib') + ':' + env.get('LD_LIBRARY_PATH','')
    try:
        for index,row in enumerate(plan):
            c = row['config']
            name = row['group']+'_'+str(row['seed'])+'_'+row['task']
            config_file = output / 'configs' / (name+'.json')
            write_json(config_file,c)
            command = [sys.executable,str(PROJECT/'main.py'),'--config',str(config_file)]
            if c['experiment_mode'] == 'ablation':
                command.append('--ablation-study')
            with (output / (name+'.log')).open('x') as log:
                child = subprocess.Popen(command,cwd=PROJECT,env=env,stdout=log,stderr=subprocess.STDOUT)
                while True:
                    status = {'state':'RUNNING','task':row['task'],'group':row['group'],
                              'seed':row['seed'],'pid':child.pid,'completed':len(completed),'total':len(plan)}
                    history = Path(c['output_dir'])/'history.json'
                    if history.is_file():
                        saved = json.loads(history.read_text())
                        if saved:
                            status.update(epoch=saved[-1]['epoch'],val_mae=saved[-1]['val_mae'])
                    write_json(output/'status.json',status)
                    try:
                        code = child.wait(timeout=30)
                        break
                    except subprocess.TimeoutExpired:
                        continue
                if code:
                    raise RuntimeError('Training failed; no automatic retry: '+name)
            completed.append(audit_result(row))
            write_json(output/'completed.json',completed)
        summary = {}
        for task,group in sorted({(r['task'],r['group']) for r in completed}):
            rows = [r for r in completed if r['task']==task and r['group']==group]
            values = [r['test_mae'] for r in rows]
            summary[task+'/'+group] = {'runs':rows,'mean_test_mae':statistics.mean(values),
                'sample_sd_test_mae':statistics.stdev(values) if len(values)>1 else None}
        write_json(output/'summary.json',summary)
        write_json(output/'status.json',{'state':'COMPLETED','completed':len(completed)})
    except BaseException as exc:
        write_json(output/'status.json',{'state':'FAILED','completed':len(completed),'error':repr(exc)})
        raise


def cli(mode):
    parser = argparse.ArgumentParser(description=mode+' experiment queue')
    parser.add_argument('--manifest',default=str(PROJECT/'configs/experiments'/(mode+'.yaml')))
    parser.add_argument('--output-root',default=str(PROJECT/'runs'/mode))
    parser.add_argument('--dry-run',action='store_true',help='Print plan without data access, training or writes')
    args = parser.parse_args()
    plan = build_plan(args.manifest,mode,args.output_root)
    if args.dry_run:
        print(json.dumps({'ready':not any(r['missing_inputs'] for r in plan),
                          'note':'Input existence/hash not checked by dry-run','plan':plan},indent=2))
        return
    execute(plan,args.output_root)
