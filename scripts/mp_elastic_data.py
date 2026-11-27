"""Convert the author-published Matformer/HGPNet elastic splits to safe JSON.

The six original pickles are data, never imported code. Only scalar CPU Torch
storages are decoded, without importing Torch or allowing arbitrary globals.
Labels in these files are already log10(GPa); do NOT log them a second time.
"""
import argparse
import collections
import hashlib
import io
import json
import math
from pathlib import Path
import pickle
import struct

PROJECT_URL = 'https://figshare.com/projects/Bulk_and_shear_datasets/165430'
FILES = {
    'bulk_megnet_train.pkl': (40258705, 'bd5a36568f3b228f4b6a5ac15d7da387'),
    'bulk_megnet_val.pkl': (40258675, 'c8553fae4de98170001ac74fee1498f0'),
    'bulk_megnet_test.pkl': (40258666, '7a4d3a42fd36b488dba2112d8d37e923'),
    'shear_megnet_train.pkl': (40258681, 'ad309bdb8b28c55a51b035cafff5b5ee'),
    'shear_megnet_val.pkl': (40258684, '1d74f7d64530b219026863c2154e3479'),
    'shear_megnet_test.pkl': (40258678, '16d93fb9e3f983e51c30b9ec971dbbf8'),
}
COUNTS = {'bulk_modulus': (4664, 393, 393), 'shear_modulus': (4664, 392, 393)}
TARGETS = {task: task + '_log10_gpa' for task in COUNTS}
SPLITS = ('id_train', 'id_val', 'id_test')


class _StorageReader(pickle.Unpickler):
    def find_class(self, module, name):
        if module == 'torch' and name in ('DoubleStorage', 'FloatStorage'):
            return name
        raise pickle.UnpicklingError('Forbidden storage global: ' + module + '.' + name)

    def persistent_load(self, value):
        if (not isinstance(value, tuple) or len(value) != 6 or value[0] != 'storage'
                or value[1] not in ('DoubleStorage', 'FloatStorage')
                or value[3] != 'cpu' or value[4] != 1 or value[5] is not None):
            raise pickle.UnpicklingError('Only one-element CPU storages are supported')
        return value


def _scalar_storage(blob):
    if not isinstance(blob, bytes) or len(blob) > 2048:
        raise pickle.UnpicklingError('Invalid scalar storage bytes')
    stream = io.BytesIO(blob)
    reader = _StorageReader(stream)
    if reader.load() != 0x1950a86a20f9469cfc6c or reader.load() != 1001:
        raise pickle.UnpicklingError('Unexpected legacy Torch storage header')
    info = reader.load()
    if not isinstance(info, dict) or info.get('little_endian') is not True:
        raise pickle.UnpicklingError('Require little-endian storage')
    value, keys = reader.load(), reader.load()
    if not isinstance(value, tuple) or keys != [value[2]]:
        raise pickle.UnpicklingError('Unexpected storage identity')
    if stream.read(8) != struct.pack('<Q', 1):
        raise pickle.UnpicklingError('Unexpected storage length')
    fmt = '<d' if value[1] == 'DoubleStorage' else '<f'
    raw = stream.read()
    if len(raw) != struct.calcsize(fmt):
        raise pickle.UnpicklingError('Unexpected scalar payload length')
    return struct.unpack(fmt, raw)[0]


def _rebuild_scalar(storage, offset, size, stride, requires_grad, hooks):
    if (not isinstance(storage, float) or offset != 0 or size != () or stride != ()
            or requires_grad is not False or hooks):
        raise pickle.UnpicklingError('Only detached scalar tensors are supported')
    return storage


class ScalarDataReader(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {('torch._utils', '_rebuild_tensor_v2'): _rebuild_scalar,
                   ('torch.storage', '_load_from_bytes'): _scalar_storage,
                   ('collections', 'OrderedDict'): collections.OrderedDict}
        if (module, name) not in allowed:
            raise pickle.UnpicklingError('Forbidden dataset global: ' + module + '.' + name)
        return allowed[(module, name)]


def read_records(path):
    content = Path(path).read_bytes()
    stream = io.BytesIO(content)
    records = ScalarDataReader(stream).load()
    if stream.read() or not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise ValueError('Require exactly one list of record dictionaries')
    return records


def canonical_bytes(value):
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def prepare_task(directory, task):
    if task not in COUNTS:
        raise ValueError('Unsupported elastic task')
    stem, raw_target = task.split('_')[0], task.replace('_', ' ')
    rows, split, evidence = [], {}, {}
    for key, part, count in zip(SPLITS, ('train', 'val', 'test'), COUNTS[task]):
        path = Path(directory) / (stem + '_megnet_' + part + '.pkl')
        blob = path.read_bytes()
        file_id, md5 = FILES[path.name]
        if hashlib.md5(blob).hexdigest() != md5:
            raise ValueError('Author file MD5 mismatch: ' + path.name)
        records = read_records(path)
        if len(records) != count:
            raise ValueError('Unexpected author split count: ' + path.name)
        split[key] = []
        for record in records:
            identifier, atoms, label = record.get('id'), record.get('atoms'), record.get(raw_target)
            if (not isinstance(identifier, str) or not identifier or not isinstance(atoms, dict)
                    or isinstance(label, bool) or not isinstance(label, (int, float))
                    or not math.isfinite(label)):
                raise ValueError('Invalid author record in ' + path.name)
            split[key].append(identifier)
            rows.append({'id': identifier, 'atoms': atoms, TARGETS[task]: float(label)})
        evidence[path.name] = {'file_id': file_id, 'md5': md5,
            'sha256': hashlib.sha256(blob).hexdigest(), 'bytes': len(blob),
            'download_url': 'https://ndownloader.figshare.com/files/' + str(file_id)}
    ids = [r['id'] for r in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate or overlapping author split IDs')
    data_bytes, split_bytes = canonical_bytes(rows), canonical_bytes(split)
    receipt = {'task': task, 'source_project': PROJECT_URL, 'source_files': evidence,
        'dataset_sha256': hashlib.sha256(data_bytes).hexdigest(),
        'split_file_sha256': hashlib.sha256(split_bytes).hexdigest(),
        'split_sizes': {k: len(v) for k, v in split.items()}, 'records': len(rows),
        'target': TARGETS[task], 'target_units': 'log10(GPa)', 'target_transform': 'identity',
        'label_policy': 'Author-supplied log10 labels unchanged; no filtering/re-splitting',
        'split_policy': 'Published ordered train/val/test IDs, not a new seed123 permutation',
        'label_min': min(r[TARGETS[task]] for r in rows),
        'label_max': max(r[TARGETS[task]] for r in rows)}
    return data_bytes, split_bytes, receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--author-dir', required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    prepared = {task: prepare_task(args.author_dir, task) for task in COUNTS}
    root = Path(args.output)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError('Refusing nonempty elastic data output')
    for task, (data, split, receipt) in prepared.items():
        folder = root / task
        folder.mkdir(parents=True)
        (folder / 'dataset.json').write_bytes(data)
        (folder / 'ids_train_val_test.json').write_bytes(split)
        (folder / 'provenance.json').write_bytes(canonical_bytes(receipt))
        print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
