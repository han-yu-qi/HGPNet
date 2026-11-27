"""Wire-format compatibility only; no retired model implementations.

These immutable tags identify existing serialized tensors and graph caches.
Changing display names must never rewrite or relabel historical experiments.
"""
import os

CHECKPOINT_SCHEMA_BACKBONE = "potnet-hgnnplus-checkpoint-v1"
CHECKPOINT_SCHEMA_FULL = "hgpotnet-checkpoint-v91"
CHECKPOINT_SCHEMA_ABLATION = "hgpotnet-ablation-checkpoint-v91-v1"
CACHE_SCHEMA = "potnet-hgnnplus-periodic-v1.1"
CENTERED_POLYHEDRON_CACHE_SCHEMA = "hgpotnet-centered-polyhedron-v3.2"
BOND_CONTEXT_CACHE_SCHEMA = "hgpotnet-centered-bond-context-v9.1"
PREPROCESSING_OWNER_SCHEMA = "hgpotnet-preprocessing-owner-v1"


def model_metadata(values):
    """Decode final-model metadata without changing tensor names or values."""
    result = dict(values)
    previous = result.pop('hypergraph_version', None)
    if previous is not None and previous != 'v9.1':
        raise ValueError('This release supports only the final archived architecture')
    if result.get('name') == 'potnet':
        result['name'] = 'hgpnet'
    # Obsolete scalar metadata never participates in the final architecture.
    # Accept it only at this decoding boundary, not as public tuning options.
    for key in ('angle_channels','dihedral_channels','geometry_basis',
                'triangle_channels','tetrahedron_channels','cace_radial_basis',
                'cace_edge_channels','cace_cutoff','hyper_layerscale_init'):
        result.pop(key,None)
    return result


def training_metadata(values):
    result = dict(values)
    previous = result.pop('version', None)
    if previous is not None and not str(previous).startswith('hgpotnet-v9.1'):
        raise ValueError('Unsupported archived training configuration')
    return result


def checkpoint_mlp_setting():
    """New public environment name takes precedence over the archived alias."""
    return os.environ.get('HGPNET_CHECKPOINT_MLPS',
                          os.environ.get('HGPOTNET_CHECKPOINT_MLPS', '0'))
