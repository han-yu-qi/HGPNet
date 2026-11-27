"""Explicit controls; retained channels and initialization are never reallocated."""

# (enable high-order model, structural operator, criterion)
GROUPS = {
    'baseline_mse': (False, 'none', 'mse'),
    'three_body_nodes_mse': (True, 'three_body_node_only', 'mse'),
    'no_bond_context_mse': (True, 'no_bond_context', 'mse'),
    'full_mse': (True, 'none', 'mse'),
    'three_body_nodes_l1': (True, 'three_body_node_only', 'l1'),
    'no_four_body_l1': (True, 'no_four_body', 'l1'),
    'no_three_body_l1': (True, 'no_three_body', 'l1'),
    'no_bond_context_l1': (True, 'no_bond_context', 'l1'),
    'full_l1': (True, 'none', 'l1'),
}


def validate_ablation(config):
    from models.config import TrainingConfig
    c = config if isinstance(config, TrainingConfig) else TrainingConfig(**config)
    actual = (c.model.hypergraph, c.model.ablation, c.criterion)
    if c.experiment_mode != 'ablation' or GROUPS.get(c.ablation_group) != actual:
        raise ValueError('Ablation group does not match architecture and loss')
    return c


def main():
    from experiments.runner import cli
    cli('ablation')


if __name__ == '__main__':
    main()
