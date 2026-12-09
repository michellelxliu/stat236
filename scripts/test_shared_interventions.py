import pytest

from types import SimpleNamespace

import torch
from torch import nn

from shared_interventions import D_MLP, evaluate_conditions, shared_interventions


def test_layer_matching_and_hub_preservation():
    a = [1, 2, D_MLP + 3, 2 * D_MLP + 7]
    b = [1, D_MLP + 3, D_MLP + 5]
    hubs = {0: 9, 1: 8}
    rows = shared_interventions(a, b, [0, 1], hubs, seed=11)
    assert rows['full_keep'] == {0: ('keep', (1, 2, 9)), 1: ('keep', (3, 8))}
    assert rows['private_keep'] == {0: ('keep', (2, 9)), 1: ('keep', (8,))}
    assert rows['shared_drop'] == {0: ('drop', (1,)), 1: ('drop', (3,))}
    for k in range(10):
        draw = rows[f'random_drop_{k:02d}']
        assert set(draw) == {0, 1}
        assert draw[0][0] == draw[1][0] == 'drop'
        assert len(draw[0][1]) == len(draw[1][1]) == 1
        assert not set(draw[0][1]) & {1, 2, 9}
        assert not set(draw[1][1]) & {3, 5, 8}


def test_nested_overlap_can_leave_an_empty_keep_mask():
    rows = shared_interventions([1], [1, 2], [0], {}, seed=0, n_controls=0)
    assert rows['private_keep'] == rows['layer_off'] == {0: ('keep', ())}
    with pytest.raises(ValueError, match='shared neuron'):
        shared_interventions([1], [1, 2], [1], {}, seed=0)


def test_replay_matches_manual_final_token_replacement():
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            proj = nn.Identity()
            self.proj = proj
            self.model = SimpleNamespace(layers=[SimpleNamespace(mlp=SimpleNamespace(down_proj=proj))])

        def forward(self, input_ids, **kwargs):
            x = torch.stack((input_ids, 2 * input_ids), dim=-1).float()
            logits = self.proj(x).sum(1, keepdim=True)
            return SimpleNamespace(logits=logits)

    def kl(logits):
        clean = torch.tensor([3., 6.]).log_softmax(-1)
        return float((clean.exp() * (clean - torch.tensor(logits).log_softmax(-1))).sum())

    model = Model().eval()
    tokens = torch.tensor([1, 2])
    conditions = {'clean': {}, 'drop': {0: ('drop', (0,))}, 'keep': {0: ('keep', (0,))}}
    assert evaluate_conditions(model, tokens, conditions) == pytest.approx(
        {'clean': 0., 'drop': kl([1., 6.]), 'keep': kl([3., 2.])})
    mean = torch.tensor([[1.5, 2.5]])
    assert evaluate_conditions(model, tokens, conditions, mean) == pytest.approx(
        {'clean': 0., 'drop': kl([2.5, 6.]), 'keep': kl([3., 4.5])})
    assert evaluate_conditions(model, tokens, {'clean': {}}) == {'clean': 0.}
