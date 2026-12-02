"""Build paired neuron interventions for a fixed community, overlap and layer span.

Each intervention maps a layer to (keep or drop, local neuron indices). An
empty keep mask still intervenes on that layer. Unlisted layers stay clean.
"""
from collections import Counter

import numpy as np


D_MLP = 14_336


def shared_interventions(a, b, layers, hubs, *, seed, n_controls=10):
    """Build conditions for community A, using B only to define the overlap.

    Call with the arguments reversed to test community B on its own cohort.
    ``layers`` is the fixed span used to certify A. ``hubs`` maps layer to
    the local hub index. Random removals are matched within layers and
    exclude A, B and the hubs. Neurons outside this span are never altered.
    """
    layers = tuple(sorted(set(layers)))
    a, b = set(a), set(b)
    shared = {g for g in a & b if g // D_MLP in layers}
    private = {g for g in a - b if g // D_MLP in layers}
    if not shared:
        raise ValueError('Span must contain at least one shared neuron')
    if any(g == layer * D_MLP + index for layer, index in hubs.items() for g in a | b):
        raise ValueError('Community memberships must exclude hubs')

    def mask(gids, kind):
        result = {}
        for layer in layers:
            local = {g % D_MLP for g in gids if g // D_MLP == layer}
            if kind == 'keep' and layer in hubs:
                local.add(hubs[layer])
            if local or kind == 'keep':
                result[layer] = (kind, tuple(sorted(local)))
        return result

    conditions = {'full_keep': mask(a, 'keep'), 'private_keep': mask(private, 'keep'),
                  'layer_off': mask(set(), 'keep'), 'full_drop': mask(a, 'drop'),
                  'shared_drop': mask(shared, 'drop')}
    rng = np.random.default_rng(seed)
    counts = Counter(g // D_MLP for g in shared)
    pools = {layer: sorted(set(range(D_MLP)) - {g % D_MLP for g in a | b if g // D_MLP == layer}
                           - ({hubs[layer]} if layer in hubs else set())) for layer in counts}
    for draw in range(n_controls):
        sampled = {layer * D_MLP + int(n) for layer, count in sorted(counts.items())
                   for n in rng.choice(pools[layer], size=count, replace=False)}
        conditions[f'random_drop_{draw:02d}'] = mask(sampled, 'drop')
    return conditions
