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


def evaluate_conditions(model, tokens, conditions, mean_h=None):
    """Return full-vocabulary KL(clean || intervened) for one unpadded prompt.

    This full-forward reference uses Llama down-projection input hooks. It is
    intended for correctness checks and small pilots, before cached replay.
    ``tokens`` is a 1-D tensor on the model device.
    """
    import torch

    if tokens.ndim != 1 or not tokens.numel():
        raise ValueError('Expected one nonempty, unpadded token sequence')
    if model.training:
        raise ValueError('Call model.eval() before intervention replay')

    def hook_for(kind, indices, baseline):
        def hook(_, args):
            activations, *rest = args
            mask = torch.full((activations.shape[-1],), kind == 'keep',
                              device=activations.device, dtype=torch.bool)
            mask[list(indices)] = kind == 'drop'
            changed = activations.clone()
            changed[:, -1, mask] = 0 if baseline is None else baseline.to(activations)[mask]
            return (changed, *rest)
        return hook

    with torch.inference_mode():
        def log_probs():
            logits = model(input_ids=tokens[None], use_cache=False, logits_to_keep=1).logits
            return logits[0, -1].float().log_softmax(-1)

        clean = log_probs()
        clean_p = clean.exp()
        result = {}
        for name, layers in conditions.items():
            hooks = []
            try:
                for layer, (kind, ids) in layers.items():
                    proj = model.model.layers[layer].mlp.down_proj
                    baseline = None if mean_h is None else mean_h[layer]
                    hooks.append(proj.register_forward_pre_hook(hook_for(kind, ids, baseline)))
                result[name] = float((clean_p * (clean - log_probs())).sum())
            finally:
                for handle in hooks:
                    handle.remove()
    return result
