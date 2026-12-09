"""Run a frozen JSON list of prompt/community interventions on a local Llama snapshot.

Each case has id, prompt_id, token_ids, a, b, layers, and seed; a is the
community whose sufficiency is tested. To test b on its own cohort, supply
separate cases with a and b swapped. Include cohort and candidate metadata
as extra fields; they are copied to the output, except token_ids.
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from tqdm import tqdm

from shared_interventions import evaluate_conditions, shared_interventions


def analyze_case(kl, tau_nec=.7, tau_suff=.2):
    certified = (kl['full_drop'] >= tau_nec and kl['layer_off'] >= tau_nec
                 and kl['full_keep'] <= tau_suff)
    controls = [value for name, value in kl.items() if name.startswith('random_drop_')]
    if not controls:
        raise ValueError('Missing matched random removals')
    return {'certified': certified, 'shared_test': certified and kl['private_keep'] > tau_suff
            and kl['shared_drop'] >= tau_nec,
            'matched_drop_pass_fraction': sum(value >= tau_nec for value in controls) / len(controls)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', required=True, type=Path)
    parser.add_argument('--hubs', required=True, type=Path, help='JSON mapping layer to local hub index')
    parser.add_argument('--model', required=True, type=Path, help='Pinned local snapshot directory')
    parser.add_argument('--mean', type=Path, help='Optional NPZ containing mean_h; run both replacements')
    parser.add_argument('--out', type=Path, required=True, help='Directory of per-case JSON results')
    parser.add_argument('--device', default='cuda')
    args = parser.parse_args()
    case_bytes = args.cases.read_bytes()
    hub_bytes = args.hubs.read_bytes()
    cases = json.loads(case_bytes)
    hubs = {int(k): int(v) for k, v in json.loads(hub_bytes).items()}
    ids = [str(c['id']) for c in cases]
    if not cases or len(set(ids)) != len(ids):
        parser.error('Provide at least one case and unique case IDs')
    specs = [shared_interventions(c['a'], c['b'], c['layers'], hubs, seed=c['seed']) for c in cases]
    args.out.mkdir(parents=True, exist_ok=True)
    sha = lambda content: hashlib.sha256(content).hexdigest()
    signature = {'cases_sha256': sha(case_bytes), 'hubs_sha256': sha(hub_bytes),
                 'mean_sha256': sha(args.mean.read_bytes()) if args.mean else None,
                 'model_snapshot': str(args.model.resolve()), 'device': args.device,
                 'torch_version': str(torch.__version__)}
    run_file = args.out / 'run.json'
    if run_file.exists() and json.loads(run_file.read_text()) != signature:
        parser.error('Run settings differ from existing output; choose a fresh directory')
    run_file.write_text(json.dumps(signature, indent=2))
    paths = [args.out / f'{i:05d}.json' for i in range(len(cases))]
    work = [(c, spec, path) for c, spec, path in zip(cases, specs, paths) if not path.exists()]
    if not work:
        return

    import numpy as np
    from transformers import AutoModelForCausalLM

    conditions = {'zero': None}
    if args.mean:
        with np.load(args.mean) as z:
            conditions['mean'] = torch.as_tensor(z['mean_h'], device=args.device)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 local_files_only=True).to(args.device).eval()
    for case, spec, path in tqdm(work, desc='Intervention cases'):
        tokens = torch.tensor(case['token_ids'], device=args.device)
        effects = {name: evaluate_conditions(model, tokens, spec, mean_h=baseline)
                   for name, baseline in conditions.items()}
        result = {k: v for k, v in case.items() if k != 'token_ids'}
        result['effects'] = effects
        result['tests'] = {k: analyze_case(v) for k, v in effects.items()}
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(result, allow_nan=False))
        tmp.replace(path)


if __name__ == '__main__':
    main()
