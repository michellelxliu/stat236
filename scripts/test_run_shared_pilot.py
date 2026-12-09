import json
import sys

import pytest
import torch

from run_shared_pilot import analyze_case, main


def test_requires_full_community_certification():
    kl = {'full_drop': 1., 'layer_off': 1., 'full_keep': .1,
          'private_keep': .4, 'shared_drop': .8, 'random_drop_00': .9, 'random_drop_01': .4}
    assert analyze_case(kl) == {'certified': True, 'shared_test': True, 'matched_drop_pass_fraction': .5}
    assert not analyze_case(dict(kl, full_keep=.3))['shared_test']


def test_runner_writes_and_resumes_cpu_case(tmp_path, monkeypatch):
    transformers = pytest.importorskip('transformers')
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=14_336,
                                   num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)
    snapshot = tmp_path / 'snapshot'
    transformers.LlamaForCausalLM(cfg).save_pretrained(snapshot)
    cases = tmp_path / 'cases.json'
    cases.write_text(json.dumps([{'id': 'test', 'prompt_id': 'test', 'a': [1, 2], 'b': [2, 3],
                                  'layers': [0], 'seed': 4, 'token_ids': [1, 4, 5]}]))
    hubs = tmp_path / 'hubs.json'
    hubs.write_text('{"0": 9}')
    out = tmp_path / 'outputs'
    monkeypatch.setattr(sys, 'argv', ['run_shared_pilot', '--cases', str(cases), '--hubs', str(hubs),
                                     '--model', str(snapshot), '--out', str(out), '--device', 'cpu'])
    main()
    saved = out / '00000.json'
    original_mtime = saved.stat().st_mtime_ns
    record = json.loads(saved.read_text())
    assert record['id'] == 'test' and 'token_ids' not in record
    assert len(record['effects']['zero']) == 15
    main()
    assert saved.stat().st_mtime_ns == original_mtime
