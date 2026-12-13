"""GS64 is explicit, uniform and isolated from legacy identities and artifacts."""
from dataclasses import replace
import json
import os
import subprocess
import sys
from copy import deepcopy

import pytest
import torch

from tests.helpers import tiny, tokenizer, deployment_model
from twinquant.training.pipeline.config import TrainConfig
from twinquant.training.stages.data import fingerprint
from twinquant.training.pipeline.manifest import recipe_settings
from twinquant.training.modeling import iter_linears
from twinquant.training.artifacts.prepared import load_prepared, save_prepared
from twinquant.inference.artifacts import save_inference, read_manifest
from twinquant.kernels.layout import LAYOUT_VERSION, LAYOUT_VERSIONS
from twinquant.paths import PROJECT_ROOT


def test_group_size_is_only_changed_fingerprint_field(tmp_path):
    (tmp_path / 'config.json').write_text('{}')
    config = replace(TrainConfig(), model_path=tmp_path, smooth_dataset=tmp_path,
                     longalign_path=tmp_path / 'missing')
    recipe, _ = recipe_settings(config)
    old_key, old = fingerprint(config, recipe)
    new_key, new = fingerprint(replace(config, group_size=64), recipe)
    assert old_key != new_key
    assert old['group'] == 32 and new['group'] == 64
    new['group'] = 32
    assert old == new
    import hashlib
    assert old_key == hashlib.sha256(json.dumps(old, sort_keys=True).encode()).hexdigest()


@pytest.mark.parametrize('group_size', [0, 16, 128, True, '64'])
def test_invalid_group_fails_before_model_loading(group_size):
    with pytest.raises(ValueError):
        TrainConfig(group_size=group_size)


def test_moe_rejects_gs64_before_loading():
    with pytest.raises(ValueError, match='dense'):
        TrainConfig(group_size=64, model_family='qwen3_moe')
    assert TrainConfig(model_family='qwen3_moe').group_size == 32


@pytest.mark.parametrize('group_size', [32, 64])
def test_prepared_preserves_all_groups_and_rejects_identity_mismatch(tmp_path, group_size):
    original = tiny(group_size=group_size)
    save_prepared(original, tmp_path)
    restored = load_prepared(tmp_path, 8, group_size=group_size)
    for _, module in iter_linears(restored):
        assert {module.train_act_groupsize, module.train_hidden_groupsize,
                module.packed_lowrank_group_size, module.packed_residual_group_size} == {group_size}
        assert {m.group_size for m in module._v12_weight_scale_masters.values()} == {group_size}
    for name, value in original.state_dict().items():
        assert torch.equal(value, restored.state_dict()[name]), name
    with pytest.raises(ValueError, match='group size'):
        load_prepared(tmp_path, 8, group_size=96 - group_size)
    if group_size == 32:
        assert 'twinquant_group_size' not in json.loads((tmp_path / 'config.json').read_text())


@pytest.mark.parametrize('group_size', [32, 64])
def test_layout_tags_and_module_groups_must_agree(tmp_path, group_size):
    save_inference(deployment_model(group_size=group_size), tokenizer(), tmp_path)
    manifest = read_manifest(tmp_path)
    assert manifest['layout_version'] == LAYOUT_VERSIONS[group_size]
    for layer in manifest['layers']:
        for module in layer['modules'].values():
            assert module.get('group_size', 32) == group_size
            if group_size == 32:
                assert 'group_size' not in module
    assert LAYOUT_VERSION == 'sm90_signed_gs32_v1'
    manifest['layout_version'] = LAYOUT_VERSIONS[96 - group_size]
    (tmp_path / 'twinquant.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match='group size'):
        read_manifest(tmp_path)


@pytest.mark.parametrize('script', ['train_qwen.sh', 'train_llama.sh'])
def test_shell_group_environment_and_cli_precedence(tmp_path, script):
    capture = tmp_path / 'capture'
    capture.write_text('#!' + sys.executable + '\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n')
    capture.chmod(0o755)
    from twinquant.training.pipeline.cli import train_parser
    env = {**os.environ, 'PYTHON': str(capture), 'GROUP_SIZE': '64'}
    command = ['bash', str(PROJECT_ROOT / 'scripts' / script)]
    for extra, expected in [([], 64), (['--group-size', '32'], 32)]:
        value = subprocess.check_output(command + extra, env=env, text=True)
        assert train_parser().parse_args(json.loads(value)[1:]).group_size == expected
