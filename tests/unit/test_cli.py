from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys
import pytest
from twinquant.training.pipeline.cli import train_parser, resolve_train
from twinquant.evaluation.cli import eval_parser, resolve_eval, eval_main
from twinquant.training.pipeline.options import PipelineOptions, TUNABLE_OPTIONS

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("option", [["--batch-size", "auto:4"], ["--max-batch-size", "65"]])
def test_removed_batch_options_are_rejected(option):
    with pytest.raises(SystemExit):
        eval_parser().parse_args(["--model-path", "/model", "--output-path", "/tmp/result.json", *option])


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "model with spaces"
    root.mkdir()
    (root / "config.json").write_text(
        json.dumps(
            dict(
                model_type="llama",
                hidden_size=128,
                intermediate_size=256,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                head_dim=32,
                tie_word_embeddings=False,
                vocab_size=128,
                max_position_embeddings=4096,
            )
        )
    )
    return root


@pytest.mark.parametrize(
    "script,parser",
    [
        ("train_qwen.sh", train_parser),
        ("train_llama.sh", train_parser),
        ("evaluate.sh", eval_parser),
    ],
)
def test_shell_forwards_every_public_option_without_splitting(script, parser, tmp_path):
    capture = tmp_path / "capture"
    capture.write_text(
        "#!" + sys.executable + "\nimport json,sys\nprint(json.dumps(sys.argv[1:]))\n"
    )
    capture.chmod(0o755)
    env = {
        **os.environ,
        "PYTHON": str(capture),
        "MODEL_PATH": "/path with spaces/$(literal)",
        "OUTPUT_ROOT": "/run with spaces",
        "OUTPUT_PATH": "/result with spaces.json",
        "SAMPLE_SHARD": "0/2",
        "BATCH_SIZE": "65",
        "GPUS": "0,1",
        "PRINT_CONFIG": "true",
        "GPTQ_SOURCE_RUN": "/source with spaces",
    }
    command = (
        ["bash", str(ROOT / "scripts" / script), "--qat-steps", "13"]
        if script.startswith("train")
        else ["bash", str(ROOT / "scripts" / script)]
    )
    result = subprocess.run(command, env=env, text=True, capture_output=True, check=True)
    args = json.loads(result.stdout)[1:]
    parsed = parser().parse_args(args)
    assert str(parsed.model_path) == env["MODEL_PATH"]
    assert parsed.print_config is True
    if script.startswith("train"):
        assert parsed.qat_steps == 13
    emitted = {arg for arg in args if arg.startswith("--")}
    for action in parser()._actions:
        if action.dest != "help":
            assert emitted.intersection(action.option_strings), action.dest


def test_presets_explicit_overrides_and_no_model_imports(source, tmp_path):
    output = tmp_path / "unused"
    code = """import sys
from twinquant.training.pipeline.cli import train_main
train_main(sys.argv[1:])
assert 'torch' not in sys.modules
assert 'transformers' not in sys.modules
"""
    args = [
        "--model-path",
        str(source),
        "--phase",
        "smoke",
        "--gpus",
        "0",
        "--qat-steps",
        "120",
        "--qat-temperature",
        "1.3",
        "--output-root",
        str(output),
        "--print-config",
    ]
    result = subprocess.run(
        [sys.executable, "-c", code, *args], cwd=ROOT, text=True, capture_output=True, check=True
    )
    config = json.loads(result.stdout)
    assert not output.exists()
    assert config["options"]["qat_steps"] == 120
    assert config["options"]["qat_temperature"] == 1.3
    assert set(config["options"]) == set(TUNABLE_OPTIONS)
    env = {
        **os.environ,
        "PYTHON": sys.executable,
        "MODEL_PATH": str(source),
        "PHASE": "smoke",
        "QAT_STEPS": "120",
        "PRINT_CONFIG": "true",
    }
    result = subprocess.run(
        ["bash", "scripts/train_llama.sh", "--qat-steps", "3"],
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=True,
    )
    assert json.loads(result.stdout)["options"]["qat_steps"] == 3


@pytest.mark.parametrize(
    "flags,match",
    [
        (["--gpus", "0,0"], "distinct"),
        (["--qat-steps", "0"], "positive integer"),
        (["--qat-temperature", "0"], "positive"),
        (["--qat-kd-weight", "nan"], "finite"),
        (["--rank-spread-weight", "-1"], "nonnegative"),
    ],
)
def test_invalid_options_fail_before_training(source, flags, match):
    with pytest.raises(ValueError, match=match):
        resolve_train(
            train_parser().parse_args(["--model-path", str(source), "--gpus", "0", *flags])
        )


def test_public_surface_is_small_and_internal_flags_are_rejected(source):
    parser = train_parser()
    public = {a.dest for a in parser._actions if a.dest != "help"}
    assert public == {
        "model_path",
        "output_root",
        "gpus",
        "smooth_dataset",
        "longalign_path",
        "phase",
        "resume_run",
        "print_config",
        "qat_frozen_gemm",
        "qat_arithmetic",
        "moe_backend",
        "gptq_source_run",
        "moe_quality",
        "dense_quality",
        "group_size",
        *TUNABLE_OPTIONS,
    }
    assert len(TUNABLE_OPTIONS) == 4
    for flag in ("--rotation-steps", "--gptq-damp", "--qat-q-start"):
        with pytest.raises(SystemExit) as error:
            parser.parse_args(["--model-path", str(source), flag, "1"])
        assert error.value.code == 2


@pytest.mark.parametrize("phase", ["all", "smoke"])
def test_hiding_parameters_preserves_the_entire_default_recipe(source, phase):
    args = train_parser().parse_args(["--model-path", str(source), "--gpus", "0", "--phase", phase])
    config, summary = resolve_train(args)
    assert config.pipeline_options == PipelineOptions.preset(phase)
    assert config.seed == 0 and config.smoke_length == 128 and config.strategy == "ce_kd"
    assert summary["model_family"] == config.model_family == "llama"
    assert set(summary["options"]) == set(TUNABLE_OPTIONS)


def test_recipe_and_resume_include_nondefault_hyperparameters(source, tmp_path):
    from twinquant.training.pipeline.manifest import initialize, recipe_settings, worker_config

    wiki, long = tmp_path / "wiki", tmp_path / "long.jsonl"
    wiki.mkdir()
    long.write_text("{}\n")
    (source / "model.safetensors").touch()  # identity-only validation; no weight loading
    args = train_parser().parse_args(
        [
            "--model-path",
            str(source),
            "--gpus",
            "0",
            "--phase",
            "smoke",
            "--output-root",
            str(tmp_path / "run"),
            "--smooth-dataset",
            str(wiki),
            "--longalign-path",
            str(long),
            "--qat-steps",
            "3",
            "--qat-kd-weight",
            ".2",
            "--qat-temperature",
            "1.5",
            "--rank-spread-weight",
            ".04",
        ]
    )
    config, printed = resolve_train(args)
    recipe, settings = recipe_settings(config)
    assert recipe.block_size == 128
    assert settings["rank_training"]["train_blocks"] == 3
    assert settings["rank_training"]["validation_blocks"] == 1
    assert settings["rank_training"]["spread_weight"] == 0.04
    assert settings["training"]["steps"] == 3
    assert settings["training"]["kl_weight"] == 0.2
    assert settings["training"]["temperature"] == 1.5
    root, spec = initialize(config)
    saved = json.loads((root / "resolved_config.json").read_text())
    assert {name: saved["options"][name] for name in TUNABLE_OPTIONS} == printed["options"]
    assert saved["options"]["gptq_damp"] == 0.01 and saved["options"]["rotation_steps"] == 1
    assert len(saved["options"]) > len(printed["options"])
    assert worker_config(root, spec).pipeline_options == config.pipeline_options
    assert initialize(replace(config, resume_run=True)) == (root, spec)
    for change in ({"qat_steps": 4}, {"gptq_damp": 0.03}):
        with pytest.raises(ValueError, match="identity"):
            initialize(
                replace(
                    config,
                    resume_run=True,
                    pipeline_options=replace(config.pipeline_options, **change),
                )
            )


def test_evaluation_modes_and_equals_syntax(source, tmp_path, capsys):
    base = [
        "--model-path",
        str(source),
        "--output-path",
        str(tmp_path / "result.json"),
        "--tasks=arc_easy",
        "--print-config",
    ]
    assert eval_main(base) == 0
    assert json.loads(capsys.readouterr().out)["model_type"] == "hf"
    code = "from twinquant.evaluation.cli import eval_main; import sys; eval_main(sys.argv[1:]); assert 'torch' not in sys.modules"
    subprocess.run(
        [sys.executable, "-c", code, *base, "--sample-shard", "0/2"],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=True,
    )
    assert resolve_eval(eval_parser().parse_args([*base, "--sample-shard", "0/2"])).log_samples
    for flags in (("--model-type", "qat"), ("--model-type", "qwen-qat"),
                  ("--eval-backend", "cached_graph"), ("--checkpoint", "old")):
        with pytest.raises(SystemExit):
            eval_parser().parse_args([*base, *flags])
    assert resolve_eval(eval_parser().parse_args([*base, "--batch-size", "3"])).batch_size == 3
    prepared = source / "prepared"
    prepared.mkdir()
    (prepared / "manifest.json").write_text("{}")
    with pytest.raises(ValueError, match="Historical"):
        resolve_eval(eval_parser().parse_args(base))


def test_registered_family_is_inferred_for_training_and_selectable_for_evaluation(
    monkeypatch, source
):
    import twinquant.adapters as adapters

    monkeypatch.setattr(adapters, "_REGISTRY", dict(adapters._REGISTRY))

    class Other(adapters.ModelAdapter):
        family = "example_decoder"

    adapters.register_adapter(Other())
    value = json.loads((source / "config.json").read_text())
    value["model_type"] = "example_decoder"
    (source / "config.json").write_text(json.dumps(value))
    config, _ = resolve_train(
        train_parser().parse_args(["--model-path", str(source), "--gpus", "0"])
    )
    assert config.model_family == "example_decoder"
    action = next(a for a in eval_parser()._actions if a.dest == "model_family")
    assert "example_decoder" in action.choices
    with pytest.raises(ValueError, match="unique"):
        adapters.register_adapter(Other())
