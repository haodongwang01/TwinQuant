import tempfile
import unittest
import pytest
from pathlib import Path
from unittest.mock import patch
from twinquant.evaluation.config import EvalConfig


class PublicApiTests(unittest.TestCase):

    def test_evaluate_api_calls_shared_harness(self):
        from twinquant.evaluation import api as evaluation

        captured = {}

        def fake_run(config, **kwargs):
            captured["config"] = config
            return {"results": {"wikitext": {"word_perplexity,none": 10.0}}}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            from transformers import LlamaConfig
            with patch("twinquant.evaluation.cli.model_config", return_value=LlamaConfig()), patch(
                "twinquant.evaluation.harness.run", side_effect=fake_run
            ):
                result = evaluation.evaluate(
                    EvalConfig(
                        model_path=root / "model",
                        tasks="wikitext",
                        output_path=root / "result.json",
                        data_cache=root / "cache",
                    )
                )
        self.assertEqual(result.results["results"]["wikitext"]["word_perplexity,none"], 10.0)
        self.assertEqual(result.output_path, root / "result.json")
        self.assertEqual(captured["config"].model_type, "hf")
        self.assertEqual(captured["config"].tasks, "wikitext")

    @pytest.mark.real_model
    def test_default_winner_artifact_is_complete(self):
        config = EvalConfig()
        self.assertTrue(config.model_path.is_dir())
        from twinquant.inference.artifacts import read_manifest, checksum
        manifest = read_manifest(config.model_path)
        for entry in [manifest["root"], *manifest["layers"]]:
            self.assertEqual(checksum(config.model_path / entry["file"]), entry["sha256"])
