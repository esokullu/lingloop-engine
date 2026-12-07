"""Verify backend selection and the data-only MLX loading path."""

import argparse
import runpy
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts import mlx_server


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = runpy.run_path(str(ROOT / "lingloop"))
SELECT = LAUNCHER["selected_backend"]


def options(**overrides):
    args = dict(backend="auto", mlx_model=None, mlx_revision=None, device=None, binary=None, quant="auto")
    args.update(overrides)
    return argparse.Namespace(**args)


class MLXLauncherTests(unittest.TestCase):
    def test_apple_silicon_prefers_mlx_and_other_hosts_use_gguf(self):
        for apple_silicon, expected in ((True, "mlx"), (False, "gguf")):
            with self.subTest(apple_silicon=apple_silicon), patch.dict(
                SELECT.__globals__, is_apple_silicon=lambda: apple_silicon
            ):
                self.assertEqual(SELECT(options()), expected)

    def test_explicit_gguf_and_existing_gguf_arguments_keep_gguf(self):
        with patch.dict(SELECT.__globals__, is_apple_silicon=lambda: True):
            for overrides in ({"backend": "gguf"}, {"quant": "iq3"}, {"model": Path("legacy.gguf")},
                              {"device": "MTL0"}, {"expert_cache_mib": 96}):
                with self.subTest(overrides=overrides):
                    self.assertEqual(SELECT(options(**overrides)), "gguf")

    def test_explicit_mlx_model_and_incompatible_options(self):
        with patch.dict(SELECT.__globals__, is_apple_silicon=lambda: False):
            self.assertEqual(SELECT(options(mlx_model="/tmp/lingloop-mlx")), "mlx")
            self.assertEqual(SELECT(options(backend="mlx")), "mlx")
            for overrides in ({"mlx_model": "repo/model", "quant": "iq3"},
                              {"backend": "gguf", "mlx_model": "repo/model"},
                              {"mlx_revision": "main"}):
                with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                    SELECT(options(**overrides))

    def test_local_checkpoint_needs_no_hub(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "config.json").write_text("{}", encoding="utf-8")
            (path / "model.safetensors").touch()
            with patch.dict(sys.modules, {"huggingface_hub": None}):
                self.assertEqual(mlx_server.resolve_checkpoint(str(path), None, offline=True), path.resolve())
                with self.assertRaisesRegex(ValueError, "only valid for a Hugging Face"):
                    mlx_server.resolve_checkpoint(str(path), "main", offline=True)

    def test_trusted_loader_disables_checkpoint_python_and_sets_tool_parser(self):
        fake_utils = types.ModuleType("mlx_lm.utils")
        fake_utils.load_model = Mock(return_value=("model", {"eos_token_id": [1, 2]}))
        fake_utils.load_tokenizer = Mock(return_value="tokenizer")
        fake_opt = types.SimpleNamespace(optimize_model=Mock())
        with patch.dict(sys.modules, {"mlx_lm.utils": fake_utils, "scripts.mlx_model.optimize": fake_opt}):
            path = Path("lingloop-mlx")
            self.assertEqual(mlx_server.load_lingloop(path), ("model", "tokenizer", {"eos_token_id": [1, 2]}))
            fake_opt.optimize_model.assert_called_once_with("model")
            fake_utils.load_model.assert_called_once_with(
                path, model_config={"model_file": None}, get_model_classes=mlx_server.trusted_model_classes,
                trust_remote_code=False,
            )
            fake_utils.load_tokenizer.assert_called_once_with(
                path, {"trust_remote_code": False, "tool_parser_type": "glm47"}, eos_token_ids=[1, 2]
            )

    def test_token_budget_counts_prompt_and_output_together(self):
        self.assertEqual(mlx_server.output_budget(2048, 2000, 1024), 48)
        self.assertEqual(mlx_server.output_budget(2048, 1000, 512), 512)
        with self.assertRaisesRegex(ValueError, "leave room for a response"):
            mlx_server.output_budget(2048, 2048, 1)

    def test_base_bailing_checkpoint_is_not_lingloop(self):
        config = {"model_type": "bailing_hybrid", "architectures": ["BailingMoeV3ForCausalLM"]}
        with self.assertRaisesRegex(ValueError, "not a LingLoop model"):
            mlx_server.trusted_model_classes(config)

    def test_working_set_check_rejects_weights_without_headroom(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "model.safetensors").write_bytes(b"not real weights")
            with self.assertRaisesRegex(RuntimeError, "exceed the recommended GPU working set"):
                mlx_server.check_mlx_working_set(path, {"max_recommended_working_set_size": 256 * mlx_server.MIB})
            mlx_server.check_mlx_working_set(path, {"max_recommended_working_set_size": 257 * mlx_server.MIB})

    def test_usage_and_content_chunks_share_the_streaming_object_type(self):
        class PinnedUpstreamHandler:
            def generate_response(self):
                return {"object": "chat.completion.chunk", "choices": [{"delta": {"content": "text"}}]}

            def completion_usage_response(self):
                return {"object": "chat.completion", "choices": [], "usage": {"total_tokens": 10}}

        class Handler(mlx_server.OpenAIResponseMixin, PinnedUpstreamHandler):
            object_type = "chat.completion.chunk"

        handler = Handler()
        self.assertEqual(handler.generate_response()["object"], "chat.completion.chunk")
        self.assertEqual(handler.completion_usage_response(), {
            "object": "chat.completion.chunk", "choices": [], "usage": {"total_tokens": 10},
        })

    def test_chat_defaults_to_direct_answers(self):
        defaults = mlx_server.ServerOptions("checkpoint", max_tokens=64).chat_template_args
        self.assertEqual(defaults, {"enable_thinking": False})
