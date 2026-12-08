"""Exercise the launcher's quantization, placement and retry decisions."""

import argparse
import hashlib
import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.placement import MIB, Device, PlanError, measure, preferred_quant


ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = runpy.run_path(str(ROOT / "lingloop"))
PLANS = LAUNCHER["server_plans"]
MODELS = LAUNCHER["MODELS"]


class PlacementTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        directory = Path(temporary.name)
        for checkpoint in MODELS.values():
            (directory / checkpoint.filename).touch()
        self.args = argparse.Namespace(
            binary=directory / "llama-server", model=None, model_dir=directory, quant="auto", offline=True,
            placement="auto", expert_cache_mib=None, vram_mib=None, ubatch_size=None, parallel=None,
            ctx_size=32768, ctx_explicit=True, alias="lingloop", host="127.0.0.1", port=8080,
            threads=None, verbose=False,
        )

    def plan(self, device, measurement):
        with patch.dict(PLANS.__globals__, available_mib=lambda _: device.free_mib, measure=measurement):
            return next(PLANS(self.args, device))

    def test_amd_prefers_iq3_and_full_residency(self):
        device = Device("Vulkan0", "Radeon", 8192, 5200)
        command, env, model, placement, cache, *_ = self.plan(device, lambda *_: (4800, 7200, 400))
        self.assertEqual((model.name, placement, cache), (MODELS["iq3"].filename, "resident", 0))
        self.assertIn(r"^token_embd\.weight$=Vulkan0", command)
        self.assertNotIn("LINGLOOP_STRICT_EXPERTS", env)

    def test_t400_uses_streaming_with_iq3(self):
        device = Device("CUDA0", "T400", 4096, 1250)

        def measurement(command, *_):
            if "--moe-cache-mib" not in command:
                return 4500, 3000, 25
            return 700 + int(command[command.index("--moe-cache-mib") + 1]), 3000, 25

        command, env, model, placement, cache, needed, budget = self.plan(device, measurement)
        self.assertEqual((model.name, placement), (MODELS["iq3"].filename, "stream"))
        self.assertGreater(cache, 320)
        self.assertLessEqual(needed, budget)
        self.assertIn("--cpu-moe", command)
        self.assertEqual(env["LINGLOOP_STRICT_EXPERTS"], "1")

    def test_microbatch_and_slots_widen_to_the_measured_headroom(self):
        device = Device("Vulkan0", "Radeon", 8192, 5200)

        def measurement(command, *_):
            slots = int(command[command.index("--parallel") + 1])
            return 4140 + 24 * slots, 7200, 24 * slots

        command, env, model, placement, cache, needed, budget = self.plan(device, measurement)
        self.assertEqual(int(command[command.index("--ubatch-size") + 1]), 512)
        self.assertEqual(int(command[command.index("--batch-size") + 1]), 512)
        self.assertEqual(int(command[command.index("--parallel") + 1]), 4)
        self.assertLessEqual(needed, budget)

    def test_microbatch_falls_back_when_graph_buffers_do_not_fit(self):
        device = Device("Vulkan0", "Radeon", 4096, 1500)

        def measurement(command, *_):
            if int(command[command.index("--ubatch-size") + 1]) > 64:
                raise PlanError("compute buffers exceed device memory")
            return 1180, 1500, 25

        command, env, model, placement, cache, needed, budget = self.plan(device, measurement)
        self.assertEqual(int(command[command.index("--ubatch-size") + 1]), 64)
        self.assertLessEqual(needed, budget)

    def test_stream_on_a_small_card_shrinks_the_context_for_a_wider_graph(self):
        self.args.ctx_explicit = False
        device = Device("CUDA0", "T400", 4096, 1250)

        def measurement(command, *_):
            if "--moe-cache-mib" not in command:
                return 4500, 3000, 25
            cache = int(command[command.index("--moe-cache-mib") + 1])
            graph = int(command[command.index("--ubatch-size") + 1])
            ctx = int(command[command.index("--ctx-size") + 1])
            if cache < 384 and graph > 4:
                raise PlanError("no bank can serve this microbatch")
            if cache >= 384 and graph > 32:
                raise PlanError("no bank can serve this microbatch")
            state = ctx // 128
            return 700 + cache + state, 3000, state

        command, env, model, placement, cache, needed, budget = self.plan(device, measurement)
        self.assertEqual(placement, "stream")
        self.assertEqual(int(command[command.index("--ctx-size") + 1]), 8192)
        self.assertEqual(int(command[command.index("--moe-cache-mib") + 1]), 384)
        self.assertEqual(int(command[command.index("--ubatch-size") + 1]), 32)
        self.assertLessEqual(needed, budget)

    def test_small_stream_cache_keeps_a_single_token_microbatch(self):
        self.args.placement = "stream"
        self.args.expert_cache_mib = 96
        device = Device("CUDA0", "T400", 4096, 1250)
        command, env, model, placement, cache, *_ = self.plan(
            device, lambda *_: (700 + 96, 3000, 25))
        self.assertEqual((placement, cache), ("stream", 96))
        self.assertEqual(int(command[command.index("--ubatch-size") + 1]), 1)
        self.assertEqual(int(command[command.index("--batch-size") + 1]), 16)

    def test_explicit_microbatch_and_slots_skip_the_search(self):
        self.args.ubatch_size = 8
        self.args.parallel = 2
        device = Device("Vulkan1", "Radeon", 8192, 5200)
        command, env, model, placement, cache, *_ = self.plan(device, lambda *_: (4300, 7200, 24))
        self.assertEqual(int(command[command.index("--ubatch-size") + 1]), 8)
        self.assertEqual(int(command[command.index("--parallel") + 1]), 2)

    def test_apple_silicon_uses_physical_memory_for_quantization(self):
        device = Device("MTL0", "Apple GPU", 11000, 11000)
        for size, expected in ((12, "iq3"), (16, "q4")):
            with self.subTest(size=size), patch("platform.machine", return_value="arm64"), patch(
                "scripts.placement.subprocess.check_output", return_value=str(size * 1024**3)
            ):
                self.assertEqual(preferred_quant(device), expected)

    def test_startup_allocation_failure_allows_retry(self):
        run_server = LAUNCHER["run_server"]
        with patch("builtins.print"):
            cases = (("ErrorOutOfDeviceMemory", True), ("VK_ERROR_OUT_OF_DEVICE_MEMORY", True),
                     ("ggml_vulkan: Device memory allocation of size 23592960 failed.", True),
                     ("address already in use", False),
                     ("listening on http://127.0.0.1\nErrorOutOfDeviceMemory", False))
            for output, retry in cases:
                with self.subTest(output=output):
                    command = [sys.executable, "-c", f"print({output!r}); raise SystemExit(1)"]
                    self.assertEqual(run_server(command, None), (1, retry))

    def test_resident_plan_checks_host_weight_allowance(self):
        device = Device("Vulkan0", "Radeon", 8192, 5200)
        buffers = [{"kind": "device", "name": "Vulkan0", "model": 3700 * MIB, "context": 400 * MIB,
                    "compute": 3 * MIB, "total": 8192 * MIB, "free": 7250 * MIB},
                   {"kind": "host", "name": "Host", "model": 460 * MIB}]
        message = {"state": "measuring", "payload": {"result": "measured", "max": {"devices": buffers}}}
        response = argparse.Namespace(returncode=0, stderr="", stdout="cmd_child_to_router:state:" + json.dumps(message))
        with patch("scripts.placement.subprocess.run", return_value=response):
            with self.assertRaises(PlanError):
                measure(["server"], {}, device, 0)
            self.assertEqual(measure(["server"], {}, device, 461), (4359, 7250, 400))

    def test_download_publishes_only_verified_data(self):
        contents = b"GGUF test checkpoint"
        checkpoint = LAUNCHER["Checkpoint"]("test.gguf", len(contents), hashlib.sha256(contents).hexdigest())

        def write_partial(command, **_):
            Path(command[command.index("--output") + 1]).write_bytes(b"x" * len(contents))

        with patch("subprocess.run", side_effect=write_partial), self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            LAUNCHER["download"](self.args.model_dir, checkpoint)
        self.assertFalse((self.args.model_dir / checkpoint.filename).exists())
