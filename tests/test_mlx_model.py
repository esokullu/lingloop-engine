"""LingLoop MLX architecture checks using a small native Bailing model."""

import unittest

try:
    import mlx.core as mx
    from mlx_lm.models.cache import ArraysCache, KVCache
except ModuleNotFoundError:
    mx = None

if mx is not None:
    from scripts.mlx_model.model import Model, ModelArgs


@unittest.skipUnless(mx is not None, "MLX and MLX-LM are optional dependencies")
class LingLoopMLXTests(unittest.TestCase):
    def setUp(self):
        mx.random.seed(2026)
        self.model = Model(ModelArgs(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            moe_intermediate_size=16,
            moe_shared_expert_intermediate_size=16,
            num_hidden_layers=6,
            num_attention_heads=2,
            num_experts=4,
            num_experts_per_tok=2,
            num_shared_experts=1,
            n_group=2,
            topk_group=1,
            layer_group_size=2,
            head_dim=8,
            q_lora_rank=8,
            kv_lora_rank=8,
            qk_nope_head_dim=4,
            qk_rope_head_dim=4,
            v_head_dim=4,
            loop_core_start=1,
            loop_core_end=4,
            loop_gate_rank=4,
        ))
        self.model.eval()
        self.tokens = mx.array([[4, 1, 3, 5]], dtype=mx.int32)

    def test_zero_loop_gates_match_the_base_model(self):
        expected = self.model.lm_head(self.model.model(self.tokens))
        self.assertTrue(mx.allclose(self.model(self.tokens), expected).item())

    def test_active_gates_change_logits_and_incremental_decode_matches_prefill(self):
        ungated = self.model(self.tokens)
        self._enable_gates()
        full = self.model(self.tokens)
        self.assertGreater(mx.max(mx.abs(ungated - full)).item(), 1e-3)

        cache = self.model.make_cache()
        prefix = self.model(self.tokens[:, :3], cache)
        last = self.model(self.tokens[:, 3:], cache)
        incremental = mx.concatenate((prefix, last), axis=1)
        self.assertTrue(mx.allclose(full, incremental, rtol=1e-4, atol=1e-4).item())

    def test_virtual_slots_keep_independent_attention_and_recurrent_state(self):
        cache = self.model.make_cache()
        self.assertEqual(len(cache), 9)
        self.assertEqual(len({id(slot) for slot in cache}), len(cache))
        self.assertIsInstance(cache[1], KVCache)
        self.assertIsInstance(cache[6], KVCache)
        self.assertIsInstance(cache[2], ArraysCache)
        self.assertIsInstance(cache[7], ArraysCache)
        self._enable_gates()
        mx.eval(self.model(self.tokens, cache))
        self.assertEqual(cache[1].offset, 4)
        self.assertEqual(cache[6].offset, 4)
        self.assertGreater(mx.max(mx.abs(cache[1].keys - cache[6].keys)).item(), 1e-4)
        self.assertGreater(mx.max(mx.abs(cache[2][3] - cache[7][3])).item(), 1e-4)

    def test_quantization_preserves_loop_adapter_layers(self):
        gate = self.model.loop_adapter.attn_gates[0]
        self.assertEqual(gate.w_gain.weight.dtype, mx.float32)
        self.assertFalse(self.model.quant_predicate("loop_adapter.attn_gates.0.w_gain", gate.w_gain))

    def _enable_gates(self):
        adapter = self.model.loop_adapter
        for gates in (adapter.attn_gates, adapter.mlp_gates):
            for gate in gates:
                gate.w_gain.weight = mx.full(gate.w_gain.weight.shape, 0.2, dtype=mx.float32)
