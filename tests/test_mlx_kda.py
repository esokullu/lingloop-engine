"""Check fused KDA against the pinned MLX-LM implementation."""

import unittest
from types import SimpleNamespace

try:
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.bailing_moe_v3 import BailingKDA, ModelArgs
    from mlx_lm.models.cache import ArraysCache
except ModuleNotFoundError:
    mx = None

if mx is not None:
    from scripts.mlx_model.kda import optimize_kda


@unittest.skipUnless(mx is not None, "MLX and MLX-LM are optional dependencies")
class FusedKDATests(unittest.TestCase):
    def setUp(self):
        mx.random.seed(4321)
        # The published head width also exercises MLX-LM's gated-delta Metal kernel on Mac.
        self.reference = BailingKDA(ModelArgs(hidden_size=64, num_attention_heads=2, head_dim=128))
        self.reference.eval()
        self.layer = SimpleNamespace(attention=self.reference)
        self.model = SimpleNamespace(layers=[self.layer])

    def assert_close(self, left, right):
        self.assertTrue(mx.allclose(left, right, rtol=1e-4, atol=2e-5).item())

    def check_cache_and_outputs(self):
        optimize_kda(self.model)
        fused = self.layer.attention
        self.assertIsNot(self.reference, fused)
        original_state, fused_state = ArraysCache(4), ArraysCache(4)
        original_state.prepare([5, 3])
        fused_state.prepare([5, 3])
        x = mx.random.normal((2, 5, 64))
        mask = original_state.make_mask(5)
        self.assert_close(self.reference(x, mask), fused(x, mask))
        self.assert_close(self.reference(x, mask, original_state), fused(x, mask, fused_state))
        for i in range(4):
            self.assert_close(original_state[i], fused_state[i])
        self.assert_close(original_state.lengths, fused_state.lengths)
        original_state.finalize()
        fused_state.finalize()
        token = mx.random.normal((2, 1, 64))
        self.assert_close(self.reference(token, cache=original_state), fused(token, cache=fused_state))
        for i in range(4):
            self.assert_close(original_state[i], fused_state[i])

    def test_float_prefill_padding_and_decode(self):
        self.check_cache_and_outputs()

    def test_quantized_prefill_padding_and_decode(self):
        nn.quantize(self.reference, group_size=32, bits=4)
        self.check_cache_and_outputs()
        packed = self.layer.attention.qkvfg
        self.assertIsNotNone(packed)
        for name in ("weight", "scales", "biases"):
            expected = mx.concatenate([p[name] for p in (
                self.reference.q_proj, self.reference.k_proj, self.reference.v_proj,
                self.reference.f_proj, self.reference.g_proj,
            )])
            self.assertTrue(mx.array_equal(packed[name], expected).item())

    def test_split_qkv_and_fg_formats_fallback_to_two_projections(self):
        self.reference.f_proj = nn.QuantizedLinear.from_linear(self.reference.f_proj, group_size=32, bits=4)
        self.reference.g_proj = nn.QuantizedLinear.from_linear(self.reference.g_proj, group_size=32, bits=4)
        self.check_cache_and_outputs()
        self.assertIsNone(self.layer.attention.qkvfg)
        self.assertIsNotNone(self.layer.attention.qkv)
        self.assertIsNotNone(self.layer.attention.fg)

    def test_mixed_projection_formats_keep_native_layer(self):
        self.reference.q_proj = nn.QuantizedLinear.from_linear(self.reference.q_proj, group_size=32, bits=4)
        optimize_kda(self.model)
        self.assertIs(self.layer.attention, self.reference)

    def test_mixed_convolution_dtypes_keep_native_layer(self):
        self.reference.k_conv1d.weight = self.reference.k_conv1d.weight.astype(mx.float16)
        optimize_kda(self.model)
        self.assertIs(self.layer.attention, self.reference)


if __name__ == "__main__":
    unittest.main()
