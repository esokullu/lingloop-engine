"""Compare the grouped LingLoop depth readers with the checkpoint's scalar equations."""

import unittest
from unittest.mock import patch

try:
    import mlx.core as mx
    import mlx_lm
except ModuleNotFoundError:
    mx = None

if mx is not None:
    from scripts.mlx_model.model import LoopAdapter


@unittest.skipUnless(mx is not None, "MLX and MLX-LM are optional dependencies")
class DepthReaderTests(unittest.TestCase):
    def test_batched_readers_preserve_each_learned_query(self):
        mx.random.seed(83)
        adapter = LoopAdapter(3, 32, 4)
        for reader in adapter.attn_readers + adapter.mlp_readers:
            reader.q = mx.random.normal(reader.q.shape)

        for shape in ((1, 1, 3, 32), (2, 13, 3, 32)):
            with self.subTest(shape=shape):
                states = mx.random.normal(shape).astype(mx.bfloat16)
                # The tiny budget gives the prefill a two-layer group and a one-layer tail.
                with patch("scripts.mlx_model.model._READER_MESSAGE_GROUP_BYTES", 14 * 1024):
                    messages = list(adapter.read_messages(states))
                self.assertEqual(len(messages), 3)
                for i, (attn_message, mlp_message) in enumerate(messages):
                    readers = (adapter.attn_readers[i], adapter.mlp_readers[i])
                    for actual, reader in zip((attn_message, mlp_message), readers):
                        expected = reader(states, mx.float32)
                        self.assertEqual(actual.dtype, mx.float32)
                        self.assertTrue(mx.allclose(actual, expected, atol=1e-5, rtol=1e-5).item())

    def test_gate_inputs_round_to_activation_dtype(self):
        mx.random.seed(17)
        adapter = LoopAdapter(2, 16, 4)
        for gate in (adapter.attn_gates[0], adapter.mlp_gates[0]):
            gate.w_gain.weight = mx.random.normal(gate.w_gain.weight.shape)
            gate.w_forget.weight = mx.random.normal(gate.w_forget.weight.shape)

        class Layer:
            input_layernorm = post_attention_layernorm = mlp = staticmethod(lambda x: x)

            @staticmethod
            def attention(x, mask, cache):
                return x

        hidden = mx.random.normal((1, 1, 16)).astype(mx.bfloat16)
        messages = [mx.random.normal(hidden.shape) for _ in range(2)]
        actual = adapter.run_layer(0, Layer(), hidden, messages, None, None)
        expected = hidden + adapter.attn_gates[0](hidden, messages[0].astype(hidden.dtype))
        expected = expected + adapter.mlp_gates[0](expected, messages[1].astype(expected.dtype))
        self.assertEqual(actual.dtype, mx.bfloat16)
        self.assertTrue(mx.array_equal(actual, expected).item())
