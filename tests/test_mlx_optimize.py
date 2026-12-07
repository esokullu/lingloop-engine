"""Verify full inference-time MLX fusions against the unoptimized LingLoop model."""

import unittest

try:
    import mlx.core as mx
    import mlx.nn as nn
except ModuleNotFoundError:
    mx = None

if mx is not None:
    from scripts.mlx_model.model import Model, ModelArgs
    from scripts.mlx_model.optimize import (
        _FusedLoopAdapter,
        _FusedMLA,
        _FusedMLP,
        _FusedSparseMoE,
        _FusedSwitchGLU,
        optimize_model,
    )


def _small_args():
    return ModelArgs(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=64,
        moe_shared_expert_intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=2,
        num_experts=8,
        num_experts_per_tok=2,
        num_shared_experts=1,
        n_group=2,
        topk_group=1,
        layer_group_size=2,
        head_dim=32,
        q_lora_rank=32,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=16,
        v_head_dim=16,
        loop_core_start=1,
        loop_core_end=5,
        loop_gate_rank=16,
    )


def _build_pair(*, quantize: bool, dtype):
    args = _small_args()
    models = []
    for _ in range(2):
        mx.random.seed(2027)
        m = Model(args)
        m.set_dtype(dtype)
        for reader in m.loop_adapter.attn_readers + m.loop_adapter.mlp_readers:
            reader.q = mx.random.normal(reader.q.shape, dtype=mx.float32) * 0.1
        for gate in m.loop_adapter.attn_gates + m.loop_adapter.mlp_gates:
            gate.set_dtype(mx.float32)
            gate.w_gain.weight = mx.random.normal(gate.w_gain.weight.shape, dtype=mx.float32) * 0.1
            gate.w_forget.weight = mx.random.normal(gate.w_forget.weight.shape, dtype=mx.float32) * 0.1
        if quantize:
            nn.quantize(
                m, group_size=32, bits=4,
                class_predicate=lambda p, mod: hasattr(mod, "to_quantized") and m.quant_predicate(p, mod),
            )
        m.eval()
        mx.eval(m.parameters())
        models.append(m)
    return models[0], models[1]


@unittest.skipUnless(mx is not None, "MLX and MLX-LM are optional dependencies")
class OptimizeModelTests(unittest.TestCase):
    def _check_prefill_and_decode(self, ref, opt, *, rtol, atol):
        optimize_model(opt)
        self.assertIsInstance(opt.loop_adapter, _FusedLoopAdapter)
        self.assertIsInstance(opt.layers[0].mlp, _FusedMLP)
        self.assertIsInstance(opt.layers[1].attention, _FusedMLA)
        self.assertIsInstance(opt.layers[1].mlp, _FusedSparseMoE)
        self.assertIsInstance(opt.layers[1].mlp.switch_mlp, _FusedSwitchGLU)
        self.assertIsInstance(opt.layers[1].mlp.shared_experts, _FusedMLP)

        # Prompt length 36 triggers SwitchGLU sorted_indices path (36 * 2 = 72 >= 64).
        prompt = mx.array([[i % 64 for i in range(36)]], dtype=mx.int32)
        c_ref, c_opt = ref.make_cache(), opt.make_cache()
        l_ref, l_opt = ref(prompt, c_ref), opt(prompt, c_opt)
        mx.eval(l_ref, l_opt)
        self.assertTrue(mx.allclose(l_ref, l_opt, rtol=rtol, atol=atol).item(),
                        f"prefill max diff={mx.max(mx.abs(l_ref - l_opt)).item()}")

        # Multi-step cached decode across all virtual slots.
        tok = mx.argmax(l_ref[:, -1:, :], axis=-1)
        for step in range(4):
            d_ref, d_opt = ref(tok, c_ref), opt(tok, c_opt)
            mx.eval(d_ref, d_opt)
            self.assertTrue(mx.allclose(d_ref, d_opt, rtol=rtol, atol=atol).item(),
                            f"decode step {step} max diff={mx.max(mx.abs(d_ref - d_opt)).item()}")
            tok = mx.argmax(d_ref[:, -1:, :], axis=-1)

    def test_float32_full_model_equivalence(self):
        ref, opt = _build_pair(quantize=False, dtype=mx.float32)
        self._check_prefill_and_decode(ref, opt, rtol=1e-4, atol=1e-4)

    def test_quantized_bfloat16_full_model_equivalence(self):
        ref, opt = _build_pair(quantize=True, dtype=mx.bfloat16)
        self._check_prefill_and_decode(ref, opt, rtol=2e-2, atol=2e-2)
        # Ensure CPU float32 promotion remains valid after optimization.
        opt.set_dtype(mx.float32)
        mx.eval(opt.parameters())
        out = opt(mx.array([[1, 2, 3]], dtype=mx.int32))
        mx.eval(out)
        self.assertEqual(out.dtype, mx.float32)


if __name__ == "__main__":
    unittest.main()
