"""Inference-time projection packing and compiled ops for MLX LingLoop models."""

from copy import copy
from functools import lru_cache

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.activations import swiglu
from mlx_lm.models.bailing_moe_v3 import (
    BailingGate,
    BailingMLA,
    BailingMLP,
    BailingSparseMoE,
    _group_expert_select,
)
from mlx_lm.models.base import scaled_dot_product_attention
from mlx_lm.models.switch_layers import (
    QuantizedSwitchLinear,
    SwiGLU,
    SwitchGLU,
    SwitchLinear,
    _gather_sort,
    _scatter_unsort,
)

from .kda import _join_linear, optimize_kda
from .model import _READER_MESSAGE_GROUP_BYTES, CrossPassGate, LoopAdapter, _gate_prep


def _switch_format(projection):
    return (
        type(projection),
        getattr(projection, "group_size", None),
        getattr(projection, "bits", None),
        getattr(projection, "mode", None),
        getattr(projection, "global_scale", None),
        tuple(
            (name, value.dtype, value.shape[:1] + value.shape[2:])
            for name, value in projection.parameters().items()
        ),
    )


def _join_switch_linear(projections):
    first = projections[0]
    if type(first) not in (SwitchLinear, QuantizedSwitchLinear):
        return None
    if any(_switch_format(other) != _switch_format(first) for other in projections[1:]):
        return None
    joined = copy(first)
    for name in first.parameters():
        joined[name] = mx.concatenate([projection[name] for projection in projections], axis=1)
    return joined


@mx.compile
def _gate_apply_packed(x, message, fg):
    forget, gain = mx.split(mx.tanh(fg), 2, axis=-1)
    delta = -forget * x.astype(mx.float32) + gain * message.astype(mx.float32)
    return x + delta.astype(x.dtype)


@mx.compile
def _swiglu_split(gate_up):
    gate, up = mx.split(gate_up, 2, axis=-1)
    return swiglu(gate, up)


@mx.compile
def _mla_gate_mul(output, gate_in):
    return output * mx.sigmoid(gate_in.astype(mx.float32)).astype(output.dtype)[..., None]


@lru_cache(maxsize=16)
def _make_router(top_k, n_group, topk_group, scale):
    @mx.compile
    def _route(x, weight_t, expert_bias):
        logits = x.astype(mx.float32) @ weight_t
        return _group_expert_select(logits, expert_bias, top_k, n_group, topk_group, scale)

    return _route


@mx.compile
def _combine_moe(routed, scores, shared):
    return (routed * scores[..., None]).sum(axis=-2).astype(shared.dtype) + shared


class _FusedCrossPassGate(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.w_down_t = mx.contiguous(source.w_down.weight.T)
        self.w_fg_t = mx.contiguous(
            mx.concatenate([source.w_forget.weight, source.w_gain.weight], axis=0).T
        )

    def __call__(self, x, message):
        inputs = _gate_prep(x, message)
        fg = (inputs @ self.w_down_t) @ self.w_fg_t
        return _gate_apply_packed(x, message, fg)


class _FusedLoopAdapter(nn.Module):
    def __init__(self, source):
        super().__init__()
        pairs = zip(source.attn_readers, source.mlp_readers)
        self.queries_t = mx.contiguous(mx.stack([reader.q for pair in pairs for reader in pair]).T)
        self.scale = source.attn_readers[0].scale
        self.num_layers = len(source.attn_readers)
        self.attn_gates = [
            _FusedCrossPassGate(g) if type(g) is CrossPassGate else g for g in source.attn_gates
        ]
        self.mlp_gates = [
            _FusedCrossPassGate(g) if type(g) is CrossPassGate else g for g in source.mlp_gates
        ]

    def read_messages(self, previous_states):
        states = previous_states.astype(mx.float32)
        scores = (mx.fast.rms_norm(states, None, 1e-6) @ self.queries_t).swapaxes(-1, -2)
        weights = mx.softmax(scores * self.scale, axis=-1)

        batch, length, _, hidden_size = states.shape
        bytes_per_layer = max(1, batch * length * hidden_size * 2 * 4)
        layers_per_group = max(1, _READER_MESSAGE_GROUP_BYTES // bytes_per_layer)
        for start in range(0, self.num_layers, layers_per_group):
            end = min(start + layers_per_group, self.num_layers)
            messages = weights[..., 2 * start : 2 * end, :] @ states
            for offset in range(0, 2 * (end - start), 2):
                yield messages[..., offset, :], messages[..., offset + 1, :]

    def run_layer(self, index, layer, hidden, messages, mask, cache):
        attn_message, mlp_message = messages
        inputs = self.attn_gates[index](hidden, attn_message.astype(hidden.dtype))
        hidden = hidden + layer.attention(layer.input_layernorm(inputs), mask, cache)
        inputs = self.mlp_gates[index](hidden, mlp_message.astype(hidden.dtype))
        return hidden + layer.mlp(layer.post_attention_layernorm(inputs))


class _FusedMLA(BailingMLA):
    def __init__(self, source, qkvg=None, qkv=None):
        nn.Module.__init__(self)
        for name in (
            "num_heads", "q_lora_rank", "kv_lora_rank", "qk_nope_head_dim",
            "qk_rope_head_dim", "qk_head_dim", "v_head_dim", "scale",
            "q_a_layernorm", "q_b_proj", "kv_a_layernorm", "embed_q",
            "unembed_out", "dense", "rope",
        ):
            setattr(self, name, getattr(source, name))
        self.qkvg = qkvg
        self.qkv = qkv
        self.g_proj = None if qkvg is not None else source.g_proj
        self._s1 = self.q_lora_rank
        self._s2 = self._s1 + self.kv_lora_rank
        self._s3 = self._s2 + self.qk_rope_head_dim
        self.train(source.training)

    def __call__(self, x, mask=None, cache=None):
        batch, length, _ = x.shape
        if self.qkvg is not None:
            q_a, compressed, k_rope, gate_in = mx.split(
                self.qkvg(x), [self._s1, self._s2, self._s3], axis=-1
            )
        else:
            q_a, compressed, k_rope = mx.split(self.qkv(x), [self._s1, self._s2], axis=-1)
            gate_in = self.g_proj(x)

        q = self.q_b_proj(self.q_a_layernorm(q_a))
        q = q.reshape(batch, length, self.num_heads, self.qk_head_dim).transpose(0, 2, 1, 3)
        q_nope, q_rope = mx.split(q, [self.qk_nope_head_dim], axis=-1)

        kv_latent = self.kv_a_layernorm(compressed)
        k_rope = k_rope.reshape(batch, length, 1, self.qk_rope_head_dim).transpose(0, 2, 1, 3)

        offset = cache.offset if cache is not None else 0
        q_rope = self.rope(q_rope, offset=offset)
        k_rope = self.rope(k_rope, offset=offset)

        kv_latent = mx.expand_dims(kv_latent, axis=1)
        if cache is not None:
            kv_latent, k_rope = cache.update_and_fetch(kv_latent, k_rope)

        pe_scores = (q_rope * self.scale) @ k_rope.swapaxes(-1, -2)
        if mask is not None:
            pe_scores = mx.where(
                mask,
                pe_scores,
                mx.array(mx.finfo(pe_scores.dtype).min, pe_scores.dtype),
            )

        if length == 1:
            q_nope = self.embed_q(q_nope)
            keys = values = kv_latent
        else:
            keys = self.embed_q(kv_latent, transpose=False)
            values = self.unembed_out(kv_latent)

        output = scaled_dot_product_attention(
            q_nope, keys, values, cache=cache, scale=self.scale, mask=pe_scores,
        )
        if length == 1:
            output = self.unembed_out(output)

        output = _mla_gate_mul(output.transpose(0, 2, 1, 3), gate_in)
        return self.dense(output.reshape(batch, length, -1))


class _FusedMLP(nn.Module):
    def __init__(self, gate_up_proj, down_proj):
        super().__init__()
        self.gate_up_proj = gate_up_proj
        self.down_proj = down_proj

    def __call__(self, x):
        return self.down_proj(_swiglu_split(self.gate_up_proj(x)))


class _FusedSwitchGLU(nn.Module):
    def __init__(self, gate_up_proj, down_proj):
        super().__init__()
        self.gate_up_proj = gate_up_proj
        self.down_proj = down_proj

    def __call__(self, x, indices):
        x = mx.expand_dims(x, (-2, -3))
        indices = mx.stop_gradient(indices)
        do_sort = indices.size >= 64
        idx = indices
        inv_order = None
        if do_sort:
            x, idx, inv_order = _gather_sort(x, indices)
        x = _swiglu_split(self.gate_up_proj(x, idx, sorted_indices=do_sort))
        x = self.down_proj(x, idx, sorted_indices=do_sort)
        if do_sort:
            x = _scatter_unsort(x, inv_order, indices.shape)
        return x.squeeze(-2)


class _CompiledGate(nn.Module):
    def __init__(self, source):
        super().__init__()
        self.top_k = source.top_k
        self.n_group = source.n_group
        self.topk_group = source.topk_group
        self.routed_scaling_factor = source.routed_scaling_factor
        self.weight_t = mx.contiguous(source.weight.astype(mx.float32).T)
        self.expert_bias = source.expert_bias.astype(mx.float32)
        self._route = _make_router(
            self.top_k, self.n_group, self.topk_group, self.routed_scaling_factor
        )

    def __call__(self, x):
        return self._route(x, self.weight_t, self.expert_bias)


class _FusedSparseMoE(nn.Module):
    def __init__(self, gate, switch_mlp, shared_experts):
        super().__init__()
        self.gate = gate
        self.switch_mlp = switch_mlp
        self.shared_experts = shared_experts

    def __call__(self, x):
        indices, scores = self.gate(x)
        routed = self.switch_mlp(x, indices)
        return _combine_moe(routed, scores, self.shared_experts(x))


def optimize_loop_adapter(model):
    adapter = getattr(model, "loop_adapter", None)
    if type(adapter) is not LoopAdapter or not adapter.attn_readers:
        return
    fused = _FusedLoopAdapter(adapter)
    mx.eval(fused.parameters())
    model.loop_adapter = fused


def optimize_mla(model):
    for layer in model.layers:
        source = layer.attention
        if type(source) is not BailingMLA or source.q_lora_rank is None:
            continue
        qkvg = _join_linear((source.q_a_proj, source.kv_a_proj_with_mqa, source.g_proj))
        if qkvg is not None:
            joined = _FusedMLA(source, qkvg=qkvg)
        else:
            qkv = _join_linear((source.q_a_proj, source.kv_a_proj_with_mqa))
            if qkv is None:
                continue
            joined = _FusedMLA(source, qkv=qkv)
        mx.eval(joined.parameters())
        layer.attention = joined


def optimize_mlp_and_moe(model):
    for layer in model.layers:
        mlp = layer.mlp
        if type(mlp) is BailingMLP:
            gate_up = _join_linear((mlp.gate_proj, mlp.up_proj))
            if gate_up is not None:
                fused = _FusedMLP(gate_up, mlp.down_proj)
                mx.eval(fused.parameters())
                layer.mlp = fused
        elif type(mlp) is BailingSparseMoE:
            shared = mlp.shared_experts
            if type(shared) is BailingMLP:
                gate_up = _join_linear((shared.gate_proj, shared.up_proj))
                if gate_up is not None:
                    shared = _FusedMLP(gate_up, shared.down_proj)
            switch = mlp.switch_mlp
            if type(switch) is SwitchGLU and type(switch.activation) is SwiGLU:
                sgu = _join_switch_linear((switch.gate_proj, switch.up_proj))
                if sgu is not None:
                    switch = _FusedSwitchGLU(sgu, switch.down_proj)
            gate = _CompiledGate(mlp.gate) if type(mlp.gate) is BailingGate else mlp.gate
            fused = _FusedSparseMoE(gate, switch, shared)
            mx.eval(fused.parameters())
            layer.mlp = fused


def optimize_model(model):
    """Apply all inference-time weight fusions and compiled ops layer by layer."""
    optimize_loop_adapter(model)
    optimize_kda(model)
    optimize_mla(model)
    optimize_mlp_and_moe(model)
