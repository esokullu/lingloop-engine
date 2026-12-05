"""Inference-time fusion for MLX-LM 0.32.2 Bailing KDA layers."""

from copy import copy

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.bailing_moe_v3 import BailingKDA
from mlx_lm.models.cache import ArraysCache
from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk


def _linear_format(projection):
    # Rows are independently packed. Different checkpoint quantization
    # overrides or scale dtypes must continue to use their original operators.
    return (
        type(projection),
        getattr(projection, "group_size", None),
        getattr(projection, "bits", None),
        getattr(projection, "mode", None),
        tuple((name, value.dtype, value.shape[1:]) for name, value in projection.parameters().items()),
    )


def _join_linear(projections):
    first = projections[0]
    if type(first) not in (nn.Linear, nn.QuantizedLinear):
        return None
    if any(_linear_format(other) != _linear_format(first) for other in projections[1:]):
        return None
    joined = copy(first)
    for name in first.parameters():
        joined[name] = mx.concatenate([projection[name] for projection in projections], axis=0)
    return joined


class _FusedKDA(BailingKDA):
    def __init__(self, source, qkv, fg):
        nn.Module.__init__(self)
        self.num_heads = source.num_heads
        self.head_dim = source.head_dim
        self.conv_kernel_size = source.conv_kernel_size
        self.lower_bound = source.lower_bound
        self.qkv = qkv
        self.fg = fg
        self.conv = copy(source.q_conv1d)
        self.conv.groups *= 3
        self.conv.weight = mx.concatenate(
            [source.q_conv1d.weight, source.k_conv1d.weight, source.v_conv1d.weight], axis=0
        )
        self.b_proj = source.b_proj
        self.A_log = source.A_log
        self.dt_bias = source.dt_bias
        self.o_norm = source.o_norm
        self.o_proj = source.o_proj
        self.train(source.training)

    def __call__(self, x, mask=None, cache=None):
        # Use the upstream masked/right-padded convolution update and retain
        # its three independent histories in the standard four-entry cache.
        conv_cache = None
        if cache is not None:
            conv_cache = ArraysCache(1)
            conv_cache.lengths = cache.lengths
            if cache[0] is not None:
                conv_cache[0] = mx.concatenate([cache[i] for i in range(3)], axis=-1)
        convolved = self._causal_conv(self.qkv(x), self.conv, conv_cache, 0, mask)
        if conv_cache is not None:
            cache[0], cache[1], cache[2] = mx.split(conv_cache[0], 3, axis=-1)

        shape = (*x.shape[:2], self.num_heads, self.head_dim)
        q, k, v = (value.reshape(shape) for value in mx.split(convolved, 3, axis=-1))
        q, k = normalize_qk(q, k, inv_scale=self.head_dim**-0.5, eps=1e-6)
        f, g = mx.split(self.fg(x), 2, axis=-1)
        output, state = gated_delta_update(
            q, k, v, f.reshape(shape), self.b_proj(x).astype(mx.float32),
            self.A_log.reshape(self.num_heads, 1), self.dt_bias.reshape(self.num_heads, self.head_dim),
            state=None if cache is None else cache[3], mask=mask,
            use_kernel=not self.training, lower_bound=self.lower_bound,
        )
        if cache is not None:
            cache[3] = state
            cache.advance(x.shape[1])
        output = self.o_norm(output)
        output = output * mx.sigmoid(g.reshape(shape).astype(mx.float32)).astype(output.dtype)
        return self.o_proj(output.reshape(*x.shape[:2], -1))


def optimize_kda(model):
    """Pack compatible KDA projections after checkpoint loading for inference."""
    for layer in model.layers:
        source = layer.attention
        if type(source) is not BailingKDA:
            continue
        if not (source.q_conv1d.weight.dtype == source.k_conv1d.weight.dtype == source.v_conv1d.weight.dtype):
            continue
        qkv = _join_linear((source.q_proj, source.k_proj, source.v_proj))
        fg = _join_linear((source.f_proj, source.g_proj))
        if qkv is None or fg is None:
            continue
        joined = _FusedKDA(source, qkv, fg)
        # Materialize one layer at a time so old and new packed weights for the
        # full backbone do not coexist on memory-constrained machines.
        mx.eval(joined.parameters())
        layer.attention = joined
