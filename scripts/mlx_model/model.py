"""MLX-LM architecture for the published WebBrain LingLoop checkpoint.

The base decoder and checkpoint transforms come from MLX-LM's Bailing V3.
The loop follows the publisher's LoopedBailingMoeV3ForCausalLM implementation
at https://huggingface.co/webbrain-one/WebBrain-LingLoop-8B-A1.3B/blob/6cd99926f92814c991585f48254dbd172cd8d162/looped_ling3.py.
This module is self-contained so it can accompany a converted checkpoint.
"""

import math
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models import bailing_moe_v3
from mlx_lm.models.base import create_attention_mask, create_ssm_mask
from mlx_lm.models.cache import ArraysCache, KVCache


_READER_MESSAGE_GROUP_BYTES = 16 * 1024**2


@dataclass
class ModelArgs(bailing_moe_v3.ModelArgs):
    loop_core_start: int = 4
    loop_core_end: int = 20
    loop_num_passes: int = 2
    loop_gate_rank: int = 64


def _rms_norm_fp32(x):
    return mx.fast.rms_norm(x.astype(mx.float32), None, 1e-6)


@mx.compile
def _gate_prep(x, message):
    return mx.concatenate((_rms_norm_fp32(x), _rms_norm_fp32(message)), axis=-1)


@mx.compile
def _gate_apply(x, message, forget_logits, gain_logits):
    forget = mx.tanh(forget_logits)
    gain = mx.tanh(gain_logits)
    delta = -forget * x.astype(mx.float32) + gain * message.astype(mx.float32)
    return x + delta.astype(x.dtype)


class DepthAttentionReader(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.q = mx.zeros((hidden_size,), dtype=mx.float32)
        self.scale = 1.0 / math.sqrt(hidden_size)

    def __call__(self, previous_states, dtype):
        scores = mx.sum(_rms_norm_fp32(previous_states) * self.q, axis=-1) * self.scale
        weights = mx.softmax(scores, axis=-1)
        message = mx.sum(weights[..., None] * previous_states.astype(mx.float32), axis=-2)
        return message.astype(dtype)


class CrossPassGate(nn.Module):
    def __init__(self, hidden_size, rank):
        super().__init__()
        self.w_down = nn.Linear(hidden_size * 2, rank, bias=False)
        self.w_forget = nn.Linear(rank, hidden_size, bias=False)
        self.w_gain = nn.Linear(rank, hidden_size, bias=False)
        self.w_forget.weight = mx.zeros((hidden_size, rank), dtype=mx.float32)
        self.w_gain.weight = mx.zeros((hidden_size, rank), dtype=mx.float32)

    def __call__(self, x, message):
        inputs = _gate_prep(x, message)
        state = self.w_down(inputs)
        return _gate_apply(x, message, self.w_forget(state), self.w_gain(state))


class LoopAdapter(nn.Module):
    def __init__(self, num_layers, hidden_size, rank):
        super().__init__()
        self.attn_readers = [DepthAttentionReader(hidden_size) for _ in range(num_layers)]
        self.attn_gates = [CrossPassGate(hidden_size, rank) for _ in range(num_layers)]
        self.mlp_readers = [DepthAttentionReader(hidden_size) for _ in range(num_layers)]
        self.mlp_gates = [CrossPassGate(hidden_size, rank) for _ in range(num_layers)]

    def read_messages(self, previous_states):
        # All readers see the same previous pass. Keep the original query parameters
        # so checkpoints and subsequent weight updates use the same names and layout.
        pairs = zip(self.attn_readers, self.mlp_readers)
        queries = mx.stack([reader.q for pair in pairs for reader in pair])
        states = previous_states.astype(mx.float32)
        scores = (_rms_norm_fp32(states) @ queries.T).swapaxes(-1, -2)
        weights = mx.softmax(scores * self.attn_readers[0].scale, axis=-1)

        # A decode step fits all messages in one matmul. For long prefill, produce
        # them in layer order, targeting at most 16 MiB of FP32 output per matmul.
        batch, length, _, hidden_size = states.shape
        bytes_per_layer = max(1, batch * length * hidden_size * 2 * 4)
        layers_per_group = max(1, _READER_MESSAGE_GROUP_BYTES // bytes_per_layer)
        for start in range(0, len(self.attn_readers), layers_per_group):
            end = min(start + layers_per_group, len(self.attn_readers))
            messages = weights[..., 2 * start : 2 * end, :] @ states
            for offset in range(0, 2 * (end - start), 2):
                yield messages[..., offset, :], messages[..., offset + 1, :]

    def run_layer(self, index, layer, hidden, messages, mask, cache):
        # Each gate changes the sublayer input. The residual retains the ungated hidden state.
        attn_message, mlp_message = messages
        inputs = self.attn_gates[index](hidden, attn_message.astype(hidden.dtype))
        hidden = hidden + layer.attention(layer.input_layernorm(inputs), mask, cache)
        inputs = self.mlp_gates[index](hidden, mlp_message.astype(hidden.dtype))
        return hidden + layer.mlp(layer.post_attention_layernorm(inputs))


class Model(bailing_moe_v3.Model):
    """Reuse each physical core layer across passes, with separate state slots."""

    def __init__(self, args):
        if not 0 <= args.loop_core_start < args.loop_core_end <= args.num_hidden_layers:
            raise ValueError("Invalid LingLoop core layer range")
        if args.loop_num_passes < 1 or args.loop_gate_rank < 1:
            raise ValueError("LingLoop pass count and gate rank must be positive")
        super().__init__(args)
        self._core_layers = range(args.loop_core_start, args.loop_core_end)
        self._num_slots = len(self.layers) + (args.loop_num_passes - 1) * len(self._core_layers)
        self.loop_adapter = LoopAdapter(len(self._core_layers), args.hidden_size, args.loop_gate_rank)

    def make_cache(self):
        cache = super().make_cache()
        for _ in range(1, self.args.loop_num_passes):
            for index in self._core_layers:
                cache.append(ArraysCache(size=4) if self.layers[index].is_linear else KVCache())
        return cache

    @property
    def quant_predicate(self):
        base_predicate = super().quant_predicate

        def predicate(path, module):
            return not path.startswith("loop_adapter.") and base_predicate(path, module)

        return predicate

    def __call__(self, tokens, cache=None):
        physical = self.layers
        if cache is None:
            cache = [None] * self._num_slots
        elif len(cache) != self._num_slots:
            raise ValueError(f"LingLoop requires {self._num_slots} cache slots, got {len(cache)}")

        model = self.model
        hidden = model.word_embeddings(tokens)
        # All passes see the same token positions. Compute masks before updating slots.
        attention_mask = None
        linear_mask = None
        if model.attention_index is not None:
            attention_mask = create_attention_mask(hidden, cache[model.attention_index], return_array=True)
        if model.linear_index is not None:
            linear_mask = create_ssm_mask(hidden, cache[model.linear_index])

        for index in range(self._core_layers.start):
            layer = physical[index]
            mask = linear_mask if layer.is_linear else attention_mask
            hidden = layer(hidden, mask, cache[index])
        prelude = hidden

        messages = None
        for pass_index in range(self.args.loop_num_passes):
            hidden = prelude
            states = []
            for core_index, index in enumerate(self._core_layers):
                layer = physical[index]
                mask = linear_mask if layer.is_linear else attention_mask
                if pass_index == 0:
                    hidden = layer(hidden, mask, cache[index])
                else:
                    slot = len(physical) + (pass_index - 1) * len(self._core_layers) + core_index
                    hidden = self.loop_adapter.run_layer(core_index, layer, hidden, next(messages), mask, cache[slot])
                if pass_index + 1 < self.args.loop_num_passes:
                    states.append(hidden)
            if states:
                messages = self.loop_adapter.read_messages(mx.stack(states, axis=-2))

        for index in range(self._core_layers.stop, len(physical)):
            layer = physical[index]
            mask = linear_mask if layer.is_linear else attention_mask
            hidden = layer(hidden, mask, cache[index])

        hidden = model.norm(hidden)
        if self.lm_head is None:
            return model.word_embeddings.as_linear(hidden)
        return self.lm_head(hidden)
