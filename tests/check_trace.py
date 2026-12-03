"""Verify LingLoop's physical layer visits and top-8 selections in a native MCT1 routing trace."""

import argparse
import struct
import sys
from pathlib import Path


# The core runs twice using shared weights. A prefill microbatch that requests
# no logits skips the FFN in the final coda layer.
VISITS = [*range(1, 20), *range(4, 24)]


def read_exact(stream, size):
    data = stream.read(size)
    if len(data) != size:
        raise ValueError("truncated MCT1 trace")
    return data


def values(stream, fmt):
    layout = struct.Struct("<" + fmt)
    return layout.unpack(read_exact(stream, layout.size))


def check_trace(path):
    full = cropped = routed = 0
    with path.open("rb") as stream:
        if read_exact(stream, 4) != b"MCT1":
            raise ValueError("expected an MCT1 routing trace")
        _, top_k, groups = values(stream, "3I")
        if top_k != 8 or not 1 <= groups <= 23:
            raise ValueError("expected LingLoop cache groups with eight experts per token")
        physical = []
        for _ in range(groups):
            _, experts, n_layers = values(stream, "3I")
            if experts != 128 or not 1 <= n_layers <= 23:
                raise ValueError("invalid LingLoop expert group")
            physical.extend(values(stream, f"{n_layers}I"))
            values(stream, "2d3Q")  # Device split, host bytes and bank alignment.
            (n_tensors,) = values(stream, "I")
            if n_tensors != 3:
                raise ValueError("expected the gate, up and down projection sizes")
            values(stream, "3Q")
        if sorted(physical) != list(range(1, 24)):
            raise ValueError("cache groups must cover each physical MoE layer exactly once")

        visit = 0
        while record := stream.read(12):
            if len(record) != 12:
                raise ValueError("truncated routing record")
            layer, used, n_ids = struct.unpack("<3i", record)
            if layer == VISITS[0] and visit == len(VISITS) - 1:
                cropped += 1
                visit = 0
            if layer != VISITS[visit]:
                raise ValueError(f"graph {full + cropped + 1}, visit {visit + 1}: expected layer {VISITS[visit]}, got {layer}")
            if used != top_k or n_ids <= 0 or n_ids % used or n_ids > 32 * used:
                raise ValueError(f"invalid routing dimensions in layer {layer}: top-k {used}, ID count {n_ids}")
            for _ in range(n_ids // used):
                ids = values(stream, "8i")
                if len(set(ids)) != used or min(ids) < 0 or max(ids) >= 128:
                    raise ValueError(f"invalid top-8 expert IDs in layer {layer}: {ids}")
            routed += n_ids
            visit += 1
            if visit == len(VISITS):
                full += 1
                visit = 0
        if visit == len(VISITS) - 1:
            cropped += 1
        elif visit:
            raise ValueError(f"trace ends mid-graph after {visit} visits")
    if full == 0:
        raise ValueError("no full 39-visit graph found")
    return full, cropped, routed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path, help="closed trace written with LLAMA_MOE_CACHE_TRACE")
    args = parser.parse_args()
    try:
        full, cropped, routed = check_trace(args.trace)
    except (OSError, ValueError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print(f"PASS: {full} full graphs, {cropped} cropped graphs, {routed} valid routed expert IDs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
