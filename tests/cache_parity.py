"""Compare native llama-server decode results across two sequential server runs."""

import argparse
import json
import math
import sys
from pathlib import Path

from smoke_server import request_json, require


PROMPTS = [
    "The first ten numbers in English are one, two, three, four,",
    "The first ten numbers in Spanish are uno, dos, tres, cuatro,",
    "The first ten prime numbers in ascending order are 2, 3, 5, 7,",
]


def probe(root, steps, timeout):
    rows = []
    for prompt in PROMPTS:
        result = request_json(root + "/completion", {
            "prompt": prompt, "n_predict": steps, "return_tokens": True,
            "n_probs": 8, "post_sampling_probs": False,
            "temperature": 0, "repeat_penalty": 1, "seed": 1, "cache_prompt": False,
        }, timeout)
        tokens = result["tokens"]
        probs = result["completion_probabilities"]
        require(len(tokens) == len(probs) == steps, f"Expected {steps} decode steps for {prompt!r}, got {len(tokens)}")
        trace = []
        for token, entry in zip(tokens, probs):
            ranking = entry["top_logprobs"]
            require(entry["id"] == token, "Returned token and logprob token disagree")
            require(len({item["id"] for item in ranking}) == 8, "Expected eight unique candidate token IDs")
            require(all(math.isfinite(item["logprob"]) for item in ranking), "Non-finite candidate log probability")
            require(math.isfinite(entry["logprob"]), "Non-finite selected log probability")
            trace.append({
                "id": token, "logprob": entry["logprob"],
                "top": [[item["id"], item["logprob"]] for item in ranking],
            })
        rows.append({"prompt": prompt, "trace": trace})
        print(f"{result['model']}: {prompt!r} -> {result['content']!r}", flush=True)
    return {"version": 1, "steps": steps, "rows": rows}


def compare(reference, candidate, atol):
    require(reference["version"] == candidate["version"] == 1, "Unsupported trace format")
    require(reference["steps"] == candidate["steps"], "Different numbers of decode steps")
    require([row["prompt"] for row in reference["rows"]] == PROMPTS, "Reference does not match this prompt suite")
    require([row["prompt"] for row in candidate["rows"]] == PROMPTS, "Candidate does not match this prompt suite")
    max_delta = 0.0
    for ref, test in zip(reference["rows"], candidate["rows"]):
        require(len(ref["trace"]) == len(test["trace"]) == reference["steps"], "Incomplete decode trace")
        for index, (a, b) in enumerate(zip(ref["trace"], test["trace"])):
            where = f"prompt {ref['prompt']!r}, decode step {index + 1}"
            require(a["id"] == b["id"], f"Greedy token changed at {where}: {a['id']} vs {b['id']}")
            a_top, b_top = dict(a["top"]), dict(b["top"])
            # Comparing the leading three from each distribution against the saved eight
            # allows near-equal candidates to swap rank at the comparison boundary.
            ids = {tok for tok, _ in a["top"][:3]} | {tok for tok, _ in b["top"][:3]}
            require(ids <= a_top.keys() and ids <= b_top.keys(), f"Top candidates disagree at {where}")
            for token, left, right in [(a["id"], a["logprob"], b["logprob"])] + [
                (token, a_top[token], b_top[token]) for token in sorted(ids)
            ]:
                delta = abs(left - right)
                require(delta <= atol, f"Token {token} logprob changed at {where}: {left:.5f} vs {right:.5f} (|Δ| {delta:.5f} > {atol:g})")
                max_delta = max(max_delta, delta)
    return max_delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "compare"))
    parser.add_argument("reference", type=Path, help="JSON file to write on capture and read on compare")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080", help="llama-server root or OpenAI base URL")
    parser.add_argument("--steps", type=int, help="tokens per capture prompt, default 6 (compare uses the saved count)")
    parser.add_argument("--atol", type=float, default=0.1, help="absolute tolerance in natural-log probability units")
    parser.add_argument("--timeout", type=float, default=300, help="HTTP socket timeout in seconds")
    args = parser.parse_args()
    root = args.base_url.rstrip("/").removesuffix("/v1")
    require(math.isfinite(args.atol) and args.atol >= 0, "--atol must be finite and non-negative")
    if args.mode == "capture":
        steps = args.steps if args.steps is not None else 6
        require(steps >= 2, "--steps must be at least 2 to exercise autoregressive decoding")
        reference = probe(root, steps, args.timeout)
        args.reference.write_text(json.dumps(reference, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        print(f"Wrote {len(PROMPTS) * steps} decode steps to {args.reference}")
    else:
        require(args.steps is None, "Comparison uses the step count saved with the reference")
        reference = json.loads(args.reference.read_text(encoding="utf-8"))
        steps = reference["steps"]
        require(type(steps) is int and steps >= 2, "Invalid decode step count in reference")
        candidate = probe(root, steps, args.timeout)
        delta = compare(reference, candidate, args.atol)
        print(f"Matched all {len(PROMPTS) * steps} greedy tokens, largest tested absolute logprob difference {delta:.6f}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError) as error:
        sys.exit(f"Parity check failed: {error}")
