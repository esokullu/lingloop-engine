"""Convert the pinned full-precision WebBrain LingLoop release to 4-bit MLX."""

import argparse
import hashlib
import inspect
import json
import shutil
import tempfile
from importlib.metadata import version
from pathlib import Path

from mlx_conversion.acquire_source import SOURCE_REPO, SOURCE_REVISION, TOKENIZER_FILES, stage

MLX_LM_VERSION = "0.32.2"
MODEL_FILE = "lingloop_mlx_model.py"
MODEL_REPO = f"{SOURCE_REPO}-MLX-4bit"
HERE = Path(__file__).resolve().parent


def load_lingloop(source):
    """Load official weights with the checked-in model class and no repository code."""
    from mlx_lm.utils import load_model
    from mlx_model.model import Model, ModelArgs

    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    if config.get("architectures") != ["LoopedBailingMoeV3ForCausalLM"]:
        raise ValueError("Source does not declare the published LingLoop architecture")
    if any(key in config for key in ("quantization", "quantization_config", "model_file")):
        raise ValueError("Conversion requires LingLoop's native unquantized checkpoint")
    return load_model(source, lazy=True, strict=True, get_model_classes=lambda **_: (Model, ModelArgs))


def write_weight_shards(output, model):
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.utils import get_total_parameters, make_shards

    weights = dict(sorted(tree_flatten(model.parameters())))
    shards = make_shards(weights, max_file_size_gb=1)
    count = len(shards)
    index = {
        "metadata": {"total_size": sum(weight.nbytes for weight in weights.values()),
                     "total_parameters": get_total_parameters(model)},
        "weight_map": {},
    }
    for shard_index, shard in enumerate(shards, 1):
        name = f"model-{shard_index:05d}-of-{count:05d}.safetensors"
        print(f"Writing {name}", flush=True)
        mx.save_safetensors(str(output / name), shard, metadata={"format": "mlx"})
        index["weight_map"].update({key: name for key in shard})
    (output / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")


def write_card(output):
    card = f"""---
base_model: {SOURCE_REPO}
library_name: mlx
pipeline_tag: text-generation
tags:
  - mlx
  - mlx-lm
  - 4-bit
  - mixture-of-experts
  - looped-transformer
---

# WebBrain LingLoop 8B A1.3B for MLX (4-bit)

This is the MLX conversion of [WebBrain-LingLoop-8B-A1.3B](https://huggingface.co/{SOURCE_REPO}/tree/{SOURCE_REVISION}). The shared physical decoder layers, the learned cross-pass adapter, and the separate state for each loop pass are preserved.

Eligible matrices use 4-bit MLX affine quantization with group size 64. The embedding and output head stay in their source precision, and the loop adapter stays FP32. This conversion starts from the publisher's original weights, not a previously quantized GGUF.

## Run

On Apple Silicon, LingLoop Engine includes the loop implementation locally and loads the weights without importing Python files from the Hub. See [LingLoop Engine](https://github.com/esokullu/lingloop-engine).

The standalone MLX-LM command below opts into the reviewed `lingloop_mlx_model.py` included in this repository. MLX-LM {MLX_LM_VERSION} is the supported version for this export.

```sh
python -m pip install 'mlx==0.32.5' 'mlx-lm=={MLX_LM_VERSION}'
mlx_lm.generate --model {MODEL_REPO} \\
  --trust-remote-code --chat-template-config '{{"enable_thinking": false}}' \\
  --prompt 'Answer with just the number: what is 17 times 23?' --max-tokens 64
```

## Reproduce

From the LingLoop Engine checkout, install the pinned dependencies above and run:

```sh
python scripts/convert_mlx.py --source ./lingloop-bf16 --output ./lingloop-mlx-4bit
```

The converter checks upstream file digests before conversion. `SHA256SUMS` covers the packaged configuration, code, tokenizer and weight shards.

## Attribution

The looped checkpoint and adapter are from [WebBrain](https://huggingface.co/{SOURCE_REPO}). The base weights come from [inclusionAI/Ling-3.0-tiny](https://huggingface.co/inclusionAI/Ling-3.0-tiny), whose MIT notice is included as `LICENSE.inclusionAI`. The runtime extends [MLX-LM](https://github.com/ml-explore/mlx-lm), whose notice is included as `LICENSE.mlx-lm`. The base model's license notice concerns the upstream base material.
"""
    (output / "README.md").write_text(card, encoding="utf-8")


def convert(source, output, reuse_weights=None):
    from mlx_lm.utils import load_model, load_tokenizer, quantize_model, save_config
    from mlx_model.model import Model, ModelArgs

    if version("mlx-lm") != MLX_LM_VERSION:
        raise ValueError(f"Use mlx-lm=={MLX_LM_VERSION} to reproduce the LingLoop export")
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Output already exists: {output}")

    print("Checking pinned source checkpoint", flush=True)
    stage(source, reuse_weights)
    print("Loading source weights with the bundled MLX architecture", flush=True)
    model, config = load_lingloop(source)
    print("Quantizing eligible tensors to 4-bit affine", flush=True)
    model, config = quantize_model(model, config, group_size=64, bits=4, mode="affine")
    config.pop("auto_map", None)
    # Transformers uses this file even when it only loads the tokenizer. Its
    # typed Bailing configuration requires a float, while BF16 has an integer.
    if "kda_lower_bound" in config:
        config["kda_lower_bound"] = float(config["kda_lower_bound"])
    config["model_file"] = MODEL_FILE
    config["lingloop_source"] = {"repo": SOURCE_REPO, "revision": SOURCE_REVISION}

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".lingloop-mlx-") as staging:
        package = Path(staging) / "package"
        package.mkdir()
        write_weight_shards(package, model)
        save_config(config, package / "config.json")
        shutil.copyfile(inspect.getfile(Model), package / MODEL_FILE)
        for name in TOKENIZER_FILES:
            shutil.copyfile(source / name, package / name)
        for name in ("LICENSE.inclusionAI", "LICENSE.mlx-lm"):
            shutil.copyfile(HERE / "mlx_conversion" / name, package / name)
        write_card(package)

        print("Verifying exported model structure and hashes", flush=True)
        load_model(package, lazy=True, strict=True, model_config={"model_file": None},
                   get_model_classes=lambda **_: (Model, ModelArgs))
        tokenizer = load_tokenizer(package, tokenizer_config_extra={"trust_remote_code": False})
        if not tokenizer.encode("LingLoop"):
            raise ValueError("Exported tokenizer returned no tokens")
        with (package / "SHA256SUMS").open("w", encoding="utf-8") as sums:
            for path in sorted(package.iterdir()):
                if path.suffix in {".json", ".jinja", ".py", ".safetensors"}:
                    with path.open("rb") as handle:
                        digest = hashlib.file_digest(handle, "sha256").hexdigest()
                    sums.write(f"{digest}  {path.name}\n")
        package.rename(output)
    print(f"Exported {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Directory for the verified native checkpoint")
    parser.add_argument("--reuse-weights", type=Path, help="Directory of potential byte-identical source files")
    parser.add_argument("--output", type=Path, required=True, help="New MLX checkpoint directory")
    args = parser.parse_args()
    convert(args.source.resolve(), args.output.resolve(), args.reuse_weights)
