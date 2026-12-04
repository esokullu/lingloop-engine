# LingLoop Engine

A local OpenAI-compatible server for WebBrain-LingLoop-8B-A1.3B. On Apple Silicon it can serve the 4-bit MLX checkpoint. The GGUF backend uses a C++ server with CUDA, Metal or Vulkan and can stream routed experts into a GPU cache when VRAM is tight.

## Run

### Apple Silicon (MLX)

Use native arm64 Python 3.11+ on macOS 14+. Install the pinned MLX dependencies, then run the launcher in that environment. On Apple Silicon the automatic backend prefers MLX.

```sh
python3 -m venv .venv-mlx
source .venv-mlx/bin/activate
python -m pip install -r requirements-mlx.txt
./lingloop download --backend mlx
./lingloop serve --experiment
```

The default [MLX checkpoint](https://huggingface.co/webbrain-one/WebBrain-LingLoop-8B-A1.3B-MLX-4bit) uses affine 4-bit quantization with group size 64 and keeps selected tensors at higher precision. The launcher uses the bundled loop-aware model class and does not execute Python from a downloaded checkpoint. Use `--mlx-model /path/to/checkpoint` for a local copy or `--offline` to serve only local files. Start with `--experiment` for a 2,048-token context. Omit it to use the default 32,768-token context.

To use GGUF on a Mac, build the Metal server and explicitly select it with `./lingloop serve --backend gguf`. In automatic mode an MLX startup failure can fall back to an existing GGUF build. An explicit `--backend mlx` reports the failure directly.

### GGUF (CUDA, Metal or Vulkan)

Use Linux with CUDA, Apple Silicon with Metal, or the experimental Windows Vulkan build. Building requires a C++17 toolchain, Python 3.9+, CMake, Git, curl and tar. Ninja is optional. Allow about 5.14 GB for Q4 and 4.35 GB for IQ3, plus build space. The initial build and model download need internet access. Inference runs locally.

```sh
./lingloop build                 # CUDA on Linux, Metal on macOS
./lingloop download --backend gguf  # resumes partial downloads and checks SHA-256
./lingloop serve --backend gguf     # 32,768-token context
```

On Windows, use `py -3 lingloop build --backend vulkan` in a shell with the MSVC toolchain and the Vulkan SDK (`glslc` and SPIR-V headers) configured. Run the same commands with `py -3 lingloop` in place of `./lingloop`. If CUDA auto-detects a GPU architecture unsupported by your toolkit, you can specify a target with `./lingloop build --cmake-arg=-DCMAKE_CUDA_ARCHITECTURES=75` (example for an NVIDIA T400).

For a quick GGUF test, use `./lingloop serve --backend gguf --experiment`. Adjust `n_ctx_slot` with `--n_ctx_slot 8192` or `--ctx-size 8192`. An explicit context size takes precedence over `--experiment`. The native startup log reports the resulting `n_ctx_slot`.

The default model ID is `lingloop`. To use an existing GGUF on another SSD, pass its path to `./lingloop serve -m /path/to/model.gguf`. Use `./lingloop devices` to list devices and `--device CUDA1`, for example, to select one. Without `--device`, the launcher selects the GPU with the most available memory. The server listens on loopback port 8080 by default. One request generates at a time.

```sh
curl http://127.0.0.1:8080/v1/models
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"lingloop","messages":[{"role":"user","content":"What is 17 times 23?"}],"temperature":0,"max_tokens":128}'
```

For the OpenAI Python client, use `OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")`. Chat requests accept `stream=True` for incremental output. The native server also exposes `/v1/completions` and `/health`.

## GGUF memory and execution

Auto mode prefers IQ3_M-Mixed-BF16Out on discrete GPUs with at most 8 GiB VRAM and Apple Silicon Macs with at most 12 GiB of physical unified memory. Larger devices start with Q4_K_M-BF16Out. The launcher measures the selected context before loading weights. It tries full GPU placement first. For the two published checkpoints it can also keep all experts on the GPU and move the output projection to the CPU. On a larger device it can try IQ3 before streaming. Streaming keeps a GPU cache and chooses its size from the available budget. A startup GPU allocation failure moves to the next fitting profile.

The launcher reserves 256 MiB for runtime overhead. On Windows it also checks system-wide dedicated VRAM when the adapter can be identified. Metal supplies its recommended working-set size, and Apple Silicon uses physical RAM for the quantization threshold. `--vram-mib` caps the detected GPU budget. `--plan-only` shows the chosen plan without starting the server.

Use `--quant q4` or `--quant iq3` to keep a particular checkpoint, `--placement resident` to require full GPU placement, and `--placement stream` to require expert streaming. `download` and `serve` can fetch the selected published checkpoint and verify its SHA-256. Before the executable is available, plain `download` selects Q4. With `serve --offline`, only existing model files are considered. If IQ3 is unavailable locally on a small GPU, you can explicitly select an installed Q4 checkpoint.

The model has 23 physical MoE layers with 128 experts each and selects eight per token. Core layers 4–19 run twice with shared weights and separate routing decisions. In streaming mode the nonresident weights are mapped from the SSD and the OS can keep frequently used pages in RAM. On a GPU cache miss, the engine uploads the selected expert's quantized slices. A smaller cache increases transfers, and SSD page faults can add latency when RAM is scarce. CUDA streaming disables graph capture to reduce unaccounted allocations.

```sh
./lingloop serve --expert-cache-mib 96 --ctx-size 1024 --verbose
```

`--expert-cache-mib` selects streaming unless `--placement auto` is explicit. `--ubatch-size` sets the maximum prompt tokens per GPU graph. Caches below 192 MiB default to a one-token microbatch. The runtime rejects cache sizes or GPU kernels that cannot serve all routed projections. With `--verbose`, startup reports cache slots and allocations, and graceful shutdown reports cache hits, uploads and CPU misses.

## Earlier measurements with the original Q4_K_M

With the original FP32-output checkpoint and a 2,048-token context on an Apple M4 Max, the 384 MiB cache profile allocated **770.3 MiB** of GGML device buffers. A warm run processed an 18-token prompt at 29.8 tokens/s and generated 48 tokens at **22.5 tokens/s**. The weights had already been read into the host page cache. SSD latency, available RAM, PCIe bandwidth and GPU kernels will affect speed on a discrete card.

With the original checkpoint, a 96 MiB expert cache, 1,024-token context and an 800 MiB configured budget, GGML allocated **466.0 MiB** on Metal. This profile processed a 1,000-token prompt in 70.5 seconds and correctly completed the arithmetic question at its end.

With that original checkpoint, across the API and parity checks the router recorded 145,224 expert selections. The cache uploaded 57,872 misses and computed zero misses on CPU. On three six-token continuations, every greedy token and tested log probability matched the same checkpoint with GPU-resident experts. Streamed chat, a structured function call, and a request through the OpenAI Python SDK also passed. Hardware testing used Metal on unified memory. The CUDA path and physical 1.5 GB cards still need hardware validation.

## Verify a deployment

For a quick test, start the server with a 2,048-token context in one terminal and run the smoke test in another. The test checks the model list, arithmetic, streamed chat, token usage and an optional tool call.

```sh
./lingloop serve --experiment
# In another terminal
python3 tests/smoke_server.py --alias lingloop --tools
```

To inspect both loop passes, record the native router trace. Stop the server with Ctrl-C after a request to flush it.

```sh
LLAMA_MOE_CACHE_TRACE=/tmp/lingloop.trace ./lingloop serve --placement stream --verbose
# After a request and graceful shutdown
python3 tests/check_trace.py /tmp/lingloop.trace
```

The saved reference in `tests/fixtures` was captured with the earlier FP32-output Q4 model. For an independent check of cache correctness, compare the same GGUF with resident and streamed experts. Run the resident reference **on a device with enough memory for all experts**. Use the same backend, context, microbatch, output-head placement and checkpoint on both runs.

```sh
build/bin/llama-server -m models/WebBrain-LingLoop-8B-A1.3B-Q4_K_M-BF16Out.gguf \
  -ngl 99 -ot '^output\.weight$=CPU' --no-op-offload --no-repack --fit off \
  --load-mode mmap --no-warmup -c 2048 -b 16 -ub 4 --parallel 1 --port 8080
# From another terminal
python3 tests/cache_parity.py capture /tmp/lingloop-resident.json
# Stop the reference and run ./lingloop serve --experiment --quant q4 --placement stream, then run
python3 tests/cache_parity.py compare /tmp/lingloop-resident.json
```

## Source

The build verifies the native source archive and applies the three patches in `patches/`. They add the looped hybrid model, per-visit expert uploads with shared physical banks, and memory planning and demand paging. The pinned llama.cpp runtime supplies GGUF parsing, tokenization, quantized kernels, expert bank replacement, sampling and HTTP serving. [Native source revision](https://github.com/esokullu/llama.cpp/tree/a9cbbc9507f222b763994cb8f61ae482772b89c4) · [Upstream expert cache](https://github.com/esokullu/llama.cpp/blob/a9cbbc9507f222b763994cb8f61ae482772b89c4/docs/moe-cache.md)

The downloader pins both BF16Out checkpoints and verifies the size and SHA-256 digest before making a downloaded file available to the server. Model terms and architecture details are on the model card. [GGUF checkpoints](https://huggingface.co/webbrain-one/WebBrain-LingLoop-8B-A1.3B-GGUF/tree/d56d5d57ec98373a7db75a6a72f490e24c38e688) · [Model card](https://huggingface.co/webbrain-one/WebBrain-LingLoop-8B-A1.3B-GGUF)

`scripts/convert_mlx.py` verifies the publisher's pinned BF16 checkpoint and converts its original weights and loop adapter to MLX safetensors. The conversion produces a fresh output directory with a SHA-256 manifest. The model card records the source revision and quantization recipe.
