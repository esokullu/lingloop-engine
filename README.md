# LingLoop Engine

A local OpenAI-compatible C++ server for WebBrain-LingLoop-8B-A1.3B GGUF. Its small-GPU profile targets 1.5 GB of VRAM. It keeps the routed expert weights in an SSD-backed memory map, lets the OS cache hot pages in RAM, and runs the selected expert projections on a single GPU. Python handles build, download and launch. Token generation runs in the native server.

## Run

Use Linux with an NVIDIA GPU and a compatible CUDA toolkit and driver, or an Apple Silicon Mac with Metal. Building requires a C++17 toolchain, Python 3.9+, CMake, Git, curl and tar. Ninja is optional. Put the model on a local SSD with at least 5.14 GB free for the Q4_K_M BF16Out file and additional space for the build. The initial build and model download need internet access. Inference runs locally.

```sh
./lingloop build                 # CUDA on Linux, Metal on macOS
./lingloop download              # resumes partial downloads and checks SHA-256
./lingloop serve                 # 32,768-token context
```

Run `./lingloop serve` for the normal 32,768-token context. For a quick 2,048-token test, use `./lingloop serve --experiment`. Adjust `n_ctx_slot` with `./lingloop serve --n_ctx_slot 8192` (or `--ctx-size 8192`). An explicit context size also takes precedence over `--experiment`. The startup log reports the resulting `n_ctx_slot`.

The default model ID is `lingloop`. To use an existing GGUF on another SSD, pass its path to `./lingloop serve -m /path/to/model.gguf`. Use `./lingloop devices` to list devices and `--device CUDA1`, for example, to select one. The server listens on loopback port 8080 by default. One request generates at a time.

```sh
curl http://127.0.0.1:8080/v1/models
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"lingloop","messages":[{"role":"user","content":"What is 17 times 23?"}],"temperature":0,"max_tokens":128}'
```

For the OpenAI Python client, use `OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")`. Chat requests accept `stream=True` for incremental output. The native server also exposes `/v1/completions` and `/health`.

## Memory and execution

The Q4_K_M BF16Out GGUF contains 23 physical MoE layers. Its 32,768-token profile allocated 1,079.6 MiB of Metal buffers with the full model on an Apple M4 Max. The full model also passed arithmetic, streamed chat and tool-call smoke tests. A physical 1.5 GB CUDA card remains untested. Each has 128 experts and selects eight per token. Core layers 4–19 run twice with shared weights, separate recurrent/attention state and independent routing decisions. Each visit gets its own routing lookup. An expert already in a GPU bank is reused. On a miss, the engine uploads that expert's quantized gate, up and down slices into reusable GPU slots. Different expert tensor layouts use separate banks.

| Q4_K_M resource | Placement |
| --- | --- |
| 3,973.5 MiB of routed expert weights | SSD-backed mapping, with OS-managed RAM caching. Expert ranges are excluded from eager startup prefetch. |
| 460.5 MiB BF16 output projection | CPU. The CPU also handles input embedding lookups. |
| Repeating blocks, FP32 loop adapter, attention/recurrent state and active experts | GPU, with a 320 MiB expert cache by default. GGML can schedule unsupported auxiliary operations on CPU. |

The default context is 32,768 tokens with a prompt microbatch of four. Before loading weights, the launcher asks the native runtime to size the model, state, cache and compute buffers on the selected device. It checks the plan against the smaller of available memory and a **1,400 MiB budget**, including **256 MiB reserved for runtime overhead**. It checks allocated GGML buffers again after loading. Device drivers, display usage and concurrent applications affect available VRAM. The CUDA profile disables graph capture to reduce unaccounted allocations.

For less available VRAM, reduce the expert cache and context. A smaller cache increases transfers. Frequent SSD page faults can dominate latency when host RAM is scarce. The OS controls the size of the host page cache.

```sh
./lingloop serve --expert-cache-mib 96 --ctx-size 1024 --verbose
```

`--ubatch-size` sets the maximum prompt tokens per GPU graph. Caches below 192 MiB default to a one-token microbatch. The runtime rejects cache sizes or GPU kernels that cannot serve all routed projections. With `--verbose`, startup reports cache slots and allocations, and graceful shutdown reports cache hits, uploads and CPU misses.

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
LLAMA_MOE_CACHE_TRACE=/tmp/lingloop.trace ./lingloop serve --verbose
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
# Stop the reference and launch ./lingloop serve --experiment on the same port, then run
python3 tests/cache_parity.py compare /tmp/lingloop-resident.json
```

## Source

The build verifies the native source archive and applies the three patches in `patches/`. They add the looped hybrid model, per-visit expert uploads with shared physical banks, and memory planning and demand paging. The pinned llama.cpp runtime supplies GGUF parsing, tokenization, quantized kernels, expert bank replacement, sampling and HTTP serving. [Native source revision](https://github.com/esokullu/llama.cpp/tree/a9cbbc9507f222b763994cb8f61ae482772b89c4) · [Upstream expert cache](https://github.com/esokullu/llama.cpp/blob/a9cbbc9507f222b763994cb8f61ae482772b89c4/docs/moe-cache.md)

The downloader pins the Q4_K_M BF16Out file and verifies its SHA-256 digest before making it available to the server. Model terms and architecture details are on the model card. [GGUF checkpoint](https://huggingface.co/webbrain-one/WebBrain-LingLoop-8B-A1.3B-GGUF/tree/d56d5d57ec98373a7db75a6a72f490e24c38e688) · [Model card](https://huggingface.co/webbrain-one/WebBrain-LingLoop-8B-A1.3B-GGUF)
