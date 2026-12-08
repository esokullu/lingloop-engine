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

The MLX decoder batches the 32 depth readers that attend to the same first-pass states. At startup, the server also combines compatible KDA projections and their three depthwise convolutions in memory. Both optimizations work with the existing MLX checkpoint. [KDA fusion in Rapid-MLX](https://github.com/raullenchai/Rapid-MLX/blob/ca61b2062e5d91020393de3df033396b65118d51/rapid_mlx/models/bailing_hybrid.py#L249-L264)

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

The default model ID is `lingloop`. To use an existing GGUF on another SSD, pass its path to `./lingloop serve -m /path/to/model.gguf`. Use `./lingloop devices` to list devices and `--device CUDA1`, for example, to select one. Without `--device`, the launcher selects the GPU with the most available memory. The server listens on loopback port 8080 by default. The launcher opens as many request slots as the measured headroom allows (up to 4, or 2 on Apple Silicon); `--parallel 1` restores strict serialization.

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

Within a placement the launcher then maximizes throughput with the same measurements: it takes the widest prompt graph the device accepts (512 tokens for resident weights, then 256, 128, 64, 16, 4 and 1), and afterwards spends the remaining headroom on request slots. Strict expert streaming caps the prompt graph at what the GPU expert banks can serve at once: 32 tokens from a 384 MiB cache, 4 tokens from 192 MiB, and one token below that. When a streamed plan would fall below 32 tokens per graph and the context was not requested explicitly, the launcher also tries smaller contexts (16384, 8192, 4096, 2048) because the freed KV memory buys a bigger expert cache and a wider graph. `--ubatch-size` and `--parallel` pin those two choices, and an explicit `--ctx-size` keeps the context.

On a Radeon Pro WX 5100 (8 GiB, Vulkan) this auto profile chose IQ3 resident with a 512-token graph at 32,768 tokens of context, and the same 597-token prompt that a 4-token graph processed at 17 tokens/s ran at 95 tokens/s (decode 5.4 tokens/s). On a T400 (4 GiB) it shrank 32,768 to 16,384 tokens, grew the expert cache to 512 MiB, and moved from a 4-token graph to 32 tokens per graph: 17 tokens/s prompt and 4.8–6.0 tokens/s decode instead of the earlier 0.6–0.8 and 1.9.

Use `--quant q4` or `--quant iq3` to keep a particular checkpoint, `--placement resident` to require full GPU placement, `--placement stream` to require expert streaming, and `--parallel N` to cap or raise the request slots. `download` and `serve` can fetch the selected published checkpoint and verify its SHA-256. Before the executable is available, plain `download` selects Q4. With `serve --offline`, only existing model files are considered. If IQ3 is unavailable locally on a small GPU, you can explicitly select an installed Q4 checkpoint.

The model has 23 physical MoE layers with 128 experts each and selects eight per token. Core layers 4–19 run twice with shared weights and separate routing decisions. In streaming mode the nonresident weights are mapped from the SSD and the OS can keep frequently used pages in RAM. On a GPU cache miss, the engine uploads the selected expert's quantized slices. A smaller cache increases transfers, and SSD page faults can add latency when RAM is scarce. CUDA streaming disables graph capture to reduce unaccounted allocations.

```sh
./lingloop serve --expert-cache-mib 96 --ctx-size 1024 --verbose
```

`--expert-cache-mib` selects streaming unless `--placement auto` is explicit. `--ubatch-size` sets the maximum prompt tokens per GPU graph. Auto mode caps that graph at what the expert cache can serve at once: 32 tokens from 384 MiB, 4 from 192 MiB, and one token below that. The runtime rejects cache sizes or GPU kernels that cannot serve all routed projections. With `--verbose`, startup reports cache slots and allocations, and graceful shutdown reports cache hits, uploads and CPU misses.

At weight load time (when accelerator free memory leaves at least 512 MiB headroom and weights are not in host quantized/repacked buffers), `patches/01-lingloop.patch` packs `loop_msg_query` across core layers for a single batched depth-reader per pass with binary-tree state concatenation, merges `[ctrl_gain; ctrl_forget]` per control site, and merges matching per-layer KDA input projections (`q`/`k`/`v`/`ssm_f_a`/`ssm_g_a`/`ssm_beta`) with LoRA and low-VRAM fallback. On an Apple M4 Max (64 GiB, Metal, `Q4_K_M-BF16Out`, `-ngl 99 -c 2048 -b 512 -ub 512 --parallel 1`, median of 5 warm runs after warmup), uncached 550-token prompt processing rose from **1,784.7 to 1,826.1 tok/s** and 64-token decode rose from **90.8 to 91.9 tok/s** (91.5 tok/s after the 550-token prefill; exact greedy parity on all tested prompts).

## MLX performance on Apple M4 Max

On an M4 Max with 64 GiB of unified memory, batching the readers and fusing the KDA layers together increased cached generation from **72.3 to 80.9 tokens/s** (about 12%). The benchmark ran the 4-bit model directly on the GPU with MLX 0.32.5 and macOS 26.0.1. Each row is the median of three warm runs in a fresh process, using the same 19-token prompt and 64 cached decode steps. Timings exclude model loading and HTTP serving. [Checkpoint at the tested revision](https://huggingface.co/webbrain-one/WebBrain-LingLoop-8B-A1.3B-MLX-4bit/tree/477ac2d0f72876090c4204008510676ab39d53c4)

| Variant (in test order) | Prompt (tok/s) | Cached generation (tok/s) |
|---|---:|---:|
| Baseline, round 1 | 573.4 | 72.3 |
| Batched readers, round 1 | 584.1 | 78.4 |
| Batched readers, round 2 | 589.4 | 78.5 |
| Baseline, round 2 | 570.7 | 71.6 |
| KDA fusion only | 576.2 | 75.0 |
| Batched readers and KDA fusion | 590.7 | 80.9 |

With KDA fusion off, batched readers improved generation by 8–10% in both test orders and reduced peak MLX memory from 5,485 to 5,307 MiB. The recommended GPU working set was 51.6 GiB. Swap usage stayed flat across all six blocks.

Each optimization on its own preserved the baseline's greedy choice at all 16 sampled positions across four prompts. Together they matched 15 of 16. At the differing position, the baseline favored a newline over `The` by 0.8125 logit units. KDA fusion alone tied the two tokens, and the combined version favored `The` by 0.125. All six runs produced the same 65-token greedy continuation on the separate timing prompt.

### Full projection packing and compiled ops

Packing the remaining inference-time projections and compiling the small elementwise/routing ops (`scripts/mlx_model/optimize.py`, `kda.py`, `model.py`) further increased cached generation on the same M4 Max (MLX 0.32.5, macOS 26.0.1, [checkpoint `477ac2d0`](https://huggingface.co/webbrain-one/WebBrain-LingLoop-8B-A1.3B-MLX-4bit/tree/477ac2d0f72876090c4204008510676ab39d53c4)) from **80.9 to 100.3 tokens/s** (+24%):

- **Loop adapter**: `mx.fast.rms_norm`, pre-stacked reader queries, fused `w_forget` + `w_gain` projections, and compiled cross-pass gate prep/apply.
- **KDA**: 5-way `q`/`k`/`v`/`f`/`g` projection fusion (with `qkv` + `fg` fallback) and compiled output norm + gate.
- **MLA**: 3-way `q_a_proj` + `kv_a_proj_with_mqa` + `g_proj` fusion and compiled output gate.
- **MLP & MoE**: fused dense/shared `gate_proj` + `up_proj`, fused routed `SwitchGLU` `gate_proj` + `up_proj` (`gather_qmm`), pre-cast FP32 router weights, and compiled group routing + weighted combine.

Measured on the 4-bit checkpoint with a 17-token prompt and 64 cached decode steps (median of three warm runs after one warmup): **100.3 tok/s** cached decode (runs: 99.3, 100.3, 101.2 tok/s), **337.7 tok/s** prompt, **5,354 MB** peak MLX memory, and **1.96 s** load + optimization time. Both `main` and the optimized path produced the identical 64-token greedy continuation.

### Streaming chat API on Apple M4 Max

The same M4 Max served the 4-bit checkpoint over the local OpenAI-compatible `/v1/chat/completions` endpoint with a 2,048-token context. Compared with the baseline (`46c559a`), the optimized server (`419ff59`) delivered the first visible text **7.3 ms earlier** on the short prompt and **95.0 ms earlier** on the long prompt (median reductions of 8.1% and 18.1%). After the first text arrived, median streaming throughput increased by **11.0%** and **10.3%**, respectively.

| Prompt tokens (including template) | Version | Median time to first text (ms) | p95 time to first text (ms) | Median stream rate (tok/s) | Median time to finish (ms) |
|---:|---|---:|---:|---:|---:|
| 49 | Baseline | 89.5 | 91.8 | 71.78 | 1,859.5 |
| 49 | Optimized | 82.3 | 83.9 | 79.69 | 1,675.6 |
| 1,011 | Baseline | 526.0 | 564.9 | 70.72 | 2,328.0 |
| 1,011 | Optimized | 431.0 | 455.8 | 78.03 | 2,070.9 |

Four fresh server processes ran on AC power in baseline → optimized → optimized → baseline order. After one warm-up per process, the client alternated short and long requests sequentially. Each table row summarizes 20 requests (nearest-rank p95). All 80 timed requests reached `[DONE]`, reported zero cached prompt tokens and returned the same 128-token text for each workload across versions. Both test orders showed earlier first text and faster streaming.

The client measured time to first text from request send to the first nonempty SSE content delta, and time to finish through `[DONE]`. It estimated the stream rate by dividing the reported completion token count minus one by the elapsed time between the first and last nonempty content deltas.

## GGUF results on 4 GiB and 8 GiB GPUs

Tests used the NVIDIA T400 (4 GiB) with CUDA in WSL2 on NVIDIA driver 596.21 and the AMD Radeon Pro WX 5100 (8 GiB) with Vulkan on Windows driver 30.0.13018.2. Other workloads shared both cards. The launcher saw 1,532–1,710 MiB available on the T400 in the adaptive runs and used a 5,200 MiB budget on the WX 5100. The context column is the server's reported `n_ctx_slot`. Each timed run used the same 34-token arithmetic prompt and returned `391`. GPU buffers include the model, expert cache, context state and compute buffers reported by the server.

| GPU | GGUF checkpoint | Context | Placement | Expert cache (MiB) | GPU buffers (MiB) | Prompt (tok/s) | Generation (tok/s) |
|---|---|---:|---|---:|---:|---:|---:|
| T400 | `IQ3_M-Mixed-BF16Out` | 32,768 | Auto, streamed experts | 640 | 1,359.2 | 0.82 | 1.89 |
| T400 | `Q4_K_M-BF16Out` | 2,048 | Streamed experts | 768 | 1,149.1 | 0.55 | 1.31 |
| T400 | `Q4_K_M-BF16Out` | 32,768 | Forced streaming | 320 | 1,040.1 | 0.63 | 1.36 |
| WX 5100 | `IQ3_M-Mixed-BF16Out` | 32,768 | Auto, GPU-resident | 0 | 4,531.8 | 16.44 | 5.40 |
| WX 5100 | `Q4_K_M-BF16Out` | 2,048 | GPU-resident experts, CPU output head | 0 | 4,485.8 | 13.11 | 2.97 |
| WX 5100 | `Q4_K_M-BF16Out` | 32,768 | GPU-resident experts, CPU output head | 0 | 4,823.5 | 16.32 | 5.04 |
| WX 5100 | `Q4_K_M-BF16Out` | 32,768 | Forced streaming | 320 | 1,039.9 | 1.70 | 1.59 |

On the T400, IQ3 still needed streaming. Its 32K run logged 4,865 expert cache hits and 3,378 uploads, with zero misses computed on the CPU. Model listing, short completion, streaming and tool calling passed in a separate T400 Q4 run at 2K with a 320 MiB cache. IQ3 at 32K was checked with short inference.

On the WX 5100, IQ3 fit fully on the GPU at 32K. Fully resident Q4 exceeded the available budget. Moving only the output head to the CPU kept every Q4 expert on the GPU at both contexts. In the forced Q4 streaming run at 32K, the runtime uploaded 7,762 MiB of expert weights with zero CPU expert computations. That run was substantially slower than keeping the Q4 experts resident. The test recorded transfers and did not isolate SSD reads. Model listing, short completion, streaming and tool calling passed on AMD with resident Q4 experts at 2K and fully resident IQ3 at 32K.

The 32K IQ3 run on the WX 5100 peaked at 7,575 MiB of device-wide dedicated memory, including the other workloads. A peak sample is unavailable for the T400 IQ3 run. For the 32K Q4 runs with the 320 MiB cache, sampled device-wide peaks were 3,444 MiB on the T400 and 4,074 MiB on the WX 5100. The server's peak resident host memory was 3,633 MiB and 3,328 MiB, respectively. CPU peaks were 72% and 461% on a scale where 100% is one logical core. CPU and host memory samples are unavailable for the adaptive runs. The 32K tests allocated that context and ran short prompts.

## Earlier measurements with the original Q4_K_M

With the original FP32-output checkpoint and a 2,048-token context on an Apple M4 Max, the 384 MiB cache profile allocated **770.3 MiB** of GGML device buffers. A warm run processed an 18-token prompt at 29.8 tokens/s and generated 48 tokens at **22.5 tokens/s**. The weights had already been read into the host page cache. SSD latency, available RAM, PCIe bandwidth and GPU kernels will affect speed on a discrete card.

With the original checkpoint, a 96 MiB expert cache, 1,024-token context and an 800 MiB configured budget, GGML allocated **466.0 MiB** on Metal. This profile processed a 1,000-token prompt in 70.5 seconds and correctly completed the arithmetic question at its end.

With that original checkpoint, across the API and parity checks the router recorded 145,224 expert selections. The cache uploaded 57,872 misses and computed zero misses on CPU. On three six-token continuations, every greedy token and tested log probability matched the same checkpoint with GPU-resident experts. Streamed chat, a structured function call, and a request through the OpenAI Python SDK also passed. These earlier measurements used Metal on unified memory.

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
