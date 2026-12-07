"""Run the bundled LingLoop architecture through MLX-LM's local HTTP server."""

import argparse
import json
import logging
import sys
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path
from threading import Event

MLX_LM_VERSION = "0.32.2"
MLX_VERSION = "0.32.5"
MLX_INSTALL = f'python3 -m pip install "mlx=={MLX_VERSION}" "mlx-lm=={MLX_LM_VERSION}"'
MLX_UNAVAILABLE = 4  # startup/model failure for which auto mode can try GGUF
MIB = 1024 * 1024
STARTUP_RESERVE_MIB = 256
MODEL_PATTERNS = (
    "config.json", "generation_config.json", "model*.safetensors", "model*.safetensors.index.json",
    "tokenizer.json", "tokenizer_config.json", "tokenizer.model", "tokenizer.tiktoken", "tiktoken.model",
    "special_tokens_map.json", "added_tokens.json", "merges.txt", "vocab.json",
    "chat_template.jinja", "chat_templates/*.jinja",
)


class ServerError(RuntimeError):
    """HTTP server errors cannot be fixed by retrying on the same port."""


class OpenAIResponseMixin:
    def generate_response(self, *args, **kwargs):
        response = super().generate_response(*args, **kwargs)
        response["object"] = self.object_type
        return response

    def completion_usage_response(self, *args, **kwargs):
        response = super().completion_usage_response(*args, **kwargs)
        # MLX-LM 0.32.2 labels this final SSE chunk as a non-streaming response.
        response["object"] = self.object_type
        return response


def mlx_dependency_error():
    try:
        installed = metadata.version("mlx-lm")
        metadata.version("mlx")
    except metadata.PackageNotFoundError:
        return f"MLX is not installed. Run {MLX_INSTALL}."
    if installed != MLX_LM_VERSION:
        return f"LingLoop requires mlx-lm {MLX_LM_VERSION}, found {installed}. Run {MLX_INSTALL}."
    return None


def resolve_checkpoint(reference, revision, offline):
    path = Path(reference).expanduser()
    if path.is_dir():
        if revision:
            raise ValueError("--mlx-revision is only valid for a Hugging Face repository")
    elif path.is_absolute() or reference.startswith(("./", "../", "~", ".\\", "..\\")):
        raise ValueError(f"MLX model directory not found: {path}")
    else:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

        try:
            path = Path(snapshot_download(reference, revision=revision, allow_patterns=MODEL_PATTERNS,
                                          local_files_only=offline))
        except (HfHubHTTPError, LocalEntryNotFoundError) as exc:
            raise ValueError(f"Could not resolve MLX checkpoint {reference}: {exc}") from exc
    if not (path / "config.json").is_file() or not any(path.glob("model*.safetensors")):
        raise ValueError(f"Incomplete MLX checkpoint at {path}: expected config.json and model safetensors")
    return path.resolve()


def validate_checkpoint_config(config):
    if (config.get("model_type") != "bailing_hybrid"
            or config.get("architectures") != ["LoopedBailingMoeV3ForCausalLM"]):
        raise ValueError("The checkpoint is not a LingLoop model")


def trusted_model_classes(config):
    validate_checkpoint_config(config)
    if __package__:
        from .mlx_model.model import Model, ModelArgs
    else:
        from mlx_model.model import Model, ModelArgs
    return Model, ModelArgs


def load_lingloop(path):
    from mlx_lm.utils import load_model, load_tokenizer
    if __package__:
        from .mlx_model.optimize import optimize_model
    else:
        from mlx_model.optimize import optimize_model

    # Override the checkpoint's model_file with the same implementation shipped
    # in this repository. Neither the model nor the tokenizer executes Hub code.
    model, config = load_model(path, model_config={"model_file": None}, get_model_classes=trusted_model_classes,
                               trust_remote_code=False)
    optimize_model(model)
    tokenizer = load_tokenizer(path, {"trust_remote_code": False, "tool_parser_type": "glm47"},
                               eos_token_ids=config.get("eos_token_id"))
    return model, tokenizer, config


def output_budget(context_size, prompt_tokens, requested_tokens):
    remaining = context_size - prompt_tokens
    if remaining < 1:
        raise ValueError(f"Prompt has {prompt_tokens} tokens; context size {context_size} must leave room for a response")
    return min(remaining, requested_tokens)


def check_mlx_working_set(path, device_info):
    # This is a conservative startup guard, not a prediction of macOS memory pressure.
    limit = device_info.get("max_recommended_working_set_size")
    weight_bytes = sum(shard.stat().st_size for shard in path.glob("model*.safetensors"))
    if limit and weight_bytes + STARTUP_RESERVE_MIB * MIB > limit:
        raise RuntimeError(f"MLX weights ({weight_bytes // MIB} MiB) plus {STARTUP_RESERVE_MIB} MiB reserve "
                           f"exceed the recommended GPU working set ({limit // MIB} MiB)")


def check_context(path, requested):
    with (path / "config.json").open(encoding="utf-8") as stream:
        config = json.load(stream)
    validate_checkpoint_config(config)
    trained_context = config.get("max_position_embeddings")
    if trained_context is not None and requested > trained_context:
        raise ValueError(f"Context {requested} exceeds model limit {trained_context}")


@dataclass(frozen=True)
class ServerOptions:
    model: str
    max_tokens: int
    adapter_path: None = None
    allowed_origins: tuple = ()
    chat_template: str = ""
    # Ordinary short API requests should return content before hitting their
    # token cap. Clients can opt in via chat_template_kwargs.enable_thinking.
    chat_template_args: dict = field(default_factory=lambda: {"enable_thinking": False})
    decode_concurrency: int = 1
    draft_model: None = None
    kv_bits: None = None
    kv_group_size: int = 64
    min_p: float = 0.0
    num_draft_tokens: int = 0
    pipeline: bool = False
    prefill_step_size: int = 512
    prompt_cache_bytes: None = None
    prompt_cache_size: int = 1
    prompt_concurrency: int = 1
    quantized_kv_start: int = 0
    temp: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    trust_remote_code: bool = False
    use_default_chat_template: bool = False


def serve_checkpoint(args, path):
    from mlx_lm import server

    alias = args.alias

    class LingLoopProvider(server.ModelProvider):
        def __init__(self, cli_args):
            super().__init__(cli_args)
            self.ready = Event()
            self.startup_error = None

        def load(self, model_path, adapter_path=None, draft_model_path=None):
            if model_path not in (alias, "default_model") or adapter_path is not None or draft_model_path not in (None, "default_model"):
                raise ValueError(f"Only the configured model {alias!r} is available")
            if self.model is None:
                try:
                    self.model, self.tokenizer, _ = load_lingloop(path)
                    if server.mx.default_device() == server.mx.cpu:
                        # The CPU expert gather kernels require float32 activations.
                        # set_dtype leaves the packed integer quantized weights intact.
                        self.model.set_dtype(server.mx.float32)
                        server.mx.eval(self.model.parameters())
                    self.model_key = (str(path), None, None)
                except Exception as exc:
                    self.startup_error = exc
                    raise
                finally:
                    self.ready.set()
            return self.model, self.tokenizer

    class LingLoopGenerator(server.ResponseGenerator):
        def _generate(self):
            try:
                super()._generate()
            finally:
                server.mx.synchronize()
                server.mx.clear_streams()

        def _tokenize(self, tokenizer, request, generation_args):
            result = super()._tokenize(tokenizer, request, generation_args)
            generation_args.max_tokens = output_budget(args.context, len(result[0]), generation_args.max_tokens)
            return result

    class LingLoopHandler(OpenAIResponseMixin, server.APIHandler):
        def validate_model_parameters(self):
            super().validate_model_parameters()
            if self.requested_model == "default_model":
                self.requested_model = alias
            if self.requested_model != alias:
                raise ValueError(f"Only the configured model {alias!r} is available")
            if self.adapter is not None or self.requested_draft_model not in (None, "default_model"):
                raise ValueError("Adapters and draft models are not supported by LingLoop")
            if self.stream_options is not None:
                if not isinstance(self.stream_options, dict):
                    raise ValueError("stream_options must be a JSON object")
                self.stream_options.setdefault("include_usage", False)
            for message in self.body.get("messages") or []:
                if not isinstance(message, dict):
                    raise ValueError("Each message must be a JSON object")
                content = message.get("content")
                if isinstance(content, list) and any(
                    not isinstance(part, dict) or part.get("type") != "text" for part in content
                ):
                    raise ValueError("LingLoop accepts only text messages")

        def handle_models_request(self):
            model = {"id": alias, "object": "model", "created": self.created, "owned_by": "webbrain-one"}
            suffix = self.path.partition("?")[0].removeprefix("/v1/models")
            if suffix in ("", "/"):
                response, status = {"object": "list", "data": [model]}, 200
            elif suffix == "/" + alias:
                response, status = model, 200
            else:
                response, status = {"error": f"Only model {alias!r} is available"}, 404
            self._set_completion_headers(status)
            self.end_headers()
            self.wfile.write(json.dumps(response).encode())

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s - %(levelname)s - %(message)s")
    check_context(path, args.context)
    check_mlx_working_set(path, server.mx.device_info())
    server.maybe_set_recommended_wired_limit()
    options = ServerOptions(str(path), max_tokens=min(512, args.context - 1))
    provider = LingLoopProvider(options)
    generator = LingLoopGenerator(provider, server.LRUPromptCache(options.prompt_cache_size))
    try:
        while not provider.ready.wait(0.2):
            if not generator.is_healthy:
                raise RuntimeError("MLX worker exited before loading the model")
        if provider.startup_error is not None:
            raise RuntimeError(f"MLX could not load {path}: {provider.startup_error}") from provider.startup_error
        print(f"LingLoop selected MLX model {path} (alias {alias}, context {args.context})", flush=True)
        try:
            server._run_http_server(args.host, args.port, generator, handler_class=LingLoopHandler)
        except (OSError, RuntimeError) as exc:
            raise ServerError(f"MLX HTTP server: {exc}") from exc
    finally:
        generator.stop_and_join()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--alias", default="lingloop")
    parser.add_argument("--context", type=int, default=32768)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    if not 0 < args.port <= 65535 or args.context < 32:
        parser.error("require port 1..65535 and at least 32 context tokens")
    try:
        if not args.download and (reason := mlx_dependency_error()):
            raise ValueError(reason)
        if args.plan_only:
            if args.offline or Path(args.model).expanduser().is_dir():
                path = resolve_checkpoint(args.model, args.revision, args.offline)
                check_context(path, args.context)
            print(f"LingLoop MLX: {args.model}, context {args.context}, alias {args.alias}")
            return 0
        path = resolve_checkpoint(args.model, args.revision, args.offline)
        if args.download:
            print(f"MLX checkpoint at {path}")
        else:
            serve_checkpoint(args, path)
    except KeyboardInterrupt:
        return 130
    except ServerError as exc:
        print(exc, file=sys.stderr)
        return 1
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        print(exc, file=sys.stderr)
        return MLX_UNAVAILABLE
    return 0


if __name__ == "__main__":
    sys.exit(main())
