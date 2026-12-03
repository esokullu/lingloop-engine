"""Exercise the OpenAI endpoints of a running LingLoop server using the standard library."""

import argparse
import json
import re
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def require(condition, message):
    if not condition:
        raise ValueError(message)


def api_request(url, payload, timeout):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        return urlopen(req, timeout=timeout)
    except HTTPError as exc:
        with exc:
            detail = exc.read(2048).decode("utf-8", errors="replace")
        raise ValueError(f"{url} returned HTTP {exc.code}: {detail}") from exc


def request_json(url, payload, timeout):
    with api_request(url, payload, timeout) as response:
        return json.load(response)


def check_usage(usage):
    require(isinstance(usage, dict), "Response did not include token usage")
    for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
        require(type(usage.get(field)) is int and usage[field] > 0, f"Invalid {field} in {usage}")
    require(usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"], "Inconsistent token totals")


def check_completion(base, model, timeout):
    # This is the raw (untamplated) parity prompt published on the GGUF model card.
    result = request_json(base + "/completions", {
        "model": model, "prompt": "Question: What is 17 times 23? Answer:",
        "temperature": 0, "seed": 1, "max_tokens": 32,
    }, timeout)
    require(result.get("object") == "text_completion", f"Unexpected completion envelope: {result}")
    choice, = result["choices"]
    require(re.search(r"\b391\b", choice["text"]), f"Expected 391 in arithmetic response, got {choice['text']!r}")
    require(choice["finish_reason"] in ("stop", "length"), "Missing raw completion finish reason")
    check_usage(result.get("usage"))
    print(f"Raw completion: {choice['text'].strip()} ({result['usage']['completion_tokens']} tokens)")


def event_data(response):
    """Read event frames incrementally, including multiple data lines and SSE comments."""
    lines = []
    for line in response:
        line = line.decode("utf-8").rstrip("\r\n")
        if line.startswith("data:"):
            lines.append(line[5:].removeprefix(" "))
        elif not line and lines:
            yield "\n".join(lines)
            lines.clear()
    require(not lines, "Truncated SSE event")


def check_chat(base, model, timeout):
    payload = {
        "model": model, "messages": [{"role": "user", "content": "Count from one to five in English words."}],
        "temperature": 0, "seed": 1, "max_tokens": 96, "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    parts = []
    finish = None
    usage = None
    completion_id = None
    done = False
    with api_request(base + "/chat/completions", payload, timeout) as response:
        require(response.headers.get_content_type() == "text/event-stream", "Streaming chat must return text/event-stream")
        for data in event_data(response):
            if data == "[DONE]":
                done = True
                break
            chunk = json.loads(data)
            require(chunk.get("object") == "chat.completion.chunk", f"Unexpected SSE chunk: {chunk}")
            require(isinstance(chunk.get("id"), str) and chunk["id"], "Missing SSE completion ID")
            if completion_id is None:
                completion_id = chunk["id"]
            require(chunk["id"] == completion_id, "SSE completion ID changed during generation")
            if chunk.get("usage") is not None:
                usage = chunk["usage"]
            for choice in chunk["choices"]:
                require(choice["index"] == 0, "Unexpected choice index")
                delta = choice["delta"].get("content")
                if delta:
                    require(isinstance(delta, str), "Expected a text delta")
                    parts.append(delta)
                if choice.get("finish_reason") is not None:
                    finish = choice["finish_reason"]
    require(done, "Chat stream ended before the [DONE] event")
    require(len(parts) >= 2 and "".join(parts).strip(), "Expected multiple generated content deltas")
    require(finish in ("stop", "length"), f"Invalid chat finish reason: {finish!r}")
    check_usage(usage)
    print(f"Streamed chat: {''.join(parts).strip()!r} ({len(parts)} deltas, {usage['completion_tokens']} generated tokens)")


def check_tool(base, model, timeout):
    name = "get_temperature"
    result = request_json(base + "/chat/completions", {
        "model": model, "messages": [{"role": "user", "content": "Use the get_temperature tool for Paris."}],
        "temperature": 0, "seed": 1, "max_tokens": 128, "chat_template_kwargs": {"enable_thinking": False},
        "tools": [{"type": "function", "function": {
            "name": name, "description": "Get the current temperature in a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        }}],
        "tool_choice": "auto",
    }, timeout)
    choice, = result["choices"]
    require(choice["finish_reason"] == "tool_calls", f"Expected tool_calls finish reason: {choice}")
    call, = choice["message"]["tool_calls"]
    require(call["id"] and call["type"] == "function" and call["function"]["name"] == name, f"Incorrect tool call: {call}")
    args = json.loads(call["function"]["arguments"])
    require(args["city"].casefold() == "paris", f"Incorrect tool arguments: {args}")
    check_usage(result.get("usage"))
    print(f"Tool call: {name}({args})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1", help="server root or OpenAI base URL")
    parser.add_argument("--alias", help="expected model ID (defaults to the single model listed)")
    parser.add_argument("--timeout", type=float, default=300, help="HTTP socket timeout in seconds")
    parser.add_argument("--chat-only", action="store_true", help="skip the raw arithmetic completion")
    parser.add_argument("--tools", action="store_true", help="also require a structured tool call")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    if not base.endswith("/v1"):
        base += "/v1"
    models = request_json(base + "/models", None, args.timeout)
    require(models.get("object") == "list", "Expected a model list")
    ids = [item["id"] for item in models["data"]]
    if args.alias:
        require(args.alias in ids, f"Model {args.alias!r} not listed: {ids}")
        model = args.alias
    else:
        require(len(ids) == 1, f"Set --alias to select a model from {ids}")
        model = ids[0]
    print(f"Model: {model}", flush=True)
    if not args.chat_only:
        check_completion(base, model, args.timeout)
    check_chat(base, model, args.timeout)
    if args.tools:
        check_tool(base, model, args.timeout)


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError, URLError) as error:
        sys.exit(f"Smoke test failed: {error}")
