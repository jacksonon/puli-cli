"""OpenAI-compatible HTTP server for Loyal Puli 1.5 30B (stdlib only)."""

from __future__ import annotations

import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

from .loader import AnswerExtractor, PuliError, PuliRuntime, STRENGTHS

MODEL_NAME = "puli"


def _normalize_messages(messages) -> list[dict]:
    if not isinstance(messages, list) or not messages:
        raise ValueError("'messages' must be a non-empty list")
    out = []
    for m in messages:
        if not isinstance(m, dict):
            raise ValueError("each message must be an object")
        role = m.get("role")
        if not role:
            raise ValueError("each message needs a 'role'")
        content = m.get("content", "")
        if isinstance(content, list):
            parts = []
            for p in content:
                if isinstance(p, str):
                    parts.append(p)
                elif isinstance(p, dict):
                    if p.get("type") == "text":
                        parts.append(str(p.get("text", "")))
                    elif p.get("type") in ("image_url", "video_url", "input_audio"):
                        raise ValueError("puli is a text-only model")
            content = "".join(parts)
        if content is None:
            content = ""
        if not isinstance(content, str):
            raise ValueError("message content must be a string or a list of text parts")
        item = {"role": str(role), "content": content}
        for key in ("reasoning_content", "tool_calls", "tool_call_id", "name"):
            if m.get(key) is not None:
                item[key] = m[key]
        out.append(item)
    return out


class PuliHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    # populated by serve()
    runtime: PuliRuntime
    infer_lock: threading.Lock
    default_strength: str = "low"
    default_max_tokens: int = 2048
    verbose: bool = False


class PuliHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "puli-cli/0.3"

    # ------------------------------------------------------------------ utils
    def log_message(self, fmt, *args):  # quieter default access log
        if getattr(self.server, "verbose", False):
            super().log_message(fmt, *args)

    def _send_json(self, status: int, obj: dict):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_error_json(self, status: int, message: str, err_type: str = "invalid_request_error"):
        self._send_json(status, {"error": {"message": message, "type": err_type, "code": status}})

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            raise ValueError("empty request body")
        if length > 32 * 1024 * 1024:
            raise ValueError("request body too large")
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"invalid JSON: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError("request body must be a JSON object")
        return data

    # ------------------------------------------------------------------- HTTP
    def do_GET(self):  # noqa: N802
        path = urlsplit(self.path).path.rstrip("/")
        if path in ("", "/health", "/v1/health"):
            self._send_json(200, {"status": "ok", "model": MODEL_NAME})
        elif path in ("/v1/models", "/models"):
            self._send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": MODEL_NAME,
                            "object": "model",
                            "created": 0,
                            "owned_by": "local",
                        }
                    ],
                },
            )
        else:
            self._send_error_json(404, f"unknown route: {path}", "not_found_error")

    def do_POST(self):  # noqa: N802
        path = urlsplit(self.path).path.rstrip("/")
        if path in ("/v1/chat/completions", "/chat/completions"):
            try:
                body = self._read_json()
            except ValueError as exc:
                self._send_error_json(400, str(exc))
                return
            try:
                self._handle_chat_completions(body)
            except ValueError as exc:
                self._send_error_json(400, str(exc))
            except PuliError as exc:
                self._send_error_json(400, str(exc))
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:  # noqa: BLE001
                if getattr(self.server, "verbose", False):
                    import traceback

                    traceback.print_exc()
                try:
                    self._send_error_json(500, f"internal error: {exc}", "server_error")
                except Exception:  # noqa: BLE001
                    pass
        else:
            self._send_error_json(404, f"unknown route: {path}", "not_found_error")

    # ------------------------------------------------------- chat completions
    def _handle_chat_completions(self, body: dict):
        runtime: PuliRuntime = self.server.runtime  # type: ignore[attr-defined]

        messages = _normalize_messages(body.get("messages"))
        kwargs = body.get("chat_template_kwargs") or {}
        strength = (
            body.get("reasoning_strength")
            or body.get("reasoning_effort")
            or kwargs.get("reasoning_strength")
            or kwargs.get("reasoning_effort")
            or body.get("strength")
            or self.server.default_strength  # type: ignore[attr-defined]
        )
        if strength not in STRENGTHS:
            raise ValueError(
                f"reasoning_strength/reasoning_effort must be one of {list(STRENGTHS)}"
            )

        temperature = body.get("temperature")
        if temperature is None:
            temperature = 0.0
        temperature = float(temperature)
        if temperature < 0:
            raise ValueError("temperature must be >= 0")

        max_tokens = body.get("max_tokens")
        if max_tokens is None:
            max_tokens = body.get("max_completion_tokens")
        if max_tokens is None:
            max_tokens = self.server.default_max_tokens  # type: ignore[attr-defined]
        max_tokens = int(max_tokens)
        if max_tokens <= 0:
            raise ValueError("max_tokens must be > 0")

        stream = bool(body.get("stream", False))
        stream_options = body.get("stream_options") or {}
        include_usage_in_stream = bool(stream_options.get("include_usage", False))
        model_name = str(body.get("model") or MODEL_NAME)

        ids = runtime.encode(messages, strength=strength)
        prompt_tokens = len(ids)
        room = runtime.max_context - prompt_tokens - runtime.guesses
        if room <= 0:
            raise PuliError(
                f"prompt fills the context window ({prompt_tokens} tokens, max {runtime.max_context})"
            )
        max_tokens = min(max_tokens, room)

        completion_id = "chatcmpl-" + uuid.uuid4().hex[:24]
        created = int(time.time())

        if not stream:
            with self.server.infer_lock:  # type: ignore[attr-defined]
                extractor = AnswerExtractor()
                out_tokens: list[int] = []
                reasoning_parts: list[str] = []
                content_parts: list[str] = []
                text = ""
                for new in runtime.stream(ids, max_tokens=max_tokens, temperature=temperature):
                    out_tokens.extend(new)
                    text = runtime.decode(out_tokens)
                    for channel, delta in extractor.feed(text):
                        (reasoning_parts if channel == "reasoning" else content_parts).append(delta)
                for channel, delta in extractor.finish(text):
                    (reasoning_parts if channel == "reasoning" else content_parts).append(delta)
            reasoning = "".join(reasoning_parts)
            content = "".join(content_parts)
            message = {"role": "assistant", "content": content}
            if reasoning:
                message["reasoning_content"] = reasoning
            finish_reason = "length" if len(out_tokens) >= max_tokens else "stop"
            self._send_json(
                200,
                {
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {"index": 0, "message": message, "finish_reason": finish_reason}
                    ],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": len(out_tokens),
                        "total_tokens": prompt_tokens + len(out_tokens),
                    },
                },
            )
            return

        # ---------------- streaming (SSE, chunked transfer) -----------------
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("Transfer-Encoding", "chunked")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True

        def write_chunk(data: bytes):
            if not data:
                return
            self.wfile.write(f"{len(data):x}\r\n".encode("ascii") + data + b"\r\n")
            self.wfile.flush()

        def send_event(obj: dict | str):
            if isinstance(obj, str):
                payload = f"data: {obj}\n\n".encode("utf-8")
            else:
                payload = f"data: {json.dumps(obj, ensure_ascii=False)}\n\n".encode("utf-8")
            write_chunk(payload)

        def chunk_payload(delta: dict, finish_reason=None) -> dict:
            return {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [
                    {"index": 0, "delta": delta, "finish_reason": finish_reason}
                ],
            }

        try:
            send_event(chunk_payload({"role": "assistant", "content": ""}))
            with self.server.infer_lock:  # type: ignore[attr-defined]
                extractor = AnswerExtractor()
                out_tokens = []
                text = ""
                finish_reason = "stop"
                for new in runtime.stream(ids, max_tokens=max_tokens, temperature=temperature):
                    out_tokens.extend(new)
                    text = runtime.decode(out_tokens)
                    for channel, delta in extractor.feed(text):
                        key = "reasoning_content" if channel == "reasoning" else "content"
                        send_event(chunk_payload({key: delta}))
                for channel, delta in extractor.finish(text):
                    key = "reasoning_content" if channel == "reasoning" else "content"
                    send_event(chunk_payload({key: delta}))
                if len(out_tokens) >= max_tokens:
                    finish_reason = "length"
            send_event(chunk_payload({}, finish_reason=finish_reason))
            if include_usage_in_stream:
                send_event(
                    {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": prompt_tokens,
                            "completion_tokens": len(out_tokens),
                            "total_tokens": prompt_tokens + len(out_tokens),
                        },
                    }
                )
            send_event("[DONE]")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            return


def serve(
    runtime: PuliRuntime,
    host: str = "127.0.0.1",
    port: int = 8000,
    strength: str = "low",
    max_tokens: int = 2048,
    verbose: bool = False,
) -> None:
    if strength not in STRENGTHS:
        raise ValueError(f"strength must be one of {list(STRENGTHS)}")
    httpd = PuliHTTPServer((host, port), PuliHandler)
    httpd.runtime = runtime
    httpd.infer_lock = threading.Lock()
    httpd.default_strength = strength
    httpd.default_max_tokens = max_tokens
    httpd.verbose = verbose
    actual_host, actual_port = httpd.server_address[:2]
    print(f"puli serving on http://{actual_host}:{actual_port}/v1  (model: {MODEL_NAME}, strength: {strength})", flush=True)
    print(f"try: curl http://{actual_host}:{actual_port}/v1/models", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nshutting down", flush=True)
    finally:
        httpd.server_close()
