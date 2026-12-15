"""A stand-in for Ollama's HTTP API, enough for model_bench.py to run against.

It answers instantly (or after `delay` seconds per chat) with fixed replies, so
the tests check the script's plumbing, never a model's ability.
"""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

THINKING = {"completion", "tools", "thinking"}


class FakeOllama:
    def __init__(self, installed=("qwen3:1.7b",), delay=0.0, tok_s=None):
        """tok_s maps a model name to the writing speed its replies report (default 40 tokens a second)."""
        self.installed = set(installed)
        self.delay = delay
        self.tok_s = tok_s or {}
        self.pulled, self.deleted, self.chats = [], [], 0
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()

    def reply(self, body: dict) -> dict:
        self.chats += 1
        threading.Event().wait(self.delay)  # not time.sleep, which the tests stub out
        speed = self.tok_s.get(body["model"], 40)
        timing = {"eval_count": 120, "eval_duration": int(120 / speed * 1e9), "prompt_eval_count": 2000,
                  "prompt_eval_duration": int(1e9), "load_duration": int(2e9), "done": True, "done_reason": "stop"}
        fmt = body.get("format") or {}
        props = fmt.get("properties", {}) if isinstance(fmt, dict) else {}
        if "decision" in props:
            content = json.dumps({"decision": "approve", "reason_code": "ok", "explanation": "fine"})
        elif "category" in props:
            content = json.dumps({"category": "other"})
        elif body.get("tools"):
            if not any(m.get("role") == "tool" for m in body["messages"]):
                return {"message": {"role": "assistant", "content": "",
                                    "tool_calls": [{"function": {"name": "list_tables", "arguments": {}}}]}, **timing}
            content = "Teton Freight"
        else:
            content = "ok"
        return {"message": {"role": "assistant", "content": content}, **timing}

    def _handler(self):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def body(self):
                length = int(self.headers.get("Content-Length") or 0)
                return json.loads(self.rfile.read(length) or b"{}")

            def send(self, value, status=200):
                data = json.dumps(value).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def stream(self, parts):
                self.send_response(200)
                self.send_header("Content-Type", "application/x-ndjson")
                self.end_headers()
                for part in parts:
                    self.wfile.write(json.dumps(part).encode() + b"\n")
                    self.wfile.flush()

            def do_GET(self):
                if self.path == "/api/version":
                    return self.send({"version": "0.0.0-fake"})
                if self.path == "/api/ps":
                    return self.send({"models": [{"name": m, "model": m, "size": 3_000_000_000, "size_vram": 0}
                                                 for m in sorted(fake.installed)]})
                self.send({"error": "not found"}, 404)

            def do_DELETE(self):
                model = self.body().get("model")
                if model not in fake.installed:
                    return self.send({"error": f"model '{model}' not found"}, 404)
                fake.installed.discard(model)
                fake.deleted.append(model)
                self.send({})

            def do_POST(self):
                body = self.body()
                if self.path == "/api/show":
                    if body["model"] not in fake.installed:
                        return self.send({"error": f"model '{body['model']}' not found"}, 404)
                    return self.send({"capabilities": sorted(THINKING),
                                      "details": {"parameter_size": "2.0B", "quantization_level": "Q4_K_M"}})
                if self.path == "/api/pull":
                    fake.pulled.append(body["model"])
                    fake.installed.add(body["model"])
                    return self.stream([{"status": "pulling", "total": 100, "completed": n} for n in (0, 50, 100)]
                                       + [{"status": "success"}])
                if self.path == "/api/generate":
                    return self.send({"done": True})
                if self.path == "/api/chat":
                    reply = fake.reply(body)
                    if body.get("stream"):
                        return self.stream([{"message": {"role": "assistant", "content": "Hello"}, "done": False},
                                            reply])
                    return self.send(reply)
                self.send({"error": "not found"}, 404)

        return Handler
