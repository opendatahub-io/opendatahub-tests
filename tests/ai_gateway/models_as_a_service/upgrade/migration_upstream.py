"""Credential-checking OpenAI upstream for migration tests; runs on stdlib Python."""

# flake8: noqa: FCN001
# The stdlib HTTP handler and socket APIs use positional arguments.

import hmac
import json
import os
import ssl
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any


class MigrationUpstreamHandler(BaseHTTPRequestHandler):
    """Return a provider receipt only for the expected model and credential."""

    timeout = 30

    def log_message(self, format: str, *args: Any) -> None:
        """Keep request paths and credentials out of container logs."""

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_stream(self, nonce: str, model: str) -> None:
        """Keep a bounded SSE stream open so tests can disrupt the provider path."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            # Cover two sequential 240s rollout waits plus stream observation.
            for sequence in range(1200):
                receipt = json.dumps({"provider": os.environ["PROVIDER_ID"], "nonce": nonce, "sequence": sequence})
                chunk = {
                    "id": "chatcmpl-migration-stream",
                    "object": "chat.completion.chunk",
                    "created": 0,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": receipt}, "finish_reason": None}],
                }
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
                time.sleep(0.5)
            self.wfile.write(b"data: [DONE]\n\n")
        except (BrokenPipeError, ConnectionResetError):
            return

    def do_GET(self) -> None:
        """Expose a readiness endpoint without requiring a credential."""
        self._send_json(status=200 if self.path == "/healthz" else 404, payload={})

    def do_POST(self) -> None:
        """Validate the provider hop and echo a non-sensitive request receipt."""
        if self.path != "/v1/chat/completions":
            self._send_json(status=404, payload={"error": "unexpected provider path"})
            return
        expected_key = Path(os.environ["PROVIDER_KEY_FILE"]).read_text()
        if not hmac.compare_digest(self.headers.get("Authorization", ""), f"Bearer {expected_key}"):
            self._send_json(status=401, payload={"error": "incorrect provider credential"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 65536:
                raise ValueError("invalid request size")
            payload = json.loads(self.rfile.read(length))
            if not isinstance(payload, dict) or payload.get("model") != os.environ["TARGET_MODEL"]:
                raise ValueError("incorrect target model")
            nonce = payload["messages"][0]["content"]
            if not isinstance(nonce, str):
                raise TypeError("invalid nonce")
        except (ValueError, KeyError, IndexError, TypeError):
            self._send_json(status=400, payload={"error": "invalid model or request"})
            return
        if payload.get("stream"):
            self._send_stream(nonce=nonce, model=payload["model"])
            return
        receipt = json.dumps({"provider": os.environ["PROVIDER_ID"], "nonce": nonce})
        self._send_json(
            status=200,
            payload={
                "id": "chatcmpl-migration-receipt",
                "object": "chat.completion",
                "created": 0,
                "model": payload["model"],
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": receipt}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )


if __name__ == "__main__":
    server = ThreadingHTTPServer(("0.0.0.0", 8443), MigrationUpstreamHandler)
    tls = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    tls.load_cert_chain(certfile="/etc/tls/tls.crt", keyfile="/etc/tls/tls.key")
    # Handshake in the worker, where the handler's socket timeout applies.
    server.socket = tls.wrap_socket(server.socket, server_side=True, do_handshake_on_connect=False)
    server.serve_forever()
