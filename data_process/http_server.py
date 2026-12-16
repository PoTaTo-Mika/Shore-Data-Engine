"""Threaded HTTP server shared by the stage backends."""

import logging
import traceback
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

logger = logging.getLogger(__name__)

HEALTH_PATH = "/health"

Route = Callable[[dict[str, str], bytes], tuple[bytes, str]]


def serve(host: str, port: int, routes: dict[str, Route]) -> None:
    """Serve POST `routes` (query, body -> payload, content type) plus a health check.

    A failing route replies 500 with its traceback so the engine can report why.
    """

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def reply(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            status = 200 if self.path == HEALTH_PATH else 404
            self.reply(status, b"", "text/plain")

        def do_POST(self) -> None:
            body = self.rfile.read(int(self.headers["Content-Length"]))
            url = urlsplit(self.path)
            route = routes.get(url.path)
            if route is None:
                self.reply(404, b"", "text/plain")
                return
            query = {
                key: values[0]
                for key, values in parse_qs(url.query, keep_blank_values=True).items()
            }
            try:
                payload, content_type = route(query, body)
            except Exception:
                logger.exception("Request failed: %s", self.path)
                self.reply(500, traceback.format_exc().encode(), "text/plain")
                return
            self.reply(200, payload, content_type)

        def log_message(self, format: str, *args: object) -> None:
            pass  # Per-request access logs would flood the stage log.

    class Server(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    logger.info("Serving %s on %s:%d", ", ".join(routes), host, port)
    Server((host, port), Handler).serve_forever()
