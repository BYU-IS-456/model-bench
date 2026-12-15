"""Starts the collector in-process, on a free port with a throwaway database."""

import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import collector  # noqa: E402

ADMIN_TOKEN = "test-password"


class Collector:
    def __init__(self, directory: Path, max_per_hour=120):
        collector.DB_PATH = str(directory / "reports.db")
        collector.ADMIN_TOKEN = ADMIN_TOKEN
        collector.LIMIT = collector.RateLimit(max_per_hour)
        collector.init_db()
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), collector.Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()

    def reports(self):
        return collector.load_reports()
