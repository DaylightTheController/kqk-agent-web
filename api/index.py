"""
Hàm serverless cho Vercel: phục vụ cả giao diện (index.html) lẫn các API /api/<tên>.
Dùng lại toàn bộ logic của server.py; mô hình nạp một lần cho mỗi phiên bản hàm (warm start dùng lại).
"""
import json
import os
import sys
from urllib.parse import parse_qsl, urlparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "lib"))

import server  # noqa: E402
from agent import Agent  # noqa: E402

server.AGENT = Agent(os.path.join(ROOT, "v6h.onnx"))
server.AGENT_WEIGHTS = "v6h.onnx"
INDEX_HTML = os.path.join(ROOT, "index.html")


class handler(server.Handler):
    def _route(self):
        u = urlparse(self.path)
        q = dict(parse_qsl(u.query))
        name = q.pop("route", None)
        if name is None:
            if not u.path.startswith("/api/"):
                return None, q                      # không phải API -> trả giao diện
            name = u.path.rstrip("/").split("/")[-1]
        if name in ("", "index"):
            return None, q                          # /, /api/index -> trả giao diện
        return "/api/" + name, q
    
    def do_GET(self):
        path, q = self._route()
        if path is None:
            with open(INDEX_HTML, "rb") as f:
                return self._send(200, f.read(), "text/html; charset=utf-8")
        self._handle(path, q)

    def do_POST(self):
        path, _ = self._route()
        n = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(n) or b"{}")
        if path is None:
            return self._send(404, {"error": "not found"})
        self._handle(path, body)