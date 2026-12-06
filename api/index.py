"""
Hàm serverless cho Vercel: mọi yêu cầu /api/<tên> được chuyển về đây (xem vercel.json).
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

server.AGENT = Agent(os.path.join(ROOT, "v6.onnx"))
server.AGENT_WEIGHTS = "v6.onnx"


class handler(server.Handler):
    def _route(self):
        u = urlparse(self.path)
        q = dict(parse_qsl(u.query))
        name = q.pop("route", None) or u.path.rstrip("/").split("/")[-1]
        return "/api/" + name, q

    def do_GET(self):
        path, q = self._route()
        self._handle(path, q)

    def do_POST(self):
        path, _ = self._route()
        n = int(self.headers.get("Content-Length") or 0)
        self._handle(path, json.loads(self.rfile.read(n) or b"{}"))
