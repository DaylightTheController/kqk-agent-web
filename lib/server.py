"""
server.py — Giao diện web để đấu thực tế với agent cờ tàn, xem đánh giá và so sánh với tablebase Syzygy.

Chạy:
    pip install chess numpy onnxruntime          # (hoặc torch nếu dùng file .pt)
    python server.py --weights v6.onnx           # mở http://localhost:8000

Chỉ dùng thư viện chuẩn của Python cho web server (không cần Flask). Tablebase lấy từ API công khai của Lichess
(tablebase.lichess.ovh — cần Internet; không có mạng thì giao diện vẫn chạy, chỉ thiếu mũi tên tablebase).
"""
import argparse
import json
import os
import random
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import chess

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from agent import Agent, config_of, describe_score, log  # noqa: E402

AGENT = None
LOCK = threading.Lock()
TB_CACHE = {}
TB_URL = "https://tablebase.lichess.ovh/standard?fen="

# Thứ tự tốt → xấu của kết quả cho BÊN VỪA ĐI, suy từ "category" của thế sau nước đi (góc nhìn đối thủ)
RESULT_AFTER = {"loss": 4, "maybe-loss": 4, "blessed-loss": 3, "draw": 2, "cursed-win": 1, "maybe-win": 0, "win": 0}
RESULT_NAME = {4: "thắng", 3: "thắng nhưng quá luật 50 nước (hòa)", 2: "hòa", 1: "thua nhưng được luật 50 nước cứu (hòa)", 0: "thua"}


def mate_moves(dtm_plies):
    """DTM của tablebase (nửa nước) -> số nước (của bên thắng) tới chiếu hết."""
    return (abs(dtm_plies) + 1) // 2 if dtm_plies is not None else None


def position_text(cat, dtm, turn):
    side = "Trắng" if turn == chess.WHITE else "Đen"
    other = "Đen" if turn == chess.WHITE else "Trắng"
    mm = mate_moves(dtm)
    tail = f" — chiếu hết sau {mm} nước" if mm else ""
    if cat in ("win", "maybe-win"):
        return f"{side} thắng{tail}"
    if cat in ("loss", "maybe-loss"):
        return f"{other} thắng{tail}"
    if cat == "cursed-win":
        return f"{side} thắng về lý thuyết nhưng không kịp trước luật 50 nước → hòa"
    if cat == "blessed-loss":
        return f"{other} thắng về lý thuyết nhưng không kịp trước luật 50 nước → hòa"
    if cat == "draw":
        return "Hòa"
    return "Không rõ"


# ------------------------------------------------------------------ tiện ích
def build_board(start_fen, moves):
    b = chess.Board(start_fen)
    for u in moves or []:
        b.push_uci(u)
    return b


def game_status(b):
    if b.is_checkmate():
        return True, "Chiếu hết", ("0-1" if b.turn == chess.WHITE else "1-0")
    if b.is_stalemate():
        return True, "Hòa — hết nước đi (stalemate)", "1/2-1/2"
    if b.is_insufficient_material():
        return True, "Hòa — không đủ quân chiếu hết", "1/2-1/2"
    if b.halfmove_clock >= 100:
        return True, "Hòa — luật 50 nước", "1/2-1/2"
    if b.is_repetition(3):
        return True, "Hòa — lặp lại thế cờ 3 lần", "1/2-1/2"
    return False, "", None


def tb_probe(fen):
    if fen in TB_CACHE:
        return TB_CACHE[fen]
    if len(TB_CACHE) > 50_000:
        TB_CACHE.clear()
    try:
        with urllib.request.urlopen(TB_URL + urllib.parse.quote(fen), timeout=8) as r:
            data = json.loads(r.read())
    except Exception as e:                              # không có mạng / bị giới hạn tần suất
        return {"error": str(e)}
    TB_CACHE[fen] = data
    return data


def random_position(config, turn):
    pieces = {"KQKR": ([chess.QUEEN], [chess.ROOK]), "KQKQ": ([chess.QUEEN], [chess.QUEEN]),
              "KQK": ([chess.QUEEN], []), "KRK": ([chess.ROOK], [])}[config]
    rng = random.Random()
    while True:
        sq = rng.sample(range(64), 2 + len(pieces[0]) + len(pieces[1]))
        b = chess.Board(None)
        b.set_piece_at(sq[0], chess.Piece(chess.KING, chess.WHITE))
        b.set_piece_at(sq[1], chess.Piece(chess.KING, chess.BLACK))
        for pt, s in zip(pieces[0], sq[2:]):
            b.set_piece_at(s, chess.Piece(pt, chess.WHITE))
        for pt, s in zip(pieces[1], sq[2 + len(pieces[0]):]):
            b.set_piece_at(s, chess.Piece(pt, chess.BLACK))
        b.turn = chess.WHITE if turn == "w" else chess.BLACK
        if b.is_valid() and not b.is_game_over():
            return b.fen()


# ------------------------------------------------------------------ API
def api_state(q):
    b = build_board(q["start_fen"], q.get("moves"))
    over, reason, result = game_status(b)
    return {"fen": b.fen(), "turn": "w" if b.turn == chess.WHITE else "b", "check": b.is_check(),
            "legal": [] if over else [m.uci() for m in b.legal_moves],
            "over": over, "reason": reason, "result": result, "halfmove": b.halfmove_clock,
            "config": config_of(b), "san": _san_list(q["start_fen"], q.get("moves")),
            "pieces": {chess.square_name(s): p.symbol() for s, p in b.piece_map().items()}}


def _san_list(start_fen, moves):
    b, out = chess.Board(start_fen), []
    for u in moves or []:
        m = chess.Move.from_uci(u)
        out.append(b.san(m))
        b.push(m)
    return out


def api_agent_move(q):
    with LOCK:
        uci = AGENT.get_move(q["start_fen"], moves=q.get("moves") or [])
        info = dict(AGENT.last_info)
    b = build_board(q["start_fen"], q.get("moves"))
    return {"uci": uci, "san": b.san(chess.Move.from_uci(uci)), "ms": info.get("ms"), "depth": info.get("depth"),
            "stop": info.get("stop"), "mode": info.get("mode"), **describe_score(info.get("score"), b.turn, AGENT.gamma)}


def api_analyze(q):
    with LOCK:
        return AGENT.analyze(q["start_fen"], q.get("moves"), q.get("max_time"))


def api_tablebase(q):
    b = build_board(q["start_fen"], q.get("moves"))
    if len(b.piece_map()) > 7:
        return {"error": "Tablebase chỉ có tới 7 quân"}
    tb = tb_probe(b.fen())
    if "error" in tb:
        return tb
    moves = tb.get("moves") or []
    best = moves[0] if moves else None
    note = ""
    if best is not None:
        cat_after = best.get("category")
        if cat_after in ("loss", "maybe-loss") and best.get("dtm") is not None:
            note = f"chiếu hết sau {mate_moves(best['dtm']) + 1 if best['dtm'] else 1} nước"
        elif cat_after in ("win", "maybe-win") and best.get("dtm") is not None:
            note = f"cầm cự được {mate_moves(best['dtm'])} nước"
        elif cat_after == "draw":
            note = "giữ hòa"
    return {"category": tb.get("category"), "text": position_text(tb.get("category"), tb.get("dtm"), b.turn),
            "mate": mate_moves(tb.get("dtm")),
            "best": best["uci"] if best else None, "best_san": best.get("san") if best else None, "best_note": note}


def api_judge(q):
    """Chấm một nước bằng tablebase: Tốt nhất / Giữ kết quả / Sai lầm (làm kết quả xấu đi)."""
    b = build_board(q["start_fen"], q.get("moves"))
    tb = tb_probe(b.fen())
    if "error" in tb or not tb.get("moves"):
        return {"label": "?", "detail": tb.get("error", "không có dữ liệu tablebase")}
    rows = [(m["uci"], RESULT_AFTER.get(m.get("category"), -1), m.get("dtz"), m.get("dtm")) for m in tb["moves"]]
    best_res = max(r[1] for r in rows)
    mine = next((r for r in rows if r[0] == q["uci"]), None)
    if mine is None:
        return {"label": "?", "detail": "nước không có trong tablebase"}
    same = [r for r in rows if r[1] == best_res]

    def dist(r):          # độ dài tới khi đổi đồng hồ (DTZ), dùng DTM nếu có
        v = r[3] if r[3] is not None else r[2]
        return abs(v) if v is not None else None

    if mine[1] < best_res:
        label, detail = "sai", f"Làm kết quả xấu đi: {RESULT_NAME[best_res]} → {RESULT_NAME[mine[1]]}"
    else:
        ds = [dist(r) for r in same if dist(r) is not None]
        dm = dist(mine)
        if best_res in (4, 3):                      # đang thắng: càng nhanh càng tốt
            optimal = dm is None or not ds or dm <= min(ds)
        elif best_res in (0, 1):                    # đang thua: kéo dài càng lâu càng tốt
            optimal = dm is None or not ds or dm >= max(ds)
        else:
            optimal = True                          # hòa: nước giữ hòa nào cũng tối ưu
        label = "tốt nhất" if optimal else "giữ kết quả"
        detail = RESULT_NAME[best_res]
        if ds and dm is not None and best_res in (4, 0):
            opt = min(ds) if best_res == 4 else max(ds)
            detail += f" | nước này: chiếu hết sau {mate_moves(dm)} nước, tối ưu {mate_moves(opt)} nước"
    return {"label": label, "detail": detail, "tb_best": same[0][0] if same else None}


def api_random(q):
    return {"fen": random_position(q.get("config", "KQKR"), q.get("turn", "w"))}


def api_info(q):
    return {"weights": os.path.basename(AGENT_WEIGHTS), "time_by_config": AGENT.time_by_config}


ROUTES = {"/api/state": api_state, "/api/agent_move": api_agent_move, "/api/analyze": api_analyze,
          "/api/tablebase": api_tablebase, "/api/judge": api_judge, "/api/random": api_random, "/api/info": api_info}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = urllib.parse.urlparse(self.path).path
        if path in ("/", "/index.html"):
            with open(os.path.join(HERE, "index.html"), "rb") as f:
                return self._send(200, f.read(), "text/html; charset=utf-8")
        if path in ROUTES:
            q = dict(urllib.parse.parse_qsl(urllib.parse.urlparse(self.path).query))
            return self._handle(path, q)
        self._send(404, {"error": "not found"})

    def do_POST(self):
        path = urllib.parse.urlparse(self.path).path
        n = int(self.headers.get("Content-Length") or 0)
        q = json.loads(self.rfile.read(n) or b"{}")
        self._handle(path, q)

    def _handle(self, path, q):
        if path not in ROUTES:
            return self._send(404, {"error": "not found"})
        try:
            self._send(200, ROUTES[path](q))
        except Exception as e:
            log("lỗi API", path, repr(e))
            self._send(400, {"error": str(e)})


def main():
    global AGENT, AGENT_WEIGHTS
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=None, help="v6.onnx (khuyên dùng) hoặc v6_best.pt")
    ap.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"), help="0.0.0.0 khi chạy trên máy chủ")
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8000)))
    a = ap.parse_args()
    AGENT = Agent(a.weights)
    AGENT_WEIGHTS = a.weights or "(tự tìm)"
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"Mở trình duyệt: http://{'localhost' if a.host in ('127.0.0.1', '0.0.0.0') else a.host}:{a.port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
