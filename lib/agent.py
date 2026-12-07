"""
agent.py — Agent cờ tàn KQKR / KQKQ của nhóm (chạy độc lập, không cần Colab).

Cần: python-chess, numpy + MỘT trong hai:
  - onnxruntime  (khuyên dùng khi triển khai) với file mô hình .onnx  (xuất bằng export_model.py)
  - torch        với file .pt gốc từ notebook
Trọng số: v6h2.onnx (bản nộp) / v6h.onnx / v6.onnx ... đặt cạnh file này hoặc chỉ đường dẫn.

Cách dùng
---------
1) Trong Python:
       from agent import Agent
       ag = Agent("v6_best.pt")                 # thời gian theo tàn cuộc: KQKQ 0,15 s, KQKR 0,3 s
       ag.get_move(fen)                     # chỉ có FEN: agent tự theo dõi lịch sử ván
       ag.get_move(start_fen, moves=[...])  # có FEN xuất phát + danh sách nước UCI đã đi
       ag.new_game()                        # gọi khi bắt đầu ván mới (không bắt buộc)

2) Engine UCI (cho GUI / hệ thống đấu dùng giao thức UCI):
       python agent.py uci --weights v6_best.pt

3) Một nước từ dòng lệnh:
       python agent.py move "8/8/8/4k3/8/2r5/8/3QK3 w - - 0 1" --weights v6_best.pt

4) Tự kiểm tra (luật, tốc độ, lặp thế, thế ngoài phạm vi; đấu Stockfish nếu có):
       python agent.py selftest --weights v6_best.pt [--stockfish /usr/games/stockfish]

Thiết kế
--------
- Đánh giá thế cờ: mạng giá trị V(s) tự học bằng Bellman (không có hàm đánh giá viết tay).
- Chọn nước: alpha-beta + bảng nhớ, điểm ở lá do mạng chấm; TỰ DỪNG SỚM khi nước tốt nhất đã ổn định.
- Gần luật 50 nước (đồng hồ >= hm_boost) mà đang thắng: nghĩ lâu hơn (x boost), không dừng sớm.
- Lặp thế: agent tự ghép các FEN nhận được thành một ván liên tục (tìm nước đối thủ vừa đi),
  nên dù hệ thống chỉ gửi FEN, engine vẫn biết thế nào đã xuất hiện -> tránh/tận dụng luật hòa lặp thế.
- Thế ngoài phạm vi (không phải KQKR/KQKQ/KQK/KRK): KHÔNG tin mạng; dùng alpha-beta dự phòng
  (đánh giá vật chất) và ghi cảnh báo ra stderr. Luôn trả về một nước hợp lệ, không crash.
"""
import argparse
import os
import random
import sys
import time

import chess
import chess.engine
import numpy as np

try:                                   # torch chỉ cần khi dùng file .pt (hoặc khi xuất ONNX)
    import torch
    import torch.nn as nn
except ImportError:
    torch = nn = None


def log(*a):
    print("[agent]", *a, file=sys.stderr, flush=True)


# ============================ Mã hóa 16 kênh (giống kqk_v3) ============================
N_PLANES = 16


def _bb(bitboard):
    return np.unpackbits(np.array([bitboard], dtype=">u8").view(np.uint8))[::-1]


def encode17(board):
    """Mạng v8: 16 kênh thế cờ + kênh đồng hồ 50 nước (h = số nửa nước kể từ lần ăn quân, tối đa 99)."""
    x = board_to_tensor(board)
    return np.concatenate([x, np.full((1, 8, 8), min(board.halfmove_clock, 99), dtype=np.uint8)], axis=0)


def board_to_tensor(board):
    """uint8 (16, 8, 8), góc nhìn bên đang đi (Đen đi thì lật bàn)."""
    b = board if board.turn == chess.WHITE else board.mirror()
    x = np.zeros((N_PLANES, 64), dtype=np.uint8)
    us_att, them_att = 0, 0
    for sq, p in b.piece_map().items():
        x[(p.piece_type - 1) + (0 if p.color == chess.WHITE else 6), sq] = 1
        att = int(b.attacks_mask(sq))
        if p.color == chess.WHITE:
            us_att |= att
        else:
            them_att |= att
    x[12] = _bb(us_att)
    x[13] = _bb(them_att)
    ours = int(b.occupied_co[chess.WHITE]) & ~int(b.kings)
    x[14] = _bb(ours & them_att & ~us_att)
    if b.is_check():
        x[15, :] = 1
    return x.reshape(N_PLANES, 8, 8)


# ============================ Phạm vi đã train ============================
_LETTER = {chess.QUEEN: "Q", chess.ROOK: "R", chess.BISHOP: "B", chess.KNIGHT: "N", chess.PAWN: "P"}
_CONFIG_OF = {("Q", "R"): "KQKR", ("R", "Q"): "KQKR", ("Q", "Q"): "KQKQ",
              ("Q", ""): "KQK", ("", "Q"): "KQK", ("R", ""): "KRK", ("", "R"): "KRK"}


def config_of(board):
    """KQKR / KQKQ / KQK / KRK (không phân biệt màu); ngoài phạm vi -> None."""
    w = "".join(sorted(_LETTER[p.piece_type] for p in board.piece_map().values()
                       if p.color == chess.WHITE and p.piece_type != chess.KING))
    b = "".join(sorted(_LETTER[p.piece_type] for p in board.piece_map().values()
                       if p.color == chess.BLACK and p.piece_type != chess.KING))
    return _CONFIG_OF.get((w, b))


def position_key(board):
    return " ".join(board.fen().split()[:4])


# ============================ Mạng giá trị ============================
class _NoTorch:
    Module = object


class ValueNet((nn or _NoTorch).Module):
    def __init__(self, ch=96, in_ch=N_PLANES):
        super().__init__()
        self.in_ch = in_ch
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, ch, 3, padding=1), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(ch * 64, 256), nn.ReLU(), nn.Linear(256, 1))

    def forward(self, x):
        if self.in_ch == 17:                       # kênh đồng hồ: chia 100 như lúc train
            x = torch.cat([x[:, :16], x[:, 16:17] / 100.0], dim=1)
        return torch.tanh(self.head(self.conv(x))).squeeze(-1)


class OnnxNet:
    """Mô hình .onnx chạy bằng onnxruntime — không cần torch. Đầu vào [B, in_ch, 8, 8] float32 -> V [B]."""
    def __init__(self, path, threads=None):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads or max(1, min(2, os.cpu_count() or 1))
        so.inter_op_num_threads = 1
        so.add_session_config_entry("session.set_denormal_as_zero", "1")   # tránh số denormal làm chậm CPU
        self.sess = ort.InferenceSession(path, sess_options=so, providers=["CPUExecutionProvider"])
        inp = self.sess.get_inputs()[0]
        self.input_name, self.in_ch = inp.name, int(inp.shape[1])
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.gamma = float(meta.get("gamma", 0.95))
        log(f"nạp {os.path.basename(path)} (ONNX) | {self.in_ch} kênh vào | metadata {meta}")

    def predict(self, x):
        return self.sess.run(None, {self.input_name: x.astype(np.float32)})[0].reshape(-1)


def load_net(path, device="cpu"):
    if torch is None:
        raise ImportError("Cần torch để nạp file .pt — hoặc dùng file .onnx với onnxruntime")
    try:
        ck = torch.load(path, map_location=device, weights_only=True)
    except Exception:
        ck = torch.load(path, map_location=device, weights_only=False)   # file của nhóm (tin cậy)
    state = ck["net"] if isinstance(ck, dict) and "net" in ck else ck
    # Trọng số cực nhỏ (denormal, < 1e-30) do weight decay: vô nghĩa về giá trị nhưng làm CPU chậm 10–100 lần -> đặt về 0
    n_tiny = 0
    for k, v in state.items():
        if v.is_floating_point():
            m = (v.abs() < 1e-30) & (v != 0)
            n_tiny += int(m.sum())
            state[k] = v.masked_fill(m, 0.0)
    torch.set_flush_denormal(True)
    if n_tiny:
        log(f"đã đặt {n_tiny} trọng số denormal về 0 (tăng tốc CPU)")
    ch, in_ch = state["conv.0.weight"].shape[0], state["conv.0.weight"].shape[1]
    net = ValueNet(ch, in_ch).to(device)
    net.load_state_dict(state)
    net.eval()
    info = {k: ck.get(k) for k in ("it", "score")} if isinstance(ck, dict) else {}
    log(f"nạp {os.path.basename(path)} | {in_ch} kênh vào ({'có' if in_ch == 17 else 'không'} đồng hồ 50 nước) | {info}")
    return net


# ============================ Engine: alpha-beta + mạng (giống notebook v5/v6) ============================
MATE_V = 2.0
MATE_BOUND = 1.5
INF = float("inf")
EXACT, LOWER, UPPER = 0, 1, 2


class SearchTimeout(Exception):
    pass


def terminal_value(b, ply):
    if b.halfmove_clock >= 100 or b.is_insufficient_material() or b.is_repetition(2):
        return 0.0
    if not any(True for _ in b.legal_moves):
        return -(MATE_V - 0.001 * ply) if b.is_check() else 0.0
    return None


def mate_in_plies(score):
    if score is None or abs(score) <= MATE_BOUND:
        return None
    n = round((MATE_V - abs(score)) / 0.001)
    return n if score > 0 else -n


def _to_tt(v, ply):
    if v > MATE_BOUND:
        return v + 0.001 * ply
    if v < -MATE_BOUND:
        return v - 0.001 * ply
    return v


def _from_tt(v, ply):
    if v > MATE_BOUND:
        return v - 0.001 * ply
    if v < -MATE_BOUND:
        return v + 0.001 * ply
    return v


class AdaptiveEngine:
    def __init__(self, predict, encode=board_to_tensor, max_cache=2_000_000, check_ext_ply=16,
                 leaf_check_ext=False, leaf_ext_ply=8):
        self.predict, self.encode = predict, encode
        self.cache, self.tt = {}, {}
        self.max_cache = max_cache
        self.check_ext_ply = check_ext_ply
        # (Thử nghiệm, mặc định TẮT) Ở tầng lá, nước CHIẾU được đi thêm 1 bước thay vì để mạng đoán.
        # Đo với Stockfish độ sâu 10 trên CPU chậm: không giúp — tốn thời gian làm tìm kiếm nông đi 1 tầng.
        self.leaf_check_ext, self.leaf_ext_ply = leaf_check_ext, leaf_ext_ply
        self.deadline = None
        self.nodes = 0

    def reset(self):
        self.cache.clear()
        self.tt.clear()

    def _tick(self):
        self.nodes += 1
        if self.deadline is not None and (self.nodes & 3) == 0 and time.time() > self.deadline:
            raise SearchTimeout

    def child_scores(self, b, moves, ply):
        out = [None] * len(moves)
        xs, keys, idx = [], [], []
        for i, m in enumerate(moves):
            b.push(m)
            t = terminal_value(b, ply + 1)
            if t is not None:
                out[i] = -t
            else:
                k = (b._transposition_key(), b.halfmove_clock)
                v = self.cache.get(k)
                if v is None:
                    xs.append(self.encode(b)); keys.append(k); idx.append(i)
                else:
                    out[i] = -v
            b.pop()
        if xs:
            if len(self.cache) > self.max_cache:
                self.cache.clear()
            vals = self.predict(xs)
            for j, i in enumerate(idx):
                v = float(vals[j])
                self.cache[keys[j]] = v
                out[i] = -v
        return out

    def _negamax(self, b, depth, alpha, beta, ply):
        self._tick()
        t = terminal_value(b, ply)
        if t is not None:
            return t
        if b.is_check() and ply < self.check_ext_ply:
            depth += 1
        key = (b._transposition_key(), b.halfmove_clock)
        entry = self.tt.get(key)
        tt_move = None
        if entry is not None:
            e_depth, e_val, e_flag, tt_move = entry
            if e_depth >= depth:
                v = _from_tt(e_val, ply)
                if e_flag == EXACT:
                    return v
                if e_flag == LOWER and v >= beta:
                    return v
                if e_flag == UPPER and v <= alpha:
                    return v
        moves = list(b.legal_moves)
        scores = self.child_scores(b, moves, ply)
        if depth <= 1:
            if self.leaf_check_ext and ply < self.leaf_ext_ply:
                for j, m in enumerate(moves):
                    if b.gives_check(m):
                        b.push(m)
                        scores[j] = -self._negamax(b, 0, -INF, INF, ply + 1)
                        b.pop()
            i = max(range(len(moves)), key=lambda j: scores[j])
            self.tt[key] = (1, _to_tt(scores[i], ply), EXACT, moves[i])
            return scores[i]
        order = sorted(range(len(moves)), key=lambda j: (moves[j] != tt_move, -scores[j]))
        alpha0, best, best_move = alpha, -INF, None
        for j in order:
            m = moves[j]
            b.push(m)
            v = -self._negamax(b, depth - 1, -beta, -alpha, ply + 1)
            b.pop()
            if v > best:
                best, best_move = v, m
            if v > alpha:
                alpha = v
            if alpha >= beta:
                break
        flag = UPPER if best <= alpha0 else (LOWER if best >= beta else EXACT)
        self.tt[key] = (depth, _to_tt(best, ply), flag, best_move)
        return best

    def search(self, board, max_time=0.3, min_depth=3, stable_iters=2, margin=0.03,
               hm_boost=40, boost=5.0, max_depth=32):
        """Trả về (nước, info). `board` phải mang lịch sử ván (move_stack) để tính lặp thế."""
        moves = list(board.legal_moves)
        if not moves:
            return None, {"depth": 0, "score": None, "stop": "hết nước"}
        t0 = time.time()
        self.deadline = t0 + max_time
        self.nodes = 0
        early_ok = board.halfmove_clock < 30
        b = board.copy()
        scores = self.child_scores(b, moves, 0)
        order = sorted(range(len(moves)), key=lambda j: -scores[j])
        moves = [moves[j] for j in order]
        best_move = moves[0]
        info = {"depth": 1, "score": scores[order[0]], "stop": "độ sâu 1"}
        if len(moves) == 1:
            info["stop"] = "chỉ 1 nước"
            return best_move, info
        if info["score"] > MATE_BOUND and mate_in_plies(info["score"]) <= 1:
            info["stop"] = "chiếu hết ngay"
            return best_move, info
        # Đang thắng mà đồng hồ 50 nước đã cao: nghĩ lâu hơn, không dừng sớm (tránh hòa vì luật 50 nước)
        boosted = hm_boost is not None and board.halfmove_clock >= hm_boost and info["score"] > 0.02
        if boosted:
            max_time *= boost
            self.deadline = t0 + max_time
            early_ok = False
        stable = 0
        for depth in range(2, max_depth + 1):
            if info["score"] is not None and info["score"] > MATE_BOUND \
                    and mate_in_plies(info["score"]) <= depth - 1:
                info["stop"] = "chiếu hết chắc chắn"
                break
            b = board.copy()
            try:
                alpha, sc = -INF, {}
                for m in moves:
                    b.push(m)
                    v = -self._negamax(b, depth - 1, -INF, -alpha, 1)
                    b.pop()
                    sc[m] = v
                    alpha = max(alpha, v)
            except SearchTimeout:
                info["stop"] = "hết giờ"
                break
            moves.sort(key=lambda m: sc[m], reverse=True)
            stable = stable + 1 if moves[0] == best_move else 0
            best_move = moves[0]
            gap = sc[moves[0]] - sc[moves[1]]
            elapsed = time.time() - t0
            info = {"depth": depth, "score": sc[best_move], "gap": round(gap, 4),
                    "nodes": self.nodes, "stop": "max_depth", "boost": boosted}
            if early_ok and depth >= min_depth and stable >= stable_iters and gap >= margin:
                info["stop"] = "ổn định"
                break
            if elapsed > 0.4 * max_time:
                info["stop"] = "không kịp độ sâu kế"
                break
        return best_move, info


# ============================ Dự phòng cho thế ngoài phạm vi ============================
# Alpha-beta với đánh giá vật chất + ép Vua (lấy từ kqk_v3). CHỈ dùng khi thế cờ không thuộc
# các tàn cuộc đã train — để agent không bao giờ crash hay đi nước vô nghĩa.
AB_VAL = {chess.QUEEN: 9.0, chess.ROOK: 5.0, chess.BISHOP: 3.3,
          chess.KNIGHT: 3.2, chess.PAWN: 1.0, chess.KING: 0.0}
AB_MATE = 100000.0


def _cd(sq):
    r, f = divmod(sq, 8)
    return max(abs(r - 3.5), abs(f - 3.5))


def _cheb(a, b):
    ra, fa = divmod(a, 8)
    rb, fb = divmod(b, 8)
    return max(abs(ra - rb), abs(fa - fb))


def _material(board, color):
    return sum(len(board.pieces(pt, color)) * v for pt, v in AB_VAL.items())


def ab_evaluate(board):
    diff = _material(board, chess.WHITE) - _material(board, chess.BLACK)
    score = diff
    if abs(diff) >= 2.5:
        strong = chess.WHITE if diff > 0 else chess.BLACK
        wk, sk = board.king(not strong), board.king(strong)
        bonus = 0.3 * _cd(wk) + 0.15 * (7 - _cheb(sk, wk))
        score += bonus if strong == chess.WHITE else -bonus
    return score if board.turn == chess.WHITE else -score


def _ab_draw(board):
    return (board.is_stalemate() or board.is_insufficient_material()
            or board.halfmove_clock >= 100 or board.is_repetition(2))


def _order(board, moves):
    def key(m):
        cap = board.piece_at(m.to_square)
        return (1 if board.gives_check(m) else 0, AB_VAL[cap.piece_type] if cap else 0.0,
                1 if m.promotion else 0)
    return sorted(moves, key=key, reverse=True)


class _Deadline(Exception):
    pass


def _quiesce(board, alpha, beta, ply, qd, dl):
    if time.time() > dl:
        raise _Deadline
    if board.is_checkmate():
        return -AB_MATE + ply
    if _ab_draw(board):
        return 0.0
    stand = ab_evaluate(board)
    if stand >= beta or qd <= 0:
        return stand
    alpha = max(alpha, stand)
    best = stand
    for m in _order(board, [m for m in board.legal_moves if board.is_capture(m) or m.promotion]):
        board.push(m)
        v = -_quiesce(board, -beta, -alpha, ply + 1, qd - 1, dl)
        board.pop()
        best = max(best, v)
        alpha = max(alpha, v)
        if alpha >= beta:
            break
    return best


def _ab(board, depth, alpha, beta, ply, dl):
    if board.is_checkmate():
        return -AB_MATE + ply
    if ply > 0 and _ab_draw(board):
        return 0.0
    if depth <= 0:
        return _quiesce(board, alpha, beta, ply, 4, dl)
    best = -INF
    for m in _order(board, board.legal_moves):
        board.push(m)
        v = -_ab(board, depth - 1, -beta, -alpha, ply + 1, dl)
        board.pop()
        best = max(best, v)
        alpha = max(alpha, v)
        if alpha >= beta:
            break
    return best


def fallback_move(board, max_time=1.0):
    """Iterative deepening alpha-beta có giới hạn thời gian; luôn trả về một nước hợp lệ."""
    moves = _order(board, list(board.legal_moves))
    best = moves[0]
    dl = time.time() + max_time
    for depth in range(1, 6):
        b = board.copy()
        try:
            cur, cur_v, alpha = None, -INF, -INF
            for m in moves:
                b.push(m)
                v = -_ab(b, depth - 1, -INF, -alpha, 1, dl)
                b.pop()
                if v > cur_v:
                    cur_v, cur = v, m
                alpha = max(alpha, v)
        except _Deadline:
            break
        best = cur
        moves.remove(cur)
        moves.insert(0, cur)
    return best


# ============================ Diễn giải điểm số (cho giao diện) ============================
DRAW_BAND = 0.02          # |V| nhỏ hơn mức này: mạng coi là hòa
WIN_COEF = 0.00368208     # hệ số quy đổi điểm (centipawn) -> tỉ lệ thanh đánh giá, dùng chung với Lichess/chess.com


def value_to_pawns(v):
    """Quy đổi giá trị mạng V (góc nhìn Trắng) sang thang 'tốt' kiểu chess.com.
    Mạng không cho ra centipawn: V ≈ 0,95^n (n = số nửa nước tới khi thắng). Quy ước hiển thị:
    - |V| < 0,02 (hòa)            -> 0,0 … ±0,2
    - thắng (|V| ≥ 0,02)          -> ±2,5 … ±10 (thắng càng gần, số càng lớn), giống mức chess.com hiện cho tàn cuộc thắng."""
    a = abs(v)
    if a < DRAW_BAND:
        return v * 10.0
    return float(np.sign(v)) * 10.0 * a ** 0.35


def pawns_to_frac(p):
    """Tỉ lệ phần Trắng trên thanh đánh giá (công thức thắng-thua theo điểm như Lichess/chess.com), giới hạn 3%–97%."""
    return float(min(0.97, max(0.03, 1.0 / (1.0 + np.exp(-WIN_COEF * 100.0 * p)))))


def describe_score(score, turn, gamma=0.95):
    """score: điểm của engine theo góc nhìn bên đang đi. Trả về dict cho giao diện kiểu chess.com:
    white_frac (0..1), text ("+5.32", "M3", "-M2"), bar_text ("5.3", "M3"), mate (số nước, dấu theo Trắng), detail."""
    if score is None:
        return {"white_frac": 0.5, "text": "?", "bar_text": "?", "mate": None,
                "detail": "Không có đánh giá (thế ngoài phạm vi đã train)"}
    n = mate_in_plies(score)
    if n:
        white_wins = (n > 0) == (turn == chess.WHITE)
        moves = (abs(n) + 1) // 2
        winner = "Trắng" if white_wins else "Đen"
        return {"white_frac": 1.0 if white_wins else 0.0,
                "text": ("M" if white_wins else "-M") + str(moves), "bar_text": f"M{moves}",
                "mate": moves if white_wins else -moves,
                "detail": f"{winner} chiếu hết sau {moves} nước (đã tính chắc chắn)"}
    v_white = score if turn == chess.WHITE else -score
    pawns = value_to_pawns(v_white)
    if abs(v_white) < DRAW_BAND:
        detail = "Cân bằng — thế hòa"
    else:
        detail = f"{'Trắng' if v_white > 0 else 'Đen'} đang thắng"
    return {"white_frac": pawns_to_frac(pawns), "text": f"{pawns:+.2f}", "bar_text": f"{abs(pawns):.1f}",
            "mate": None, "pawns": round(pawns, 2), "detail": detail}


# ============================ Agent ============================
class Agent:
    # Trần thời gian mỗi nước theo tàn cuộc (giây). KQKQ đã đúng lý thuyết ở 0,1 s -> để nhanh cho trận đấu.
    # KQKR: 1,0 s — đo với Stockfish độ sâu 10 trên CPU chậm: 0,3 s thắng ~83% thế thắng, 1,0 s thắng 20/20.
    DEFAULT_TIME = {"KQKQ": 0.15, "KQKR": 1.0, "KQK": 0.15, "KRK": 0.15}

    def __init__(self, weights=None, max_time=None, min_depth=3, stable_iters=2, margin=0.03,
                 hm_boost=40, boost=5.0, time_by_config=None, device=None, threads=None, warmup=True,
                 leaf_check_ext=False):
        here = os.path.dirname(os.path.abspath(__file__))
        if weights is None:
            for name in ("v6h2.onnx", "v6h.onnx", "v6.onnx", "v6h2_best.pt", "v6h_best.pt", "v6_best.pt"):
                if os.path.exists(os.path.join(here, name)):
                    weights = os.path.join(here, name)
                    break
        if weights is None or not os.path.exists(weights):
            raise FileNotFoundError("Không tìm thấy file mô hình (.onnx/.pt). Truyền weights=... hoặc đặt cạnh agent.py")
        self.device = device or "cpu"
        if weights.endswith(".onnx"):
            self.net, self.onnx = OnnxNet(weights, threads), True
        else:
            torch.set_num_threads(threads or max(1, min(2, os.cpu_count() or 1)))
            self.net, self.onnx = load_net(weights, self.device), False
        self.gamma = getattr(self.net, "gamma", 0.95)
        self.time_by_config = dict(self.DEFAULT_TIME, **(time_by_config or {}))
        if max_time is not None:                      # một giá trị chung cho mọi tàn cuộc (nếu muốn)
            self.time_by_config = {k: max_time for k in self.time_by_config}
        self.kw = dict(max_time=max(self.time_by_config.values()), min_depth=min_depth,
                       stable_iters=stable_iters, margin=margin, hm_boost=hm_boost, boost=boost)
        self.engine = AdaptiveEngine(self._predict, encode17 if self.net.in_ch == 17 else board_to_tensor,
                                     leaf_check_ext=leaf_check_ext)
        self.board = None            # ván hiện tại (có lịch sử) — ghép từ các FEN/nước nhận được
        self.last_info = {}
        if warmup:
            self._warmup()

    def _predict(self, xs):
        x = np.stack(xs).astype(np.float32)
        if self.onnx:
            return self.net.predict(x)
        with torch.inference_mode():
            return self.net(torch.from_numpy(x).to(self.device)).cpu().numpy()

    def _warmup(self):
        t = time.perf_counter()
        for fen in ("1k6/8/1r6/8/8/Q7/2K5/8 w - - 0 1", "8/8/3k4/8/2q5/8/3Q4/3K4 b - - 0 1"):
            self.engine.search(chess.Board(fen), max_time=0.2)
        self.engine.reset()
        log(f"khởi động xong ({1000 * (time.perf_counter() - t):.0f} ms)")

    def new_game(self):
        self.board = None
        self.engine.reset()

    def analyze(self, fen, moves=None, max_time=None):
        """Phân tích một thế (KHÔNG đi nước, không đổi ván đang theo dõi): nước tốt nhất + đánh giá."""
        b = chess.Board(fen)
        for u in (moves or []):
            b.push_uci(u)
        if b.is_game_over(claim_draw=False):
            return {"best": None, "san": None, **describe_score(None, b.turn), "depth": 0, "ms": 0, "mode": "kết thúc"}
        cfg = config_of(b)
        T = max_time or self.time_by_config.get(cfg, self.kw["max_time"])
        t0 = time.perf_counter()
        if cfg is None:
            mv, info = fallback_move(b, T), {"mode": "fallback", "score": None}
        else:
            kw = dict(self.kw); kw["max_time"] = T
            mv, info = self.engine.search(b, **kw)
            info = {"mode": cfg, **info}
        return {"best": mv.uci(), "san": b.san(mv), **describe_score(info.get("score"), b.turn, self.gamma),
                "depth": info.get("depth"), "stop": info.get("stop"), "mode": info.get("mode"),
                "ms": round(1000 * (time.perf_counter() - t0), 1)}

    # ---- ghép lịch sử khi chỉ nhận FEN ----
    def _sync(self, fen):
        target = chess.Board(fen)
        tkey = position_key(target)
        if self.board is not None:
            if position_key(self.board) == tkey:                 # gọi lại cùng thế
                return
            for m in self.board.legal_moves:                     # đối thủ vừa đi 1 nước
                self.board.push(m)
                if position_key(self.board) == tkey:
                    self.board.halfmove_clock = target.halfmove_clock
                    self.board.fullmove_number = target.fullmove_number
                    return
                self.board.pop()
        if self.board is not None:
            log("thế mới không nối tiếp ván cũ -> coi là ván mới")
        self.board = target
        self.engine.reset()

    def get_move(self, fen, moves=None, max_time=None, boost=None, time_cap=None):
        """
        fen: FEN hiện tại (nếu moves=None) hoặc FEN xuất phát (nếu có moves).
        moves: danh sách nước UCI đã đi từ FEN xuất phát (tùy chọn).
        Trả về chuỗi UCI, ví dụ "d1d5".
        """
        t0 = time.perf_counter()
        if moves is not None:
            b = chess.Board(fen)
            for u in moves:
                b.push_uci(u)
            if self.board is None or len(b.move_stack) <= 1:
                self.engine.reset()
            self.board = b
        else:
            self._sync(fen)
        board = self.board
        if board.is_game_over(claim_draw=False):
            raise ValueError("Ván đã kết thúc ở thế này")

        cfg = config_of(board)
        kw = dict(self.kw)
        kw["max_time"] = self.time_by_config.get(cfg, self.kw["max_time"])
        if max_time is not None:
            kw["max_time"] = max_time
        if boost is not None:
            kw["boost"] = boost
        if time_cap is not None:                 # GUI/hệ thống đấu ép thời gian: không bao giờ vượt
            kw["max_time"] = min(kw["max_time"], time_cap)
            kw["boost"] = max(1.0, min(kw["boost"], time_cap / max(kw["max_time"], 1e-3)))
        if cfg is None:
            log(f"CẢNH BÁO: thế ngoài phạm vi đã train ({board.fen()}) -> dùng alpha-beta dự phòng")
            mv = fallback_move(board, kw["max_time"])
            self.last_info = {"mode": "fallback"}
        else:
            mv, info = self.engine.search(board, **kw)
            self.last_info = {"mode": cfg, **info}
        if mv is None or mv not in board.legal_moves:          # không bao giờ trả nước sai luật
            log("CẢNH BÁO: nước không hợp lệ từ engine -> chọn nước hợp lệ đầu tiên")
            mv = next(iter(board.legal_moves))
        board.push(mv)                                         # ghi nước của mình vào lịch sử ván
        self.last_info["ms"] = round(1000 * (time.perf_counter() - t0), 1)
        return mv.uci()


# ============================ UCI ============================
def uci_loop(agent, name="KQK-Bellman"):
    start_fen, moves = chess.STARTING_FEN, []
    for line in sys.stdin:
        tok = line.strip().split()
        if not tok:
            continue
        cmd = tok[0]
        if cmd == "uci":
            print(f"id name {name}")
            print("id author Nhom KQK")
            print("uciok", flush=True)
        elif cmd == "isready":
            print("readyok", flush=True)
        elif cmd == "ucinewgame":
            agent.new_game()
        elif cmd == "position":
            if "moves" in tok:
                i = tok.index("moves")
                head, moves = tok[1:i], tok[i + 1:]
            else:
                head, moves = tok[1:], []
            start_fen = chess.STARTING_FEN if head[0] == "startpos" else " ".join(head[1:7])
        elif cmd == "go":
            cap = None
            if "movetime" in tok:                       # GUI bắt buộc thời gian: không vượt
                cap = int(tok[tok.index("movetime") + 1]) / 1000 * 0.8
            try:
                mv = agent.get_move(start_fen, moves=moves, time_cap=cap)
                inf = agent.last_info
                sc = inf.get("score")
                n = mate_in_plies(sc)
                score = (f"mate {(n + 1) // 2 if n > 0 else -((-n + 1) // 2)}" if n
                         else f"cp {int(round(100 * (sc or 0)))}")
                print(f"info depth {inf.get('depth', 0)} score {score} time {int(inf.get('ms', 0))}")
                print(f"bestmove {mv}", flush=True)
            except Exception as e:
                log("lỗi:", repr(e))
                b = chess.Board(start_fen)
                for u in moves:
                    b.push_uci(u)
                legal = list(b.legal_moves)
                print(f"bestmove {legal[0].uci() if legal else '0000'}", flush=True)
        elif cmd == "quit":
            break


# ============================ Tự kiểm tra ============================
def selftest(agent, stockfish=None, games=4, sf_depth=10):
    ok = True
    # 1. Nước hợp lệ + thời gian trên nhiều thế ngẫu nhiên (cả hai tàn cuộc, cả hai màu)
    rng = random.Random(0)
    pieces = {"KQKR": [chess.QUEEN, chess.ROOK], "KQKQ": [chess.QUEEN, chess.QUEEN]}
    times = []
    for cfg, (pw, pb) in pieces.items():
        n = 0
        while n < 10:
            sq = rng.sample(range(64), 4)
            b = chess.Board(None)
            b.set_piece_at(sq[0], chess.Piece(chess.KING, chess.WHITE))
            b.set_piece_at(sq[1], chess.Piece(pw, chess.WHITE))
            b.set_piece_at(sq[2], chess.Piece(chess.KING, chess.BLACK))
            b.set_piece_at(sq[3], chess.Piece(pb, chess.BLACK))
            b.turn = rng.choice([chess.WHITE, chess.BLACK])
            if not b.is_valid() or b.is_game_over():
                continue
            agent.new_game()
            mv = agent.get_move(b.fen())
            times.append(agent.last_info["ms"])
            if chess.Move.from_uci(mv) not in b.legal_moves:
                ok = False
                log("SAI: nước không hợp lệ", b.fen(), mv)
            n += 1
    log(f"1. 20 thế ngẫu nhiên: nước hợp lệ {'OK' if ok else 'LỖI'} | ms TB {np.mean(times):.0f} | max {max(times):.0f}")

    # 2. Chiếu hết ngay phải được chọn
    agent.new_game()
    mv = agent.get_move("7k/8/6K1/8/8/8/8/Q7 w - - 0 1")
    log(f"2. chiếu hết trong 1: {mv} {'OK' if mv == 'a1a8' else 'LỖI'}")
    ok &= mv == "a1a8"

    # 3. Chỉ nhận FEN: agent tự ghép lịch sử ván
    agent.new_game()
    b = chess.Board("8/8/8/4k3/8/2r5/8/3QK3 w - - 0 1")
    for _ in range(6):
        mv = agent.get_move(b.fen())
        b.push_uci(mv)
        if b.is_game_over():
            break
        b.push(next(iter(b.legal_moves)))
        if b.is_game_over():
            break
    synced = agent.board is not None and len(agent.board.move_stack) > 0
    log(f"3. ghép lịch sử từ FEN: {len(agent.board.move_stack)} nửa nước trong bộ nhớ {'OK' if synced else 'LỖI'}")
    ok &= synced

    # 4. Thế ngoài phạm vi: không crash, trả nước hợp lệ
    agent.new_game()
    fen = "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"
    mv = agent.get_move(fen, max_time=0.5)
    good = chess.Move.from_uci(mv) in chess.Board(fen).legal_moves and agent.last_info["mode"] == "fallback"
    log(f"4. thế ngoài phạm vi -> dự phòng: {mv} {'OK' if good else 'LỖI'}")
    ok &= good

    # 5. (Tùy chọn) Đấu Stockfish: KQKR cầm Hậu + KQKQ hai màu
    if stockfish:
        sf = chess.engine.SimpleEngine.popen_uci(stockfish)
        try:
            for cfg, colors in (("KQKR", [chess.WHITE]), ("KQKQ", [chess.WHITE, chess.BLACK])):
                res = []
                for g in range(games):
                    r2 = random.Random(1000 + g)
                    while True:
                        sq = r2.sample(range(64), 4)
                        b0 = chess.Board(None)
                        pw, pb = pieces[cfg]
                        b0.set_piece_at(sq[0], chess.Piece(chess.KING, chess.WHITE))
                        b0.set_piece_at(sq[1], chess.Piece(pw, chess.WHITE))
                        b0.set_piece_at(sq[2], chess.Piece(chess.KING, chess.BLACK))
                        b0.set_piece_at(sq[3], chess.Piece(pb, chess.BLACK))
                        b0.turn = chess.WHITE
                        if b0.is_valid() and not b0.is_game_over():
                            break
                    for color in colors:
                        agent.new_game()
                        b = b0.copy()
                        while not b.is_game_over(claim_draw=True) and b.ply() < 200:
                            if b.turn == color:
                                b.push_uci(agent.get_move(b.fen()))      # chỉ gửi FEN, như hệ thống đấu
                            else:
                                b.push(sf.play(b, chess.engine.Limit(depth=sf_depth)).move)
                        r = b.result(claim_draw=True)
                        me = "1-0" if color == chess.WHITE else "0-1"
                        res.append("thắng" if r == me else ("hòa" if r in ("1/2-1/2", "*") else "thua"))
                log(f"5. {cfg} vs Stockfish d{sf_depth}: " + ", ".join(res))
        finally:
            sf.quit()
    log("TẤT CẢ OK" if ok else "CÓ LỖI — xem các dòng trên")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["uci", "move", "selftest"])
    ap.add_argument("fen", nargs="?")
    ap.add_argument("--weights")
    ap.add_argument("--max-time", type=float, default=None, help="một trần chung; bỏ trống = theo tàn cuộc")
    ap.add_argument("--hm-boost", type=int, default=40)
    ap.add_argument("--boost", type=float, default=5.0)
    ap.add_argument("--stockfish")
    ap.add_argument("--games", type=int, default=4)
    a = ap.parse_args()
    agent = Agent(a.weights, max_time=a.max_time, hm_boost=a.hm_boost, boost=a.boost)
    if a.mode == "uci":
        uci_loop(agent)
    elif a.mode == "move":
        print(agent.get_move(a.fen))
        log(agent.last_info)
    else:
        sys.exit(0 if selftest(agent, a.stockfish, a.games) else 1)


if __name__ == "__main__":
    main()
