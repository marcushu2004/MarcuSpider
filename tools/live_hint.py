# -*- coding: utf-8 -*-
"""蜘蛛纸牌实时建议悬浮窗（只读 UIA，绝不点击牌桌）。

它做的事就三件：
  1. 每 0.8 秒读一次微软纸牌窗口的牌局（结构化读牌，见 marcospider/uia_board.py）；
  2. 牌面一有变化，就用统一的 Solver 内核重算下一步建议；
  3. 把"该走哪一步"贴在最上层的小窗里，始终可见。

用法：
    python tools/live_hint.py --pid 17740      # 指定窗口
    python tools/live_hint.py                  # 自动找 Solitaire 窗口
"""

from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time
import tkinter as tk

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)
sys.path.insert(0, os.path.join(PROJ, "tools"))

from marcospider.uia_board import read_board, to_game      # noqa: E402
from marcospider.solver import Solver                      # noqa: E402
from marcospider.game import DEAL                           # noqa: E402
from marcospider.cli import _fmt_move                       # noqa: E402

BG = "#1c1d24"
BG_SOFT = "#262832"
FG = "#f2f3f5"
FG_DIM = "#9aa0a6"
ACCENT = "#7ec8ff"
WARN = "#ffb86b"
OK = "#7ee787"


# ---------------------------------------------------------------- 后台读牌线程

class Reader(threading.Thread):
    def __init__(self, pid, interval, out_q, ctl, log_path=None):
        super().__init__(daemon=True)
        self.pid = pid
        self.interval = interval
        self.out_q = out_q
        self.ctl = ctl
        self.solver = Solver(engine="strategy")
        self.win = None
        self.win_name = ""
        self.log_path = log_path

    def _emit(self, msg):
        self.out_q.put(msg)
        if not self.log_path:
            return
        try:
            with open(self.log_path, "a", encoding="utf-8") as fh:
                fh.write("{0}\t{1}\t{2}\t{3}\n".format(
                    time.strftime("%H:%M:%S"), msg.get("kind"),
                    msg.get("headline") or msg.get("text") or "",
                    "{0:.0f}ms".format(msg["cost"]) if "cost" in msg else ""))
        except Exception:
            pass

    def _find(self):
        import uia_probe

        win, name = uia_probe.find_window(pid=self.pid)
        if win is not None:
            self.win = win
            self.win_name = name
        return win

    def run(self):
        try:
            import comtypes
            comtypes.CoInitialize()          # UIA 在子线程里必须先初始化 COM
        except Exception:
            pass
        while not self.ctl["stop"]:
            if self.ctl["paused"]:
                time.sleep(0.2)
                continue
            try:
                win = self.win or self._find()
                if win is None:
                    self._emit({"kind": "nowin"})
                    time.sleep(max(self.interval, 1.0))
                    continue
                board = read_board(win)
                sig = (tuple(tuple(c) for c in board.columns), tuple(board.face_down),
                       board.stock_deals, board.completed)
                if sig == self.ctl.get("sig"):
                    self._emit({"kind": "same"})
                    time.sleep(self.interval)
                    continue
                self.ctl["sig"] = sig
                game = to_game(board)
                t0 = time.perf_counter()
                sug = self.solver.suggest(game)
                cost = (time.perf_counter() - t0) * 1000.0
                self._emit({
                    "kind": "hint",
                    "board": board,
                    "headline": self._headline(game, sug),
                    "reason": sug.reason or "",
                    "alts": [self._alt(game, m, sc, note) for m, sc, note in sug.alternatives[:3]],
                    "stuck": sug.stuck,
                    "cost": cost,
                    "ts": time.strftime("%H:%M:%S"),
                })
            except Exception as exc:
                self._emit({"kind": "error", "text": "{0}: {1}".format(type(exc).__name__, exc)})
                self.win = None
                time.sleep(max(self.interval, 1.0))
                continue
            time.sleep(self.interval)

    @staticmethod
    def _headline(game, sug):
        if sug.move is None:
            if getattr(sug, "stuck", False):
                return "死局：无合法动作且不能发牌"
            return "牌局已结束"
        return _fmt_move(game, sug.move)

    @staticmethod
    def _alt(game, move, score, note):
        if move == DEAL:
            return "发牌"
        return "{0}  [{1}]".format(_fmt_move(game, move), note)


# ---------------------------------------------------------------- 悬浮窗

class Window:
    def __init__(self, root, ctl, out_q):
        self.root = root
        self.ctl = ctl
        self.out_q = out_q
        root.title("蜘蛛实时建议 · 只读")
        root.configure(bg=BG)
        root.attributes("-topmost", True)
        root.minsize(420, 240)

        wrap = tk.Frame(root, bg=BG, padx=14, pady=12)
        wrap.pack(fill="both", expand=True)

        self.headline = tk.Label(wrap, text="正在读取牌局…", bg=BG, fg=ACCENT,
                                 font=("Microsoft YaHei UI", 15, "bold"),
                                 anchor="w", justify="left", wraplength=390)
        self.headline.pack(fill="x")

        self.reason = tk.Label(wrap, text="", bg=BG, fg=FG_DIM,
                               font=("Microsoft YaHei UI", 9), anchor="w",
                               justify="left", wraplength=390)
        self.reason.pack(fill="x", pady=(4, 8))

        self.alts = tk.Frame(wrap, bg=BG_SOFT, padx=10, pady=8)
        self.alts.pack(fill="x")
        self.alt_labels = []
        for _ in range(3):
            lab = tk.Label(self.alts, text="", bg=BG_SOFT, fg=FG_DIM,
                           font=("Microsoft YaHei UI", 9), anchor="w",
                           justify="left", wraplength=370)
            lab.pack(fill="x")
            self.alt_labels.append(lab)

        self.status = tk.Label(wrap, text="", bg=BG, fg=FG_DIM,
                               font=("Microsoft YaHei UI", 9), anchor="w", justify="left")
        self.status.pack(fill="x", pady=(8, 6))

        bar = tk.Frame(wrap, bg=BG)
        bar.pack(fill="x")
        self.btn_pause = self._btn(bar, "暂停", self.toggle_pause)
        self.btn_pause.pack(side="left")
        self._btn(bar, "立即重算", self.force).pack(side="left", padx=6)
        self._btn(bar, "关闭", self.close).pack(side="left", padx=6)

        self.place_near_screen()

    def _btn(self, parent, text, cmd):
        return tk.Button(parent, text=text, command=cmd, relief="flat",
                         bg=BG_SOFT, fg=FG, activebackground="#333744",
                         activeforeground=FG, bd=0, padx=10, pady=3,
                         font=("Microsoft YaHei UI", 9), cursor="hand2")

    def place_near_screen(self):
        self.root.update_idletasks()
        sw = self.root.winfo_screenwidth()
        self.root.geometry("460x340+{0}+{1}".format(max(20, sw - 500), 80))

    def toggle_pause(self):
        self.ctl["paused"] = not self.ctl["paused"]
        self.btn_pause.config(text="继续" if self.ctl["paused"] else "暂停")
        if self.ctl["paused"]:
            self.headline.config(text="已暂停", fg=WARN)

    def force(self):
        self.ctl["sig"] = None

    def close(self):
        self.ctl["stop"] = True
        self.root.destroy()

    def pump(self):
        latest = None
        try:
            while True:
                latest = self.out_q.get_nowait()
        except queue.Empty:
            pass
        if latest:
            self.render(latest)
        self.root.after(180, self.pump)

    def render(self, msg):
        kind = msg.get("kind")
        if kind == "same":
            return
        if kind == "nowin":
            self.headline.config(text="没找到纸牌窗口", fg=WARN)
            self.reason.config(text="请把微软蜘蛛纸牌开到前台并进入牌局")
            self.status.config(text="")
            return
        if kind == "error":
            self.headline.config(text="读牌失败", fg=WARN)
            self.reason.config(text=msg.get("text", ""))
            return

        board = msg["board"]
        self.headline.config(text=msg["headline"], fg=OK if board.completed else ACCENT)
        self.reason.config(text=msg["reason"])
        for idx, lab in enumerate(self.alt_labels):
            text = msg["alts"][idx] if idx < len(msg["alts"]) else ""
            lab.config(text=("备选 " + str(idx + 1) + ". " + text) if text else "")
        self.status.config(
            text="明牌 {0} · 暗牌 {1} · 库存 {2} 次 · 收台 {3}/8 · 求解 {4:.0f}ms · {5}".format(
                len(board.all_visible()), sum(board.face_down), board.stock_deals,
                board.completed, msg["cost"], msg["ts"]))


def main(argv=None):
    ap = argparse.ArgumentParser(description="蜘蛛纸牌实时建议悬浮窗（只读）")
    ap.add_argument("--pid", type=int, help="纸牌窗口进程号")
    ap.add_argument("--interval", type=float, default=0.8, help="轮询间隔秒，默认 0.8")
    ap.add_argument("--log", help="可选的轮询日志路径，便于排查")
    args = ap.parse_args(argv)

    out_q = queue.Queue()
    ctl = {"stop": False, "paused": False, "sig": None}
    reader = Reader(args.pid, args.interval, out_q, ctl, log_path=args.log)

    root = tk.Tk()
    app = Window(root, ctl, out_q)
    reader.start()
    root.after(200, app.pump)
    root.protocol("WM_DELETE_WINDOW", app.close)
    root.mainloop()
    ctl["stop"] = True
    return 0


def _dump_crash():
    """pythonw 无控制台，异常必须落盘，否则窗口会静默消失。"""
    import tempfile
    import traceback
    log = os.path.join(tempfile.gettempdir(), "marcospider_live_hint.log")
    try:
        with open(log, "a", encoding="utf-8") as f:
            f.write("\n==== {0} ====\n".format(time.strftime("%Y-%m-%d %H:%M:%S")))
            traceback.print_exc(file=f)
    except Exception:
        pass
    return log


if __name__ == "__main__":
    try:
        _code = main()
    except SystemExit:
        raise
    except BaseException:
        _log = _dump_crash()
        try:
            import tkinter.messagebox as _mb
            _mb.showerror(
                "实时建议悬浮窗启动失败",
                "异常信息已写入日志：\n{0}\n\n请把该文件内容反馈给开发者。".format(_log))
        except Exception:
            pass
        raise SystemExit(1)
    sys.exit(_code)
