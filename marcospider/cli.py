"""命令行 / 文本交互。

三种用法：

1. 全新牌局：``python -m marcospider.cli --suits 4 --seed 42``
2. 载入任意牌局文件：``python -m marcospider.cli --load mygame.txt``
3. 纯文本交互录入：进入后输入 ``entry`` 按提示逐列粘贴

进入交互后可用命令（英文与中文等价）：

======  ==========  ====================================================
命令     中文       说明
======  ==========  ====================================================
show     s / 显示     打印当前牌局
hint     建议        调用求解器给出下一步建议（含备选与理由）
move     搬           ``move 1 4`` 或 ``move 1 4 2``（源列 目标列 [张数]，列号 1..10）
deal     发牌        发一行牌（10 张）
auto     自动        自动走 1 步（``auto 5`` 走 5 步）
play     打完        自动打到终局
undo     撤销        撤销上一步
entry    录入        手动录入/覆盖整局牌面
new      新局         ``new 4`` / ``new 2 12345``
save     保存        保存牌局到文本文件
load     载入        从文本文件载入牌局
suits    花色        显示当前花色数与统计
help     帮助        显示帮助
quit     退出        退出
======  ==========  ====================================================
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import List, Optional

from .cards import RANK_CHARS, SUIT_NAMES_CN, SUIT_SYMBOLS, compact, is_up, rank, suit
from .game import DEAL, COLUMNS, Move, SpiderGame
from .solver import Solver, describe_move
from .strategy import state_key

HELP_TEXT = """\
命令（英文与中文等价）：
  show / s / 显示      打印当前牌局
  hint / 建议          求解器给出下一步建议（含备选、理由、耗时）
  move / 搬            move <源列> <目标列> [张数]，省略张数=整段搬运
  deal / 发牌          发一行牌
  auto / 自动          auto [n] 自动走 n 步（规则策略，毫秒级）
  play / 打完          自动打到终局
  undo / 撤销          撤销上一步
  entry / 录入         手动逐列录入牌面（#n 表示 n 张暗牌）
  new / 新局           new <1|2|4> [seed]
  save / 保存          save <文件路径>
  load / 载入          load <文件路径>
  suits / 花色         显示花色模式与花色使用情况
  help / 帮助          显示本帮助
  quit / 退出          退出
"""


def _fmt_move(game: SpiderGame, move: Move) -> str:
    if move == DEAL:
        return f"发牌（剩余 {game.deals_left} 次）"
    src, dst, n = move.src, move.dst, move.count
    col = game.cols[src]
    head = col[len(col) - n]
    head_txt = f"{SUIT_SYMBOLS[suit(head)]}{RANK_CHARS[rank(head)]}"
    target = "空列" if not game.cols[dst] else (
        f"{SUIT_SYMBOLS[suit(game.cols[dst][-1])]}{RANK_CHARS[rank(game.cols[dst][-1])]}")
    # 列号对外一律从 1 开始（与牌桌显示的列号、以及微软界面一致）；
    # Move.src / Move.dst 内部仍是 0 基索引，只在这里做一次换算。
    return f"第 {src + 1} 列 -> 第 {dst + 1} 列，搬 {n} 张（{head_txt} 接 {target}）"


class Session:
    """一次交互会话：持有牌局、求解器与撤销栈。"""

    def __init__(self, game: SpiderGame, solver: Optional[Solver] = None,
                 history_limit: int = 200) -> None:
        self.game = game
        self.solver = solver or Solver()
        self.history: List[SpiderGame] = []
        self.history_limit = history_limit

    # ---------------------------------------------------------------- 基础

    def snapshot(self) -> None:
        self.history.append(self.game.clone())
        if len(self.history) > self.history_limit:
            self.history.pop(0)

    def undo(self) -> bool:
        if not self.history:
            return False
        self.game = self.history.pop()
        return True

    def show(self) -> None:
        print()
        print(self.game.render())
        g = self.game
        print(f"花色 {g.num_suits} 副 | 收台 {g.completed}/8 | 剩余发牌 {g.deals_left} "
              f"| 暗牌 {g.face_down} | 空列 {g.empty_columns}")
        if g.won:
            print("牌局已完成（8 叠全部收走）")
        elif g.is_stuck():
            print("当前无合法动作且无法发牌：死局")

    # ---------------------------------------------------------------- 建议

    def hint(self, budget: Optional[float] = None) -> None:
        """给出下一步建议（含备选）。

        v2.3 起改为**只保留一份决策实现**：直接向 ``Solver.suggest`` 取建议，
        而 ``Solver`` 内部调用 ``strategy.py`` 的规则+规划内核——与
        ``tools/benchmark.py`` 实测胜率、以及本会话 ``play_out`` 的自动对局
        是同一套判断。v2.2 之前这里另抄了一份决策链，两份实现容易各自演化后
        出现"提示这样走、自动对局那样走"的矛盾。
        """
        budget = budget or 0.6
        sug = self.solver.suggest(self.game, time_budget=budget)
        dt = sug.elapsed * 1000

        if sug.move is None:
            if self.game.won:
                print("牌局已完成，无需建议。")
            elif sug.stuck:
                print(f"死局：无合法动作且无法发牌（{dt:.0f} ms）")
            else:
                print(f"无可执行动作（{dt:.0f} ms）")
            return

        print(f"\n建议：{_fmt_move(self.game, sug.move)}")
        print(f"  理由：{sug.reason}  耗时 {dt:.0f} ms")
        if sug.alternatives:
            print("  备选：")
            for i, (mv, sc, note) in enumerate(sug.alternatives, 1):
                print(f"    {i}. {_fmt_move(self.game, mv)}  [{note}] 评分 {sc:.1f}")
        print(f"  （打分共 {sug.rollouts} 个候选）")

    # ---------------------------------------------------------------- 动作

    def apply_deal(self) -> bool:
        if not self.game.can_deal():
            if self.game.empty_columns:
                print("无法发牌：存在空列（微软规则要求 10 列都不为空）。")
            else:
                print("无法发牌：库存已空。")
            return False
        self.snapshot()
        before = self.game.completed
        self.game.do_deal()
        gained = self.game.completed - before
        print(f"已发牌，剩余 {self.game.deals_left} 次"
              + (f"，本次发牌直接收台 {gained} 叠" if gained else ""))
        return True

    def apply_move(self, src: int, dst: int, count: Optional[int] = None) -> bool:
        legal = [m for m in self.game.legal_moves() if m.src == src and m.dst == dst]
        if not legal:
            print(f"非法动作：第 {src} 列 -> 第 {dst} 列 不可行。"
                  "可用 show 检查牌面，或 hint 看建议。")
            return False
        if count is None:
            move = max(legal, key=lambda m: m.count)   # 默认整段搬运，与实际游戏一致
        else:
            match = [m for m in legal if m.count == count]
            if not match:
                counts = sorted(m.count for m in legal)
                print(f"第 {src} 列能搬到第 {dst} 列的张数为 {counts}，{count} 不可行。")
                return False
            move = match[0]
        desc = _fmt_move(self.game, move)   # 必须在落子前算描述，否则牌已移动
        self.snapshot()
        before = self.game.completed
        self.game.do_move(move)
        gained = self.game.completed - before
        print(f"已执行：{desc}")
        if gained:
            print(f"收台 {gained} 叠，当前 {self.game.completed}/8")
        if self.game.won:
            print("牌局胜利。")
        return True

    def auto_step(self, probe: int = 6, stall_limit: int = 8) -> bool:
        """自动走一步。

        v2.3 起与 ``hint`` 共用同一份决策实现（``Solver.suggest`` ->
        ``strategy`` 内核），所以"看到的建议"和"自动走的步"不会再分叉。
        ``probe`` / ``stall_limit`` 保留仅为兼容旧调用方。
        """
        game = self.game
        if game.won:
            print("牌局已结束。")
            return False
        sug = self.solver.suggest(game, time_budget=0.45)
        if sug.move is None:
            if game.can_deal():
                return self.apply_deal()
            print("无任何可推进的动作，且无法发牌：死局。")
            return False
        if sug.move == DEAL:
            return self.apply_deal()
        if sug.predict:
            print(f"（{sug.predict}：{sug.reason}）")
        return self.apply_move(sug.move.src, sug.move.dst, sug.move.count)

    def play_out(self, max_steps: int = 800) -> None:
        from .strategy import DEFAULT_CONFIG, play_game
        self.snapshot()
        rec = play_game(self.game, DEFAULT_CONFIG, max_steps=max_steps)
        self.show()
        print(f"自动对局结束：{rec['result']}，{rec['steps']} 步，收台 {rec['completed']}/8，"
              f"暗牌余 {rec['face_down']}，发牌用 {rec['deals_used']}，"
              f"回溯 {rec['backtracks']} 次，规划 {rec['plans']} 次，"
              f"单步均 {rec['ms_per_step']:.1f} ms")

    # ---------------------------------------------------------------- 录入

    def entry(self) -> None:
        """手动录入整局牌面。

        每行一列，格式如 ``#5 S10 S9 S8``（``#n`` 表示 n 张暗牌），
        只写明牌也可以；列数不足 10 时其余列视为空列。
        """
        from .cards import parse_column
        print("\n逐列录入牌面（回车结束）。语法：#n 表示 n 张暗牌，"
              "明牌写 S10 / HK / ♠A 等。缺失的列视为空列。")
        cols: List[List[int]] = []
        for i in range(COLUMNS):
            raw = input(f"第 {i} 列：").strip()
            if raw == "" and i >= 2:
                break
            if raw == "":
                cols.append([])
                continue
            try:
                cols.append(parse_column(raw, default_suit=0))
            except ValueError as exc:
                print(f"  解析失败（{exc}），该列按空列处理。")
                cols.append([])
        while len(cols) < COLUMNS:
            cols.append([])
        suits_raw = input("花色数 1/2/4（回车默认 4）：").strip()
        num_suits = int(suits_raw) if suits_raw in ("1", "2", "4") else 4
        deals_raw = input("剩余发牌次数（回车默认 5）：").strip()
        deals = int(deals_raw) if deals_raw.isdigit() else 5
        completed_raw = input("已收台数（回车默认 0）：").strip()
        completed = int(completed_raw) if completed_raw.isdigit() else 0
        try:
            self.game = SpiderGame.from_columns(cols, num_suits=num_suits,
                                                stock_size=deals * 10,
                                                completed=completed)
        except Exception as exc:  # pragma: no cover
            print(f"录入失败：{exc}")
            return
        self.history.clear()
        self._seen = set()
        print("已载入新牌局。")
        self.show()


# ---------------------------------------------------------------- 入口

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="marcospider",
        description="MarcuSpider v2 —— 支持 1/2/4 花色的蜘蛛纸牌 + 求解器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="示例：\n"
               "  python -m marcospider.cli --suits 4 --seed 42\n"
               "  python -m marcospider.cli --load mygame.txt --hint\n")
    p.add_argument("--suits", type=int, default=1, choices=(1, 2, 4),
                   help="花色数（1/2/4），默认 1")
    p.add_argument("--seed", type=int, default=None, help="洗牌种子")
    p.add_argument("--load", type=str, default=None, help="从文本文件载入牌局")
    p.add_argument("--save", type=str, default=None, help="退出时把牌局保存到该文件")
    p.add_argument("--hint", action="store_true", help="载入后立即给出一次建议并退出")
    p.add_argument("--play", action="store_true", help="自动把牌局打完（批处理）")
    p.add_argument("--time-budget", type=float, default=None,
                   help="单次建议的时间预算（秒），默认 0.8")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)

    if args.load:
        if not os.path.exists(args.load):
            print(f"文件不存在：{args.load}")
            return 2
        game = SpiderGame.load(args.load)
    else:
        game = SpiderGame.new(args.suits, seed=args.seed)

    solver = Solver(time_budget=args.time_budget or 0.8)
    session = Session(game, solver)
    session._seen = set()

    if args.hint:
        session.show()
        session.hint()
        return 0
    if args.play:
        session.play_out()
        return 0

    print("MarcuSpider v2 交互模式。输入 help 查看命令，quit 退出。")
    session.show()

    while True:
        try:
            line = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        parts = line.replace("，", " ").split()
        cmd = parts[0].lower()
        rest = parts[1:]

        if cmd in ("quit", "exit", "q", "退出"):
            break

        if cmd in ("help", "h", "?", "帮助"):
            print(HELP_TEXT)
            continue

        if cmd in ("show", "s", "显示"):
            session.show()
            continue

        if cmd in ("hint", "建议", "next"):
            budget = float(rest[0]) if rest and _is_float(rest[0]) else None
            session.hint(budget)
            continue

        if cmd in ("deal", "d", "发牌"):
            session.apply_deal()
            continue

        if cmd in ("move", "m", "搬", "走"):
            if len(rest) < 2 or not rest[0].isdigit() or not rest[1].isdigit():
                print(f"用法：move <源列> <目标列> [张数]，列号 1..{COLUMNS}；"
                      "例如 move 1 4 或 move 1 4 2")
                continue
            # 列号对外从 1 开始（与 render 的列头和 _fmt_move 的建议文本一致），
            # 内部 Move 仍是 0 基索引，这里换算一次。
            src, dst = int(rest[0]) - 1, int(rest[1]) - 1
            if not (0 <= src < COLUMNS and 0 <= dst < COLUMNS):
                print(f"列号超出范围，需在 1..{COLUMNS} 之间。")
                continue
            cnt = int(rest[2]) if len(rest) > 2 and rest[2].isdigit() else None
            session.apply_move(src, dst, cnt)
            continue

        if cmd in ("auto", "自动"):
            n = int(rest[0]) if rest and rest[0].isdigit() else 1
            for _ in range(n):
                if session.game.won or session.game.is_stuck():
                    break
                if not session.auto_step():
                    break
            session.show()
            continue

        if cmd in ("play", "打完"):
            session.play_out()
            continue

        if cmd in ("undo", "u", "撤销"):
            if session.undo():
                print("已撤销一步。")
                session.show()
            else:
                print("没有可撤销的步骤。")
            continue

        if cmd in ("entry", "录入", "load-manual"):
            session.entry()
            continue

        if cmd in ("new", "新局"):
            suits = int(rest[0]) if rest and rest[0] in ("1", "2", "4") else 1
            seed = int(rest[1]) if len(rest) > 1 and rest[1].lstrip("-").isdigit() else None
            session = Session(SpiderGame.new(suits, seed=seed), solver)
            session._seen = set()
            print(f"新牌局：{suits} 花色，种子 {seed}")
            session.show()
            continue

        if cmd in ("save", "保存"):
            if not rest:
                print("用法：save <文件路径>")
                continue
            session.game.save(rest[0])
            print(f"已保存到 {rest[0]}")
            continue

        if cmd in ("load", "载入"):
            if not rest:
                print("用法：load <文件路径>")
                continue
            if not os.path.exists(rest[0]):
                print("文件不存在。")
                continue
            session = Session(SpiderGame.load(rest[0]), solver)
            session._seen = set()
            session.show()
            continue

        if cmd in ("suits", "花色"):
            g = session.game
            names = "、".join(SUIT_NAMES_CN[s] for s in range(4)
                             if any(suit(c) == s for col in g.cols for c in col if is_up(c)))
            print(f"花色模式 {g.num_suits} 副（使用花色：{names or '无明牌'}）")
            continue

        print(f"未知命令：{cmd}（输入 help 查看全部命令）")

    if args.save:
        session.game.save(args.save)
        print(f"已保存到 {args.save}")
    return 0


def _is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False


if __name__ == "__main__":
    sys.exit(main())
