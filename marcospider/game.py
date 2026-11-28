"""MarcuSpider v2 规则引擎。

相对原 ``logic.py`` 的关键修正（详见 docs/DEFECTS.md）：
1. ``num_suits`` 真正参与牌堆构建（1/2/4 花色分别 8/4/2 副，见 cards.build_deck）。
2. 花色进入状态、观测与评估：2/4 花色模式下“同花才可连”是核心规则。
3. 动作可表达“搬几张”：``Move(src, dst, count)``，count ∈ [1, 同花递减后缀长度]。
4. 发牌后立即结算收台（原实现只在移动后检查，发牌凑成的 A-K 会滞留）。
5. 显式死局判定：无合法移动且库存不足以发牌 → ``lost``；发完最后 10 张仍不能动同样判负。
6. 状态可哈希、可克隆、可序列化，便于搜索、复盘与截图/存档对齐。
7. 全程使用显式 rng（``random.Random(seed)``），无全局随机状态，牌局可复现。
"""

from __future__ import annotations

import random
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from .cards import (
    RANK_MAX,
    SUIT_SETS,
    build_deck,
    card_str,
    flipped,
    is_up,
    rank,
    suit,
)

COLUMNS = 10
SETS_TO_WIN = 8          # 8 套 A-K 即胜利
DEAL_SIZE = 10
MAX_COLUMN_HEIGHT = 104  # 极端情况下所有牌堆在一列


class Move(tuple):
    """一个完整动作：把 src 列末尾 count 张牌搬到 dst 列。

    用 tuple 子类而不是 dataclass，是为了能直接放进 set / dict key，且构造开销低。
    """

    __slots__ = ()

    def __new__(cls, src: int, dst: int, count: int = 1) -> "Move":
        return tuple.__new__(cls, (int(src), int(dst), int(count)))

    @property
    def src(self) -> int:
        return self[0]

    @property
    def dst(self) -> int:
        return self[1]

    @property
    def count(self) -> int:
        return self[2]

    def __str__(self) -> str:
        return f"{self.src}->{self.dst} x{self.count}"


DEAL = Move(-1, -1, 0)  # 发牌动作的哨兵值


def tail_run_len(col: Sequence[int]) -> int:
    """列末尾“同花色且点数连续递减”的正面牌张数（至少 1，空列返回 0）。"""
    if not col:
        return 0
    n = 1
    i = len(col) - 1
    while i > 0:
        prev, cur = col[i - 1], col[i]
        if (
            is_up(prev)
            and is_up(cur)
            and rank(prev) == rank(cur) + 1
            and suit(prev) == suit(cur)
        ):
            n += 1
            i -= 1
        else:
            break
    return n


class SpiderGame:
    """蜘蛛纸牌完整状态机（不支持 undo 历史，撤销请由调用方保存快照）。"""

    __slots__ = (
        "num_suits",
        "cols",
        "stock",
        "completed",
        "move_count",
        "allow_empty_column_deal",
        "seed",
        "initial_deal",
    )

    def __init__(
        self,
        num_suits: int = 1,
        seed: Optional[int] = None,
        allow_empty_column_deal: bool = False,
    ) -> None:
        if num_suits not in SUIT_SETS:
            raise ValueError("num_suits 只支持 1 / 2 / 4")
        self.num_suits = num_suits
        self.cols: List[List[int]] = [[] for _ in range(COLUMNS)]
        self.stock: List[int] = []
        self.completed = 0
        self.move_count = 0
        self.allow_empty_column_deal = allow_empty_column_deal
        self.seed = seed
        self.initial_deal = True

    # ------------------------------------------------------------ 构造

    @classmethod
    def new(cls, num_suits: int = 1, seed: Optional[int] = None,
            allow_empty_column_deal: bool = False) -> "SpiderGame":
        """标准开局：洗牌 -> 前 4 列 6 张、后 6 列 5 张，各列顶牌翻开。"""
        game = cls(num_suits, seed, allow_empty_column_deal)
        rng = random.Random(seed)
        deck = build_deck(num_suits, rng)
        for i in range(COLUMNS):
            count = 6 if i < 4 else 5
            for _ in range(count):
                game.cols[i].append(deck.pop())
            game.cols[i][-1] = flipped(game.cols[i][-1])
        game.stock = deck
        return game

    @classmethod
    def from_columns(cls, cols: Sequence[Sequence[int]], num_suits: int = 1,
                     stock_size: Optional[int] = None,
                     completed: int = 0,
                     allow_empty_column_deal: bool = False,
                     unknown_stock_suits: Optional[Iterable[int]] = None) -> "SpiderGame":
        """从手工录入的列构造局面。

        ``stock_size`` 是"还能发几张牌"的数量（10 的倍数，最多 50）。库存里的牌面未知，
        这里按花色轮转填充占位——求解器只需要知道"还剩几次发牌"，不会偷看库存内容。
        """
        if len(cols) != COLUMNS:
            raise ValueError(f"需要 {COLUMNS} 列，收到 {len(cols)} 列")
        game = cls(num_suits, None, allow_empty_column_deal)
        game.cols = [list(c) for c in cols]
        game.completed = int(completed)
        game.move_count = 0
        game.initial_deal = False
        size = 0 if stock_size is None else int(stock_size)
        if size < 0:
            size = 0
        size -= size % DEAL_SIZE
        suit_cycle = list(unknown_stock_suits or SUIT_SETS[num_suits])
        from .cards import make_card
        game.stock = [
            make_card((i % RANK_MAX) + 1, suit_cycle[(i // RANK_MAX) % len(suit_cycle)], False)
            for i in range(size)
        ]
        # 手工录入 / 存档恢复的局面可能已经含有完整的 K..A 同花叠，
        # 构造时立即结算（原逻辑只在移动和发牌后检测，录入时会把已完成的牌留在桌上）。
        for idx in range(COLUMNS):
            while game._collect_sets(idx):
                pass
        # 手工录入的暗牌点数未知，统一用 A 占位；规则层只依赖“暗牌”这一属性。
        return game

    # ------------------------------------------------------------ 基本属性

    @property
    def face_down(self) -> int:
        return sum(1 for col in self.cols for c in col if not is_up(c))

    @property
    def visible_cards(self) -> int:
        return sum(1 for col in self.cols for c in col if is_up(c))

    @property
    def total_cards_on_table(self) -> int:
        return sum(len(c) for c in self.cols)

    @property
    def deals_left(self) -> int:
        return len(self.stock) // DEAL_SIZE

    @property
    def empty_columns(self) -> int:
        return sum(1 for c in self.cols if not c)

    @property
    def won(self) -> bool:
        return self.completed >= SETS_TO_WIN

    def can_deal(self) -> bool:
        """能否发牌。微软规则：**任意一列为空时禁止发牌**（否则可以先清空列再白嫖发牌）。"""
        if len(self.stock) < DEAL_SIZE:
            return False
        if not self.allow_empty_column_deal and any(not c for c in self.cols):
            return False
        return True

    def is_stuck(self) -> bool:
        """死局：既不能移动，也不能发牌。"""
        return not self.won and not self.can_deal() and not self.legal_moves()

    # ------------------------------------------------------------ 规则

    def legal_moves(self) -> List[Move]:
        """所有合法移动（含“搬几张”的每一种选择）。

        复杂度 O(10 * 10 * 13)，单次几微秒，可被搜索器反复调用。
        """
        moves: List[Move] = []
        cols = self.cols
        tops = [rank(c[-1]) if c else 0 for c in cols]
        dests: Dict[int, List[int]] = {}
        for d in range(COLUMNS):
            if cols[d]:
                dests.setdefault(tops[d], []).append(d)
        empty = [d for d in range(COLUMNS) if not cols[d]]
        for s in range(COLUMNS):
            col = cols[s]
            if not col or not is_up(col[-1]):
                continue
            run = tail_run_len(col)
            for count in range(1, run + 1):
                head_rank = rank(col[-count])
                for d in dests.get(head_rank + 1, ()):
                    if d != s:
                        moves.append(Move(s, d, count))
                for d in empty:
                    if d != s:
                        moves.append(Move(s, d, count))
        return moves

    def is_legal(self, move: Move) -> bool:
        s, d, n = move
        if s == d or not (0 <= s < COLUMNS and 0 <= d < COLUMNS):
            return False
        col = self.cols[s]
        if not col or not is_up(col[-1]):
            return False
        if not (1 <= n <= tail_run_len(col)):
            return False
        dest = self.cols[d]
        if not dest:
            return True
        return rank(dest[-1]) == rank(col[-n]) + 1

    def do_move(self, move: Move) -> None:
        """原地执行一个移动；非法动作抛 ValueError（求解器内部只执行合法动作）。"""
        if not self.is_legal(move):
            raise ValueError(f"非法移动: {move}")
        s, d, n = move
        col = self.cols[s]
        moved = col[len(col) - n:]
        del col[len(col) - n:]
        self.cols[d].extend(moved)
        self.move_count += 1
        self._flip_top(s)
        self._collect_sets(d)

    def do_deal(self) -> bool:
        """发一行牌（每列一张），随后对每一列立即结算收台。"""
        if not self.can_deal():
            return False
        for i in range(COLUMNS):
            self.cols[i].append(flipped(self.stock.pop(0)))
        self.move_count += 1
        for i in range(COLUMNS):
            self._collect_sets(i)
        return True

    def _flip_top(self, idx: int) -> None:
        col = self.cols[idx]
        if col and not is_up(col[-1]):
            col[-1] = flipped(col[-1])

    def _collect_sets(self, idx: int) -> bool:
        """检查列尾是否为 K..A 同花整叠，是则收走并翻牌。"""
        col = self.cols[idx]
        if len(col) < 13 or rank(col[-1]) != 1:
            return False
        base = len(col) - 13
        the_suit = suit(col[-1])
        for offset in range(13):
            card = col[base + offset]
            # 列尾 13 张必须依次是 K,Q,...,A
            if rank(card) != RANK_MAX - offset:
                return False
            if suit(card) != the_suit or not is_up(card):
                return False
        del col[len(col) - 13:]
        self.completed += 1
        self._flip_top(idx)
        return True

    def apply(self, move: Move) -> bool:
        """统一入口：DEAL 或普通移动。返回是否执行成功。"""
        if move == DEAL:
            return self.do_deal()
        if move.src < 0:
            return False
        self.do_move(move)
        return True

    # ------------------------------------------------------------ 状态工具

    def clone(self) -> "SpiderGame":
        g = SpiderGame.__new__(SpiderGame)
        g.num_suits = self.num_suits
        g.cols = [c[:] for c in self.cols]
        g.stock = self.stock[:]
        g.completed = self.completed
        g.move_count = self.move_count
        g.allow_empty_column_deal = self.allow_empty_column_deal
        g.seed = self.seed
        g.initial_deal = self.initial_deal
        return g

    def key(self) -> Tuple:
        """用于置换表的规范化状态键（库存只看张数，因为牌面未知/与搜索无关）。

        暗牌的真实点数对手牌规则没有任何影响（永远不可见、不参与收台判定），
        这里统一抹成 0，保证 ``to_dict`` -> ``from_dict`` 往返后状态键仍然相等。
        """
        # 规范：列按 (是否空, 内容) 排序，消除列编号排列带来的重复状态
        cols = tuple(sorted(tuple(c if is_up(c) else 0 for c in col) for col in self.cols))
        return (self.num_suits, cols, len(self.stock), self.completed)

    def to_dict(self) -> dict:
        from .cards import compact
        return {
            "num_suits": self.num_suits,
            "completed": self.completed,
            "deals_left": self.deals_left,
            "stock_size": len(self.stock),
            "allow_empty_column_deal": self.allow_empty_column_deal,
            "columns": [compact(c, True) for c in self.cols],
            "move_count": self.move_count,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "SpiderGame":
        from .cards import parse_column
        num_suits = int(data.get("num_suits", 1))
        default_suit = SUIT_SETS[num_suits][0]
        cols = [parse_column(s, default_suit) for s in data.get("columns", [])]
        stock = data.get("stock_size")
        if stock is None:
            stock = int(data.get("deals_left", 0)) * DEAL_SIZE
        game = cls.from_columns(
            cols,
            num_suits=num_suits,
            stock_size=stock,
            completed=int(data.get("completed", 0)),
            allow_empty_column_deal=bool(data.get("allow_empty_column_deal", False)),
        )
        game.move_count = int(data.get("move_count", 0))
        return game

    # ------------------------------------------------------------ 存取

    def save(self, path: str) -> None:
        """把局面存成可读的 JSON 文本（列用 `#5 S10 S9` 语法，方便手改）。"""
        import json
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str) -> "SpiderGame":
        import json
        with open(path, "r", encoding="utf-8") as fh:
            return cls.from_dict(json.load(fh))

    # ------------------------------------------------------------ 展示

    def render(self, show_suit: Optional[bool] = None) -> str:
        """ASCII 牌桌：**顶牌在最上面**，逐层往下是压在下面的牌。

        v2.3 修正了显示方向：v2.0~v2.2 是从底层往顶层打印，顶牌出现在最后一行，
        与真实牌桌和微软界面相反，照着屏幕核对牌面时极易看错行。
        ``[##]`` 表示背面牌。
        """
        if show_suit is None:
            show_suit = self.num_suits > 1
        height = max((len(c) for c in self.cols), default=0)
        lines: List[str] = []
        header = "  ".join(f"{i + 1:^4}" for i in range(COLUMNS))
        lines.append("列号 " + header)
        for display_row, row in enumerate(range(height - 1, -1, -1), 1):
            cells = []
            for c in self.cols:
                if row < len(c):
                    cells.append(f"{card_str(c[row], show_suit):^4}")
                else:
                    cells.append(" " * 4)
            lines.append(f"{display_row:>3}| " + "  ".join(cells))
        lines.append(
            f"已收台 {self.completed}/8 | 剩余发牌 {self.deals_left} 次"
            f" | 暗牌 {self.face_down} 张 | 步数 {self.move_count}"
        )
        return "\n".join(lines)

    def __repr__(self) -> str:  # pragma: no cover - 调试用
        return f"<SpiderGame suits={self.num_suits} completed={self.completed} " \
               f"deals={self.deals_left} cards={self.total_cards_on_table}>"
